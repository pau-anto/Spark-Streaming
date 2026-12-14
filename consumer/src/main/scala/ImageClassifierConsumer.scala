// ======================================================================
// CONSUMER FOR PROCESSING REAL TIME DATA
//   mode "train"   : écrit features + labels pour entraîner le modèle
//   mode "predict" : charge le modèle ONNX et écrit les prédictions
// ======================================================================

import java.awt.RenderingHints
import java.awt.image.BufferedImage
import java.io.{ByteArrayInputStream, File, FileWriter, PrintWriter}
import java.time.{Instant, ZoneId}
import java.time.format.DateTimeFormatter
import java.util.Locale
import javax.imageio.ImageIO

import scala.collection.JavaConverters._
import scala.collection.mutable

import ai.onnxruntime.{OnnxTensor, OrtEnvironment, OrtSession}
import com.typesafe.config.ConfigFactory

import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions.{avg, col, count, current_timestamp, regexp_extract, size, udf, window}
import org.apache.spark.sql.streaming.StreamingQueryListener
import org.apache.spark.sql.streaming.StreamingQueryListener._
import org.apache.spark.sql.types._

// Résultat renvoyé par l'UDF de prédiction (devient une colonne struct dans Spark)
//   infer_ms      = durée de l'inférence ONNX seule (hors décodage et hors écriture)
//   model_version = numéro du modèle qui a fait la prédiction (1, 2, 3... à chaque rechargement)
case class Prediction(predicted_label: String, probability: Float, infer_ms: Long, model_version: Int)

// ----------------------------------------------------------------------
// Modèle ONNX : chargé une seule fois, puis RECHARGÉ À CHAUD quand le
// service ML exporte une nouvelle version (date de modification du fichier).
//   - get()             : appelé par l'UDF, pour chaque image
//   - reloadIfChanged() : appelé par le driver au début de chaque micro-batch,
//                         donc jamais pendant qu'une inférence tourne
//   (en local[*], driver et exécuteurs sont dans la même JVM)
// ----------------------------------------------------------------------
object OnnxModel {
  private var session: OrtSession = _
  private var loadedModified = 0L   // date de modification du fichier chargé
  private var version = 0

  def reloadIfChanged(modelPath: String): Unit = synchronized {
    val modified = new File(modelPath).lastModified()   // 0 si le fichier n'existe pas
    if (modified != 0L && modified != loadedModified) {
      try {
        val newSession = OrtEnvironment.getEnvironment.createSession(modelPath, new OrtSession.SessionOptions())
        if (session != null) session.close()             // libère l'ancien modèle
        session = newSession
        loadedModified = modified
        version += 1
        println(s"[modèle] version $version chargée : $modelPath")
      } catch {
        // fichier en cours d'écriture ou illisible : on garde l'ancien modèle
        case e: Exception => println(s"[modèle] rechargement impossible, on garde la version $version : ${e.getMessage}")
      }
    }
  }

  def get(modelPath: String): (OrtSession, Int) = synchronized {
    if (session == null) reloadIfChanged(modelPath)
    (session, version)
  }
}

// ----------------------------------------------------------------------
// Diagnostic : coût du prétraitement (nombre d'appels et durée cumulée),
// remis à zéro et affiché à chaque micro-batch ([stats])
// ----------------------------------------------------------------------
object PreprocessStats {
  val calls = new java.util.concurrent.atomic.AtomicLong(0)
  val nanos = new java.util.concurrent.atomic.AtomicLong(0)
}

// ----------------------------------------------------------------------
// Suivi du temps de traitement
//   perf.csv : une ligne par image
//              -> image ; heure_production ; heure_ecriture ;
//                 temps_recuperation_ms (production -> récupération par Spark) ;
//                 temps_ecriture_ms     (récupération -> écriture du résultat)
//              (complété à la fin : les tests s'accumulent)
//   console  : médianes de ces temps par bloc d'images
//              taille du bloc réglable : 1 = chaque image, 100 = tous les 100 images
//
//   NB : temps_ecriture_ms = décodage + inférence + écriture Parquet,
//        car l'écriture déclenche le calcul des UDF. L'inférence seule
//        est dans la colonne infer_ms du Parquet.
// ----------------------------------------------------------------------
object BlockTracker {

  val fullFormatter = DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss.SSS")

  // millisecondes -> heure lisible
  def fmt(ms: Long, f: DateTimeFormatter): String =
    Instant.ofEpochMilli(ms).atZone(ZoneId.systemDefault()).toLocalDateTime.format(f)

  def median(values: Seq[Long]): Double = {
    val s = values.sorted
    val n = s.size
    if (n % 2 == 1) s(n / 2).toDouble else (s(n / 2 - 1) + s(n / 2)) / 2.0
  }

  val header: String = "image;heure_production;heure_ecriture;temps_recuperation_ms;temps_ecriture_ms"
}

class BlockTracker(csvPath: String, blockSize: Int) {
  import BlockTracker._

  // (temps de récupération, temps d'écriture) des images en attente d'un bloc complet, en ms
  private val pending    = mutable.ArrayBuffer[(Long, Long)]()
  private var imagesDone = 0L
  private var blockNo    = 0L

  // appelé après chaque batch avec (image, heure de production, heure de récupération, heure d'écriture) en ms
  def add(images: Seq[(String, Long, Long, Long)]): Unit = synchronized {

    // 1. une ligne par image dans perf.csv (en-tête écrit seulement si le fichier est nouveau)
    val file  = new File(csvPath)
    val isNew = !file.exists()
    if (file.getParentFile != null) file.getParentFile.mkdirs()
    val out = new PrintWriter(new FileWriter(file, true))
    try {
      if (isNew) out.println(header)
      images.foreach { case (image, prod, recup, ecr) =>
        out.println(s"$image;${fmt(prod, fullFormatter)};${fmt(ecr, fullFormatter)};${recup - prod};${ecr - recup}")
      }
    } finally out.close()

    // 2. médiane par bloc, affichée quand un bloc est complet
    pending ++= images.map { case (_, prod, recup, ecr) => (recup - prod, ecr - recup) }
    while (pending.size >= blockSize) {
      printBlock(pending.take(blockSize).toList)
      pending.remove(0, blockSize)
    }
  }

  // appelé quand il n'y a plus d'image : affiche le dernier bloc incomplet
  def flushRemaining(): Unit = synchronized {
    if (pending.nonEmpty) {
      printBlock(pending.toList)
      pending.clear()
    }
  }

  private def printBlock(durations: Seq[(Long, Long)]): Unit = {
    blockNo += 1
    val from = imagesDone + 1
    imagesDone += durations.size
    def num(d: Double): String = "%.1f".formatLocal(Locale.FRANCE, d)
    val recup = median(durations.map(_._1))
    val ecr   = median(durations.map(_._2))
    val total = median(durations.map { case (r, e) => r + e })
    println(s"[Bloc $blockNo] images $from-$imagesDone : médianes récupération ${num(recup)} ms" +
            s" | écriture ${num(ecr)} ms | total ${num(total)} ms")
  }
}

object ImageClassifierConsumer {

  // Taille d'entrée du modèle : toutes les images sont ramenées à 64x64
  val ImgSize = 64

  // --------------------------------------------------------------------
  // Octets bruts (JPG) --> vecteur de features pour le modèle
  //   1. décodage JPG avec ImageIO
  //   2. redimensionnement à 64x64 (taille fixe + évite l'OutOfMemory)
  //   3. extraction RGB + normalisation 0-255 -> 0-1
  //   4. aplatissement en un vecteur de 64*64*3 = 12 288 valeurs
  // Renvoie un tableau vide si l'image est illisible.
  // --------------------------------------------------------------------
  def preprocessImage(bytes: Array[Byte]): Array[Float] = {

    val original =
      try {
        ImageIO.read(new ByteArrayInputStream(bytes))
      } catch {
        case e: Exception =>
          println(s"Erreur lors du décodage : ${e.getMessage}")
          null
      }

    // ImageIO.read() renvoie null (sans exception) si le format n'est pas reconnu
    if (original == null) return Array.emptyFloatArray

    // Redimensionnement : on "redessine" l'image originale dans une image 64x64
    val resized = new BufferedImage(ImgSize, ImgSize, BufferedImage.TYPE_INT_RGB)
    val g = resized.createGraphics()
    g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR)
    g.drawImage(original, 0, 0, ImgSize, ImgSize, null)
    g.dispose()

    // Vecteur aplati : [R, G, B] du pixel (0,0), puis (0,1), ... ligne par ligne
    val features = new Array[Float](ImgSize * ImgSize * 3)
    var i = 0
    for (y <- 0 until ImgSize; x <- 0 until ImgSize) {
      val rgb = resized.getRGB(x, y)
      features(i)     = ((rgb >> 16) & 0xFF) / 255f // Rouge
      features(i + 1) = ((rgb >> 8) & 0xFF) / 255f  // Vert
      features(i + 2) = (rgb & 0xFF) / 255f         // Bleu
      i += 3
    }

    features
  }

  // --------------------------------------------------------------------
  // Features --> prédiction du modèle ONNX
  //   entrée du modèle  : "input"  = matrice [1 image x 12 288 features]
  //   sorties du modèle : label prédit + probabilités de chaque classe
  //   infer_ms          : durée de session.run (hors chargement du modèle)
  // --------------------------------------------------------------------
  def predict(features: Seq[Float], modelPath: String): Prediction = {
    val (session, version) = OnnxModel.get(modelPath)
    val tensor  = OnnxTensor.createTensor(OrtEnvironment.getEnvironment, Array(features.toArray))

    try {
      val t0 = System.nanoTime()
      val result = session.run(Map("input" -> tensor).asJava)
      try {
        val labels = result.get(0).getValue.asInstanceOf[Array[String]]
        val probas = result.get(1).getValue.asInstanceOf[Array[Array[Float]]]
        val inferMs = (System.nanoTime() - t0) / 1000000
        Prediction(labels(0), probas(0).max, inferMs, version) // probabilité de la classe prédite
      } finally result.close()
    } finally tensor.close()
  }

  def main(args: Array[String]): Unit = {

    // ----------------------------------------------------------
    // Configuration (consumer/src/main/resources/application.conf)
    // ----------------------------------------------------------
    val config = ConfigFactory.load()

    val master             = config.getString("consumer.master")           // ex. "local[*]" ou "local[4]"
    val mode               = config.getString("consumer.mode")             // "train" ou "predict"
    val inputDir           = config.getString("consumer.input.dir")        // = producer.destination.dir
    val maxFilesPerTrigger = config.getInt("consumer.max.files.per.trigger")
    val outputDir          = config.getString(s"consumer.$mode.output.dir")
    val checkpointDir      = config.getString(s"consumer.$mode.checkpoint.dir")
    val perfCsv            = config.getString("consumer.perf.csv")
    val blockSize          = config.getInt("consumer.perf.bloc")           // 1 ou 100 images par bloc
    val modelPath          = config.getString("consumer.predict.model.path")
    val feedbackDir        = config.getString("consumer.predict.feedback.dir") // = consumer.train.output.dir

    val tracker = new BlockTracker(perfCsv, blockSize)

    val spark = SparkSession.builder()
      .appName("ImageClassifierConsumer")
      .master(master)
      // nb de partitions après un shuffle (groupBy des stats par fenêtre).
      // Défaut = 200 : beaucoup trop pour quelques lignes -> 200 tâches et 200 "state stores"
      // par micro-batch. 4 suffit en local. (Figé dans le checkpoint d'une requête avec état.)
      .config("spark.sql.shuffle.partitions", "4")
      .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    // 1-3. Surveillance du dossier + lecture des nouveaux fichiers en binaire
    // En streaming, Spark exige un schéma connu à l'avance
    val binarySchema = StructType(Seq(
      StructField("path", StringType, nullable = false),
      StructField("modificationTime", TimestampType, nullable = false),
      StructField("length", LongType, nullable = false),
      StructField("content", BinaryType, nullable = true)
    ))

    new java.io.File(inputDir).mkdirs() // crée dest s'il n'existe pas encore

    val imageStream = spark.readStream
      .format("binaryFile")
      .schema(binarySchema)
      .option("maxFilesPerTrigger", maxFilesPerTrigger)
      .option("pathGlobFilter", "*.{jpg,jpeg,png,JPG,JPEG,PNG}")
      // variable d'environnement CLEAN_SOURCE : "off" (défaut) ou "delete" (supprime chaque image traitée)
      .option("cleanSource", sys.env.getOrElse("CLEAN_SOURCE", "off"))
      .load(inputDir)

    // 4-5. Décodage + préparation pour le modèle via UDF
    // asNondeterministic : empêche Spark d'appeler l'UDF plusieurs fois par image
    val preprocessUDF = udf((bytes: Array[Byte]) => {
      val t0 = System.nanoTime()
      val features = preprocessImage(bytes)
      PreprocessStats.nanos.addAndGet(System.nanoTime() - t0)
      PreprocessStats.calls.incrementAndGet()
      features
    }).asNondeterministic()

    val preparedData = imageStream
      .select(
        col("path").as("image_path"),
        // label = ce qui est entre le préfixe de run ("run__", optionnel) et le dernier "_"
        //   dest/b5-i2000-p4__lys_000016.jpg -> lys
        //   dest/lys_000016.jpg              -> lys
        regexp_extract(col("path"), "(?:[^/]+__)?([^/]+)_[^/_]+$", 1).as("label"),
        // heure de production = heure à laquelle le producer a déposé le fichier dans dest/
        col("modificationTime").as("production_time"),
        preprocessUDF(col("content")).as("features")
      )
      .filter(size(col("features")) > 0) // on écarte les images illisibles

    // ----------------------------------------------------------
    // Ce qu'on écrit selon le mode
    // ----------------------------------------------------------
    val result: DataFrame =
      if (mode == "train") {
        // Phase 1 : features + label pour le service ML (format inchangé pour train.py)
        preparedData.select(col("image_path"), col("label"), col("features"))

      } else {
        // Phase 2 (6-7) : inférence avec le modèle ONNX
        // asNondeterministic : empêche Spark d'appeler l'UDF une fois par champ extrait
        val predictUDF = udf((features: Seq[Float]) => predict(features, modelPath))
          .asNondeterministic()

        preparedData
          .withColumn("prediction", predictUDF(col("features")))
          .select(
            col("image_path"),
            col("label").as("true_label"),
            col("prediction.predicted_label"),
            col("prediction.probability"),
            col("prediction.infer_ms"),
            col("prediction.model_version"),
            col("production_time"),
            // heure de récupération = début du micro-batch qui a pris l'image
            current_timestamp().as("recup_time"),
            // gardées pour l'apprentissage continu (pas écrites dans les prédictions)
            col("features")
          )
          .withColumn("correct", col("true_label") === col("predicted_label"))
      }

    // schéma des prédictions telles qu'écrites dans output/predictions (sans les features)
    val predictionsSchema = result.drop("features").schema

    // ----------------------------------------------------------
    // 8. Écriture : pour chaque micro-batch, on ajoute les lignes en Parquet,
    //    on note l'heure d'écriture et on affiche le tableau
    // ----------------------------------------------------------
    def writeBatch(batchDF: DataFrame, batchId: Long): Unit = {
      // nouveau modèle exporté par le service ML ? -> rechargé AVANT le calcul du batch
      if (mode == "predict") OnnxModel.reloadIfChanged(modelPath)

      batchDF.persist() // évite de recalculer les UDF (écriture + affichage)

      // en predict, les features ne vont pas dans les prédictions (trop lourdes)
      val toWrite = if (mode == "predict") batchDF.drop("features") else batchDF

      val tWrite = System.nanoTime()
      // coalesce(1) : 1 seul fichier Parquet par micro-batch au lieu d'un par partition
      // (moins de petits fichiers). Pas de shuffle, contrairement à repartition(1).
      toWrite.coalesce(1).write
        .mode("append")
        .parquet(outputDir)
      val writeDurMs = (System.nanoTime() - tWrite) / 1000000

      // heure d'écriture = moment où le batch vient d'être écrit dans output/
      val writeMs = System.currentTimeMillis()

      // Apprentissage continu : features + vrai label de chaque image prédite
      // ajoutés aux données d'entraînement (même format que le mode train).
      // Le service ML (train.py --loop) réentraîne dessus et exporte un nouveau modèle.
      if (mode == "predict") {
        batchDF
          .select(col("image_path"), col("true_label").as("label"), col("features"))
          .coalesce(1).write
          .mode("append")
          .parquet(feedbackDir)
      }

      if (mode == "train") {
        println(s"Batch $batchId : ${batchDF.count()} image(s) écrite(s) dans $outputDir")
      } else {
        // tableau des prédictions
        println(s"--- Batch $batchId ---")
        batchDF
          .select(
            regexp_extract(col("image_path"), "[^/]+$", 0).as("image"),
            col("true_label"),
            col("predicted_label"),
            col("probability"),
            col("infer_ms"),
            col("model_version"),
            col("correct")
          )
          .show(maxFilesPerTrigger, truncate = false)

        // diagnostic : coût du prétraitement et de l'écriture pour ce micro-batch
        val calls = PreprocessStats.calls.getAndSet(0)
        val nanos = PreprocessStats.nanos.getAndSet(0)
        println(s"[stats] batch $batchId : $calls appel(s) de prétraitement, " +
                s"${if (calls > 0) (nanos / 1e6 / calls).round else 0} ms par appel, " +
                s"écriture complète (calcul + Parquet) $writeDurMs ms")

        // (image, heure de production, heure de récupération, heure d'écriture), dans l'ordre de production
        val times = batchDF
          .select(regexp_extract(col("image_path"), "[^/]+$", 0), col("production_time"), col("recup_time"))
          .collect()
          .map(r => (r.getString(0), r.getTimestamp(1).getTime, r.getTimestamp(2).getTime, writeMs))
          .sortBy(_._2)
          .toSeq
        tracker.add(times)
      }

      batchDF.unpersist()
    }

    // ----------------------------------------------------------
    // Quand Spark ne trouve plus d'image (environ 10 s après la dernière),
    // on écrit le dernier bloc, même s'il est incomplet.
    // Sinon, on affiche la décomposition de la durée du micro-batch ([progress]).
    // ----------------------------------------------------------
    spark.streams.addListener(new StreamingQueryListener {
      override def onQueryStarted(e: QueryStartedEvent): Unit = {}
      override def onQueryTerminated(e: QueryTerminatedEvent): Unit = {}
      override def onQueryProgress(e: QueryProgressEvent): Unit = {
        // on ne suit que la requête principale (la requête "stats" a son propre affichage)
        if (e.progress.name == "predictions") {
          if (e.progress.numInputRows == 0) tracker.flushRemaining()
          else println(s"[progress] batch ${e.progress.batchId} : ${e.progress.numInputRows} ligne(s) | durées ms ${e.progress.durationMs}")
        }
      }
    })

    val query = result.writeStream
      .queryName("predictions")
      .foreachBatch(writeBatch _)
      .option("checkpointLocation", checkpointDir)
      .start()

    println(s"Consumer lancé - mode $mode")
    println(s"Source: $inputDir | $maxFilesPerTrigger image(s) max par batch")
    println(s"Sortie: $outputDir")
    println(s"Temps par image : $perfCsv | médiane par bloc de $blockSize image(s)")
    println(s"Checkpoint: $checkpointDir")

    // ----------------------------------------------------------
    // 9. Statistiques par fenêtre de temps (window + watermark)
    //    2e requête streaming : elle relit les prédictions écrites dans
    //    output/predictions (pas de 2e inférence) et compte, par fenêtre
    //    de 30 s et par classe prédite : nb d'images, accuracy, proba moyenne.
    //
    //    - window    : regroupe les images selon leur heure de production
    //    - watermark : indique à Spark jusqu'à quand attendre les images en retard.
    //                  Sans lui, Spark garderait TOUTES les fenêtres en mémoire.
    //                  En mode "append", une fenêtre n'est écrite qu'une fois
    //                  fermée (heure max vue > fin de fenêtre + watermark).
    //    Le watermark est posé sur le DataFrame STREAMING, avant writeStream :
    //    dans foreachBatch le DataFrame est statique, il n'y servirait à rien.
    // ----------------------------------------------------------
    if (mode == "predict") {
      val statsDir        = config.getString("consumer.stats.output.dir")
      val statsCheckpoint = config.getString("consumer.stats.checkpoint.dir")
      val windowDuration  = config.getString("consumer.stats.window")
      val watermarkDelay  = config.getString("consumer.stats.watermark")

      new java.io.File(outputDir).mkdirs() // la source doit exister au démarrage

      val windowStats = spark.readStream
        .schema(predictionsSchema)         // même schéma que ce qu'on écrit
        .parquet(outputDir)
        .withWatermark("production_time", watermarkDelay)
        .groupBy(
          window(col("production_time"), windowDuration),
          col("predicted_label")
        )
        .agg(
          count("*").as("nb_images"),
          avg(col("correct").cast("double")).as("accuracy"),
          avg(col("probability")).as("proba_moyenne")
        )
        .select(
          col("window.start").as("debut_fenetre"),
          col("window.end").as("fin_fenetre"),
          col("predicted_label"),
          col("nb_images"),
          col("accuracy"),
          col("proba_moyenne")
        )

      def writeStats(statsDF: DataFrame, batchId: Long): Unit = {
        if (!statsDF.isEmpty) {
          println(s"--- Fenêtres fermées (stats batch $batchId) ---")
          statsDF.orderBy("debut_fenetre", "predicted_label").show(truncate = false)
          statsDF.coalesce(1).write.mode("append").parquet(statsDir)
        }
      }

      windowStats.writeStream
        .queryName("stats")
        .outputMode("append")              // 1 ligne par fenêtre, écrite une seule fois
        .foreachBatch(writeStats _)
        .option("checkpointLocation", statsCheckpoint)
        .start()

      println(s"Stats : fenêtres de $windowDuration, watermark $watermarkDelay -> $statsDir")
    }

    // attend que l'une des requêtes s'arrête (Ctrl+C pour tout arrêter)
    spark.streams.awaitAnyTermination()
  }
}