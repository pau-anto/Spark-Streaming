# ======================================================================
# BALAYAGE DES CONFIGURATIONS (Producer) POUR UN RÉGLAGE DONNÉ DU CONSUMER
#   Pour chaque run (batch.size, interval.ms) :
#     1. lance le Producer avec cette config (variables d'environnement)
#     2. attend que le Consumer ait écrit toutes les images du run
#   (dest/ n'est pas vidé entre les runs : voir la fin de main())
#
#   Prérequis :
#     - le Consumer (mode predict) tourne DÉJÀ dans un autre terminal
#     - HADOOP_HOME et Path (C:\hadoop\bin) sont définis dans CE terminal
#     - MAX_FILES_PER_TRIGGER et CLEAN_SOURCE ont les MÊMES valeurs dans les deux
#       terminaux (le Consumer les lit ; ce script les met dans le nom du run)
#
# Lancement depuis la racine Spark-Streaming/ :
#   python analyse/sweep.py        # tous les runs
#   python analyse/sweep.py 1      # seulement le premier run (test rapide)
# ======================================================================

import os
import pathlib
import shutil
import subprocess
import sys
import time

PERF = pathlib.Path("output/perf.csv")   # = consumer.perf.csv
TEST_DIR = pathlib.Path("data/Test")     # = producer.source.dir (sans le /*)
DEST = pathlib.Path("dest")              # = producer.destination.dir
ATTENTE_MAX_SANS_PROGRES = 60            # secondes sans nouvelle image écrite -> on passe au run suivant
MARGE_ILLISIBLES = 5                     # images .jpg que le Consumer peut écarter (illisibles)

# Réglages du Consumer, repris dans le nom du run : b5-i2000-p4-m25-cd
MAX_FILES = os.environ.get("MAX_FILES_PER_TRIGGER", "5")
CLEAN = os.environ.get("CLEAN_SOURCE", "off")
TAG = f"-m{MAX_FILES}" + ("-cd" if CLEAN == "delete" else "")



# (batch.size, interval.ms) ; flux nominal = batch / (interval / 1000) img/s
RUNS = [
    (2, 1000),    # 2 img/s   : sous le plafond Windows (~2,3 img/s)
    (5, 2000),    # 2,5 img/s : config de base, juste au plafond
    (5, 1000),    # 5 img/s
    (5, 500),     # 10 img/s
    (50, 500),    # 100 img/s : charge maximale
    (50, 1000),   # 50 img/s  : paquets de 50 images toutes les secondes
    (75, 1000),   # 75 img/s  : paquets de 75 images toutes les secondes
]
# Coût d'une image seule : mesuré avec « Tester une image » dans Streamlit
# (une image à la fois, sans file d'attente), plutôt qu'avec un run de 407 images.

N = sum(1 for p in TEST_DIR.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
ATTENDU = N - MARGE_ILLISIBLES
SBT = shutil.which("sbt") or "sbt"       # sbt.cmd sous Windows


def lignes_du_run(run: str) -> int:
    """Nombre d'images déjà écrites par le Consumer pour ce run."""
    if not PERF.exists():
        return 0
    with PERF.open(encoding="utf-8", errors="replace") as f:
        return sum(1 for ligne in f if ligne.startswith(run + "__"))


def purger_dest(run: str) -> None:
    """Supprime les images du run (et leurs .crc cachés) pour que dest/ reste léger."""
    if not DEST.exists():
        return
    for f in DEST.iterdir():
        if f.is_file() and (f.name.startswith(run + "__") or f.name.startswith("." + run + "__")):
            try:
                f.unlink()
            except OSError:
                pass  # fichier encore utilisé : sans importance


def main() -> None:
    if N == 0:
        raise SystemExit(f"Aucune image .jpg trouvée dans {TEST_DIR}")

    runs = RUNS[: int(sys.argv[1])] if len(sys.argv) > 1 else RUNS
    total_min = sum(N / (b / (ms / 1000)) for b, ms in runs) / 60
    print(f"Réglages Consumer supposés : max.files.per.trigger={MAX_FILES}, cleanSource={CLEAN}")
    print(f"(vérifie qu'ils sont identiques dans le terminal du Consumer)")
    print(f"{N} image(s) de test, {len(runs)} run(s), durée minimale estimée ~{total_min:.0f} min")

    for b, ms in runs:
        run = f"b{b}-i{ms}{TAG}"

        if lignes_du_run(run) > 0:
            print(f"[{run}] déjà présent dans {PERF}, on passe")
            continue

        flux = b / (ms / 1000)
        print(f"\n[{run}] flux nominal {flux:.1f} img/s, durée minimale ~{N / flux / 60:.1f} min")

        env = {
            **os.environ,
            "RUN_ID": run,
            "BATCH_SIZE": str(b),
            "INTERVAL_MS": str(ms),
        }
        # Si le Consumer tourne, sbt demande "Create a new server? y/n" : répondre y (Entrée)
        subprocess.run(
            [SBT, "--batch", "-Dsbt.server.forcestart=true", "producer/run"],
            env=env, check=True,
        )

        # le Producer a fini : attendre que le Consumer ait tout écrit (file d'attente comprise)
        dernier_progres, precedent = time.time(), 0
        while lignes_du_run(run) < ATTENDU and time.time() - dernier_progres < ATTENTE_MAX_SANS_PROGRES:
            time.sleep(2)
            n = lignes_du_run(run)
            if n != precedent:
                precedent, dernier_progres = n, time.time()

        ecrites = lignes_du_run(run)
        etat = "OK" if ecrites >= ATTENDU else f"INCOMPLET ({ecrites}/{N})"
        print(f"[{run}] {etat} : {ecrites} image(s) écrite(s)")

        # Pas de purge de dest/ pendant le sweep : sous Windows, supprimer un fichier
        # pendant que Spark liste le dossier fait planter le Consumer (AccessDeniedException).
        # Les images déjà traitées sont ignorées grâce au checkpoint.
        time.sleep(5)        # laisser le Consumer terminer son dernier micro-batch


if __name__ == "__main__":
    main()