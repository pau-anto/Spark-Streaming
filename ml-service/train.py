# ======================================================================
# SERVICE ML : entraînement + export ONNX
# Lancement depuis la racine Spark-Streaming/ :
#   python ml-service/train.py              # un seul entraînement (phase 1)
#   python ml-service/train.py --loop 60    # apprentissage continu : toutes les 60 s,
#                                           # réentraîne s'il y a assez de nouvelles images
#
# Apprentissage continu : en mode predict, le Consumer ajoute dans output/train
# les features + le vrai label de chaque image qu'il prédit. Ce script relit
# output/train, réentraîne, et remplace ml-service/model/model.onnx.
# Le Consumer détecte le nouveau fichier et le recharge au micro-batch suivant.
# ======================================================================

import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

TRAIN_DIR = "output/train"                 # = consumer.train.output.dir = consumer.predict.feedback.dir
MODEL_PATH = "ml-service/model/model.onnx"  # = consumer.predict.model.path
MIN_PAR_CLASSE = 30                         # images minimum par classe pour (ré)entraîner


def train_once(df: pd.DataFrame) -> None:
    # 1. Features + labels (une ligne = une image, 12 288 valeurs)
    X = np.stack(df["features"].values).astype(np.float32)
    y = df["label"].to_numpy(dtype=str)  # "lys" ou "tulipes"
    print(f"{len(df)} images chargées")

    # 2. Séparer entraînement (80 %) / validation (20 %)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Entraîner le modèle (n_jobs=-1 : tous les cœurs)
    #    class_weight="balanced" : compense une classe sous-représentée
    #    (le flux arrive trié : tous les lys, puis toutes les tulipes)
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1,
                                   class_weight="balanced")
    model.fit(X_train, y_train)

    # 4. Évaluer sur les images de validation
    accuracy = accuracy_score(y_val, model.predict(X_val))
    print(f"Accuracy validation : {accuracy:.2%}")

    # 5. Exporter en ONNX (format lisible par le consumer Scala)
    #    zipmap=False : les probabilités sortent en tableau simple
    onnx_model = convert_sklearn(
        model,
        initial_types=[("input", FloatTensorType([None, X.shape[1]]))],
        options={id(model): {"zipmap": False}},
        target_opset={"": 17, "ai.onnx.ml": 3},  # version d'ONNX compatible avec le consumer Scala
    )

    # Écriture ATOMIQUE : fichier temporaire puis remplacement.
    # Le Consumer ne peut jamais lire un modèle à moitié écrit.
    tmp_path = MODEL_PATH + ".tmp"
    with open(tmp_path, "wb") as f:
        f.write(onnx_model.SerializeToString())

    for _ in range(10):  # sous Windows, le remplacement échoue si le fichier est lu à cet instant
        try:
            os.replace(tmp_path, MODEL_PATH)
            break
        except PermissionError:
            time.sleep(0.5)
    else:
        print("Remplacement du modèle impossible (fichier occupé), nouvel essai au prochain tour")
        return

    print(f"Modèle exporté : {MODEL_PATH}")


def lire_donnees() -> pd.DataFrame:
    try:
        return pd.read_parquet(TRAIN_DIR, columns=["label", "features"])
    except (FileNotFoundError, OSError, ValueError):
        return pd.DataFrame(columns=["label", "features"])  # pas encore de données


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--loop", type=int, default=0,
                        help="secondes entre deux vérifications (0 = un seul entraînement)")
    parser.add_argument("--min-new", type=int, default=50,
                        help="nb minimum de nouvelles images avant de réentraîner")
    args = parser.parse_args()

    if args.loop == 0:
        train_once(lire_donnees())
        return

    print(f"Apprentissage continu : vérification toutes les {args.loop} s, "
          f"réentraînement dès {args.min_new} nouvelle(s) image(s)  (Ctrl+C pour arrêter)")
    # si un modèle existe déjà, il a été entraîné sur les données actuelles :
    # on ne compte que les images qui arriveront ensuite
    n_dernier = len(lire_donnees()) if os.path.exists(MODEL_PATH) else 0
    while True:
        df = lire_donnees()
        nouvelles = len(df) - n_dernier
        # sécurité : au moins MIN_PAR_CLASSE images de chaque classe, sinon modèle biaisé
        par_classe = df["label"].value_counts()
        assez = len(par_classe) >= 2 and par_classe.min() >= MIN_PAR_CLASSE
        if assez and nouvelles >= args.min_new:
            print(f"\n[{time.strftime('%H:%M:%S')}] {nouvelles} nouvelle(s) image(s) -> réentraînement")
            train_once(df)
            n_dernier = len(df)
        else:
            print(f"[{time.strftime('%H:%M:%S')}] {nouvelles} nouvelle(s) image(s), on attend")
        time.sleep(args.loop)


if __name__ == "__main__":
    main()
