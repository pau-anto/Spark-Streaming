# ======================================================================
# SERVICE ML : entraînement + export ONNX
# Lancement depuis la racine Spark-Streaming/, après la phase 1 :
#   python ml-service/train.py
# Lit output/train (features + labels écrits par le Consumer en mode train),
# entraîne le modèle et exporte ml-service/model/model.onnx pour la phase 2.
# ======================================================================

import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

TRAIN_DIR = "output/train"                 # = consumer.train.output.dir
MODEL_PATH = "ml-service/model/model.onnx"  # = consumer.predict.model.path


def train_once(df: pd.DataFrame) -> None:
    # 1. Features + labels (une ligne = une image, 12 288 valeurs)
    X = np.stack(df["features"].values).astype(np.float32)
    y = df["label"].to_numpy(dtype=str)  # "lys" ou "tulipes"
    print(f"{len(df)} images chargées")

    # 2. Séparer entraînement (80 %) / validation (20 %)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Entraîner le modèle (n_jobs=-1 : tous les cœurs)
    #    class_weight="balanced" : compense une classe sous-représentée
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
    # Aucun programme ne peut lire un modèle à moitié écrit.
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
        print("Remplacement du modèle impossible (fichier occupé), relancer le script")
        return

    print(f"Modèle exporté : {MODEL_PATH}")


def lire_donnees() -> pd.DataFrame:
    try:
        return pd.read_parquet(TRAIN_DIR, columns=["label", "features"])
    except (FileNotFoundError, OSError, ValueError):
        return pd.DataFrame(columns=["label", "features"])  # pas encore de données


def main() -> None:
    df = lire_donnees()
    if df.empty:
        print(f"Aucune donnée dans {TRAIN_DIR} : lancer d'abord la phase 1 (Consumer en mode train)")
        return
    train_once(df)


if __name__ == "__main__":
    main()