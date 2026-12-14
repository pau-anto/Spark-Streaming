# ======================================================================
# VISUALISATION TEMPS RÉEL — Streamlit (Python pur, pas de Spark)
#   lit output/predictions/ (parquet), output/stats/ (parquet),
#       output/train/ (parquet, phase 1) et output/perf.csv
#   lancement depuis la racine du repo :  streamlit run viz/spark_app-2.py
# ======================================================================

from datetime import datetime
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds
import streamlit as st

# ----------------------------------------------------------------------
# Chemins : résolus depuis l'emplacement de ce fichier -> marche quel que
# soit le dossier d'où on lance streamlit
# ----------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
PRED_DIR = ROOT / "output" / "predictions"
STATS_DIR = ROOT / "output" / "stats"
TRAIN_DIR = ROOT / "output" / "train"
PERF_CSV = ROOT / "output" / "perf.csv"
MODEL = ROOT / "ml-service" / "model" / "model.onnx"

CLASSES = ["lys", "tulipes"]
PAUSE_TEST = 30  # comme analyse/plot_perf.py : > 30 s sans image = nouveau test

st.set_page_config(page_title="Classification temps réel", layout="wide")


# ----------------------------------------------------------------------
# 1. Chargement des données
#    Le cache est indexé sur une "signature" (nb de fichiers + date de
#    dernière modif) : on ne relit le disque que si quelque chose a changé.
# ----------------------------------------------------------------------
def signature_dossier(path: Path):
    if not path.exists():
        return None
    files = [f for f in path.glob("*.parquet")]
    return (len(files), max((f.stat().st_mtime for f in files), default=0))


def signature_fichier(path: Path):
    return path.stat().st_mtime if path.exists() else None


def en_heure_locale(serie: pd.Series) -> pd.Series:
    """Spark écrit les timestamps en UTC -> conversion en heure de Paris (comme perf.csv)."""
    t = pd.to_datetime(serie)
    if t.dt.tz is None:
        t = t.dt.tz_localize("UTC")
    return t.dt.tz_convert("Europe/Paris").dt.tz_localize(None)


def lire_parquet(path: Path, columns=None) -> pd.DataFrame:
    try:
        # pyarrow ignore les fichiers _SUCCESS / _spark_metadata écrits par Spark
        return ds.dataset(path, format="parquet").to_table(columns=columns).to_pandas()
    except Exception:
        return pd.DataFrame()  # fichier en cours d'écriture : on réessaiera au prochain tour


@st.cache_data(show_spinner=False)
def charger_predictions(_sig) -> pd.DataFrame:
    if _sig is None:
        return pd.DataFrame()
    df = lire_parquet(PRED_DIR)
    if df.empty:
        return df
    for c in ["production_time", "recup_time"]:
        df[c] = en_heure_locale(df[c])
    df["image"] = df["image_path"].str.extract(r"([^/]+)$", expand=False)
    return df.sort_values("production_time").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def charger_stats(_sig) -> pd.DataFrame:
    if _sig is None:
        return pd.DataFrame()
    df = lire_parquet(STATS_DIR)
    if df.empty:
        return df
    for c in ["debut_fenetre", "fin_fenetre"]:
        df[c] = en_heure_locale(df[c])
    return df.sort_values(["debut_fenetre", "predicted_label"]).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def charger_train(_sig) -> pd.DataFrame:
    if _sig is None:
        return pd.DataFrame()
    return lire_parquet(TRAIN_DIR, columns=["label"])


@st.cache_data(show_spinner=False)
def charger_perf(_sig) -> pd.DataFrame:
    if _sig is None:
        return pd.DataFrame()
    try:
        df = pd.read_csv(PERF_CSV, sep=";")
    except Exception:
        return pd.DataFrame()
    if df.empty:
        return df

    df["heure_production"] = pd.to_datetime(df["heure_production"])
    df["heure_ecriture"] = pd.to_datetime(df["heure_ecriture"])
    df["temps_total_ms"] = df["temps_recuperation_ms"] + df["temps_ecriture_ms"]
    df = df.sort_values("heure_production").reset_index(drop=True)

    # découpage en tests (perf.csv accumule tous les tests)
    gap = df["heure_production"].diff().dt.total_seconds()
    df["test"] = (gap.isna() | (gap > PAUSE_TEST)).cumsum()
    return df


# ----------------------------------------------------------------------
# 2. Barre latérale
# ----------------------------------------------------------------------
st.sidebar.title("Réglages")
refresh_s = st.sidebar.slider("Rafraîchissement (s)", 1, 10, 2)
bloc = st.sidebar.radio("Médiane par bloc de", [1, 10, 100], index=2, horizontal=True)
st.sidebar.caption(f"Prédictions : `{PRED_DIR.relative_to(ROOT)}/`")
st.sidebar.caption(f"Stats fenêtrées : `{STATS_DIR.relative_to(ROOT)}/`")
st.sidebar.caption(f"Perf : `{PERF_CSV.relative_to(ROOT)}`")

st.title("Classification d'images en temps réel — lys / tulipes")


# ----------------------------------------------------------------------
# 3. Phase 1 : entraînement (données statiques, pas besoin de rafraîchir)
# ----------------------------------------------------------------------
with st.expander("Phase 1 — entraînement du modèle", expanded=False):
    train = charger_train(signature_dossier(TRAIN_DIR))
    if train.empty:
        st.caption("Pas de données dans output/train/ (phase 1 pas encore lancée ?)")
    else:
        repartition = train["label"].value_counts().reindex(CLASSES, fill_value=0)
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Données d'entraînement", f"{len(train)}",
                  help="Phase 1 (data/Train) + feedback écrit par le Consumer en mode predict")
        p2.metric("dont lys", f"{repartition['lys']}")
        p3.metric("dont tulipes", f"{repartition['tulipes']}")
        if MODEL.exists():
            date_modele = datetime.fromtimestamp(MODEL.stat().st_mtime)
            p4.metric("Modèle ONNX exporté", f"{date_modele:%d/%m %H:%M}")
        else:
            p4.metric("Modèle ONNX exporté", "—")
        st.caption("Phase 1 : Producer → data/Train → Consumer (mode train) → features + labels → "
                   "train.py → model.onnx. Phase 2 : le Consumer (mode predict) renvoie chaque image "
                   "prédite + son vrai label dans output/train (feedback) ; train.py --loop "
                   "réentraîne et le Consumer recharge le modèle à chaud.")


# ----------------------------------------------------------------------
# 4. Tableau de bord, rafraîchi tout seul toutes les refresh_s secondes
#    (st.fragment : seule cette partie se recharge, pas toute la page)
# ----------------------------------------------------------------------
@st.fragment(run_every=refresh_s)
def tableau_de_bord():
    preds = charger_predictions(signature_dossier(PRED_DIR))
    perf = charger_perf(signature_fichier(PERF_CSV))
    stats = charger_stats(signature_dossier(STATS_DIR))

    if preds.empty:
        st.info("En attente des premières prédictions dans output/predictions/ … "
                "(consumer lancé en mode predict ?)")
        return

    # test en cours = dernier test de perf.csv
    perf_test = perf[perf["test"] == perf["test"].max()] if not perf.empty else perf

    # --- KPIs ---------------------------------------------------------
    n = len(preds)
    accuracy = preds["correct"].mean()
    confiance = preds["probability"].mean()

    if len(perf_test) >= 2:
        duree_s = (perf_test["heure_ecriture"].max() - perf_test["heure_production"].min()).total_seconds()
        debit = len(perf_test) / duree_s if duree_s > 0 else 0.0
        latence = perf_test["temps_total_ms"].median()
    else:
        debit, latence = None, None

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Images prédites", f"{n}")
    c2.metric("Accuracy", f"{accuracy:.1%}")
    c3.metric("Confiance moyenne", f"{confiance:.1%}")
    c4.metric("Débit (test en cours)", f"{debit:.1f} img/s" if debit is not None else "—")
    c5.metric("Latence médiane", f"{latence:.0f} ms" if latence is not None else "—")

    derniere = preds["recup_time"].max()
    st.caption(f"Dernière image traitée : {derniere:%H:%M:%S} · "
               f"test en cours : {len(perf_test)} image(s)")

    st.divider()

    # --- Courbe + matrice de confusion --------------------------------
    g1, g2 = st.columns([2, 1])

    with g1:
        st.subheader("Images traitées en fonction du temps")
        if len(perf_test) >= 2:
            courbe = perf_test.sort_values("heure_ecriture").reset_index(drop=True)
            t0 = courbe["heure_production"].min()
            courbe["Temps écoulé (s)"] = (courbe["heure_ecriture"] - t0).dt.total_seconds()
            courbe["Images écrites"] = range(1, len(courbe) + 1)
            st.line_chart(courbe, x="Temps écoulé (s)", y="Images écrites", height=300)
        else:
            st.caption("Pas encore assez de points dans perf.csv.")

    with g2:
        st.subheader("Matrice de confusion")
        matrice = pd.crosstab(
            preds["true_label"], preds["predicted_label"],
            rownames=["Vrai"], colnames=["Prédit"],
        ).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
        st.dataframe(matrice, width="stretch")
        st.caption("Diagonale = bonnes prédictions")

    # --- 10 dernières prédictions --------------------------------------
    st.subheader("10 dernières prédictions")
    dernieres = (
        preds.sort_values(["recup_time", "production_time"], ascending=False)
        .head(10)
        .assign(
            resultat=lambda d: d["correct"].map({True: "✅", False: "❌"}),
            heure=lambda d: d["recup_time"].dt.strftime("%H:%M:%S"),
        )[["heure", "image", "true_label", "predicted_label", "probability", "resultat"]]
        .rename(columns={
            "heure": "Heure", "image": "Image", "true_label": "Vrai label",
            "predicted_label": "Prédit", "probability": "Confiance", "resultat": "OK",
        })
    )
    st.dataframe(
        dernieres,
        hide_index=True,
        width="stretch",
        column_config={
            "Confiance": st.column_config.ProgressColumn(
                "Confiance", min_value=0.0, max_value=1.0, format="%.2f"
            )
        },
    )

    # --- NOUVEAU : statistiques par fenêtre de 30 s (output/stats) -----
    st.divider()
    st.subheader("Statistiques par fenêtre de 30 s (agrégation Structured Streaming)")
    if stats.empty:
        st.caption("Pas encore de fenêtre fermée dans output/stats/ "
                   "(une fenêtre n'est écrite qu'une fois le watermark de 10 s dépassé).")
    else:
        stats = stats.assign(Fenêtre=stats["debut_fenetre"].dt.strftime("%H:%M:%S"))
        s1, s2 = st.columns(2)

        with s1:
            volumes = stats.pivot_table(
                index="Fenêtre", columns="predicted_label",
                values="nb_images", aggfunc="sum", fill_value=0,
            )
            st.caption("Images prédites par fenêtre et par classe prédite")
            st.bar_chart(volumes, height=260)

        with s2:
            # accuracy globale de la fenêtre = moyenne pondérée par nb_images
            par_fenetre = (
                stats.assign(bonnes=stats["accuracy"] * stats["nb_images"])
                .groupby("Fenêtre")[["bonnes", "nb_images"]].sum()
            )
            acc_fenetre = (par_fenetre["bonnes"] / par_fenetre["nb_images"]).rename("Accuracy")
            st.caption("Accuracy par fenêtre (toutes classes)")
            st.line_chart(acc_fenetre, height=260)

        st.dataframe(
            stats[["Fenêtre", "predicted_label", "nb_images", "accuracy", "proba_moyenne"]]
            .rename(columns={
                "predicted_label": "Classe prédite", "nb_images": "Images",
                "accuracy": "Précision", "proba_moyenne": "Confiance moy.",
            }),
            hide_index=True,
            width="stretch",
            column_config={
                "Précision": st.column_config.NumberColumn(format="%.2f"),
                "Confiance moy.": st.column_config.NumberColumn(format="%.2f"),
            },
        )
        st.caption("Fenêtres de 30 s, watermark 10 s : la fenêtre en cours n'apparaît "
                   "qu'une fois fermée. « Précision » = part de bonnes prédictions "
                   "parmi les images prédites dans cette classe.")

    # --- Suivi par image (timestamps de perf.csv) ----------------------
    st.divider()
    st.subheader("Suivi par image : horodatage")
    if perf_test.empty:
        st.caption("perf.csv vide pour l'instant.")
    else:
        t1, t2 = st.columns([3, 2])
        with t1:
            suivi = (
                perf_test.sort_values("heure_ecriture", ascending=False)
                .head(20)
                .assign(
                    production=lambda d: d["heure_production"].dt.strftime("%H:%M:%S.%f").str[:-3],
                    ecriture=lambda d: d["heure_ecriture"].dt.strftime("%H:%M:%S.%f").str[:-3],
                )[["image", "production", "ecriture", "temps_recuperation_ms", "temps_ecriture_ms", "temps_total_ms"]]
                .rename(columns={
                    "image": "Image", "production": "Heure production", "ecriture": "Heure écriture",
                    "temps_recuperation_ms": "Récup. (ms)", "temps_ecriture_ms": "Traitement (ms)",
                    "temps_total_ms": "Total (ms)",
                })
            )
            st.dataframe(suivi, hide_index=True, width="stretch", height=300)

        with t2:
            par_bloc = (
                perf_test.sort_values("heure_ecriture").reset_index(drop=True)
                .assign(Bloc=lambda d: d.index // bloc + 1)
                .groupby("Bloc")["temps_total_ms"].median()
                .rename("Médiane (ms)")
            )
            st.caption(f"Médiane du temps total par bloc de {bloc} image(s)")
            st.line_chart(par_bloc, height=260)
            st.metric("Temps médian de traitement d'une image",
                      f"{perf_test['temps_ecriture_ms'].median():.0f} ms",
                      help="récupération → écriture du résultat (features + inférence + écriture)")


tableau_de_bord()
