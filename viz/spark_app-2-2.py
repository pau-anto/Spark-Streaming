# ======================================================================
# VISUALISATION TEMPS RÉEL — Streamlit, version 2 (nouveau front)
#   Mêmes données que spark_app-2.py :
#     output/predictions/ (parquet), output/stats/ (parquet),
#     output/train/ (parquet, phase 1) et output/perf.csv
#   Seule l'apparence change : thème prune / orange de la soutenance,
#   cartes KPI, graphiques Altair.
#   lancement depuis la racine du repo :  streamlit run viz/spark_app_v2.py
# ======================================================================

from datetime import datetime
from pathlib import Path

import altair as alt
import pandas as pd
import pyarrow.dataset as ds
import streamlit as st

# ----------------------------------------------------------------------
# Chemins (identiques à la v1)
# ----------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
PRED_DIR = ROOT / "output" / "predictions"
STATS_DIR = ROOT / "output" / "stats"
TRAIN_DIR = ROOT / "output" / "train"
PERF_CSV = ROOT / "output" / "perf.csv"
MODEL = ROOT / "ml-service" / "model" / "model.onnx"

CLASSES = ["lys", "tulipes"]
PAUSE_TEST = 30  # > 30 s sans image = nouveau test (comme analyse/plot_perf.py)

# ----------------------------------------------------------------------
# Palette (reprise de la présentation)
# ----------------------------------------------------------------------
PRUNE = "#4B1D45"
PRUNE_CLAIR = "#F5ECF2"
ORANGE = "#E4572E"
VERT = "#2E7D4F"
ENCRE = "#2A1A28"
GRIS = "#7A6A77"
COULEURS_CLASSES = {"lys": PRUNE, "tulipes": ORANGE}

st.set_page_config(page_title="Classification temps réel", page_icon="🌷", layout="wide")

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Inter:wght@400;500;600&display=swap');
    html, body, [class*="css"], .stMarkdown, .stCaption {{ font-family: 'Inter', sans-serif; }}
    .stApp {{ background: #FFFFFF; }}
    header[data-testid="stHeader"] {{ background: transparent; }}
    .block-container {{ padding-top: 1.2rem; max-width: 1400px; }}
    section[data-testid="stSidebar"] {{ background: {PRUNE}; }}
    section[data-testid="stSidebar"] * {{ color: #F7EEF4 !important; }}
    section[data-testid="stSidebar"] code {{ background: rgba(255,255,255,0.12) !important; }}
    h2, h3 {{ font-family: 'Fraunces', serif !important; color: {PRUNE} !important; }}

    .hero {{ background: {PRUNE}; border-radius: 18px; padding: 26px 32px; color: #fff;
             display: flex; justify-content: space-between; align-items: center; gap: 24px;
             margin-bottom: 18px; }}
    .hero h1 {{ font-family: 'Fraunces', serif; font-size: 2.1rem; margin: 0; color: #fff; line-height: 1.15; }}
    .hero p {{ margin: 6px 0 0 0; color: #E9D6E3; font-size: 0.95rem; }}
    .pill {{ border-radius: 999px; padding: 6px 14px; font-weight: 600; font-size: 0.85rem;
             white-space: nowrap; }}
    .pill.live {{ background: {ORANGE}; color: #fff; }}
    .pill.idle {{ background: rgba(255,255,255,0.15); color: #fff; }}
    .dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #fff;
            margin-right: 7px; animation: blink 1.2s infinite; }}
    @keyframes blink {{ 50% {{ opacity: 0.2; }} }}

    .kpis {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 14px; margin: 4px 0 6px 0; }}
    @media (max-width: 1000px) {{ .kpis {{ grid-template-columns: repeat(2, 1fr); }} }}
    .kpi {{ background: {PRUNE_CLAIR}; border-radius: 14px; padding: 16px 18px; }}
    .kpi .lbl {{ color: {GRIS}; font-size: 0.78rem; text-transform: uppercase; letter-spacing: .06em;
                 font-weight: 600; }}
    .kpi .val {{ font-family: 'Fraunces', serif; font-size: 2.1rem; color: {PRUNE}; line-height: 1.1;
                 margin-top: 4px; }}
    .kpi.accent .val {{ color: {ORANGE}; }}
    .kpi.good .val {{ color: {VERT}; }}
    .kpi .sub {{ color: {GRIS}; font-size: 0.8rem; margin-top: 2px; }}

    .flux {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: 6px 0 4px 0; }}
    @media (max-width: 1000px) {{ .flux {{ grid-template-columns: repeat(2, 1fr); }} }}
    .carte {{ border-radius: 10px; padding: 8px 12px; font-size: 0.82rem; 
              background: #fff; border: 1px solid #EADDE6; }}
    .carte b {{ display: block; color: {ENCRE}; font-size: 0.85rem; overflow: hidden;
                text-overflow: ellipsis; white-space: nowrap; }}
    .carte .tag {{ display: inline-block; border-radius: 6px; padding: 1px 8px; color: #fff;
                   font-weight: 600; margin-right: 6px; }}
    .carte.ko {{ background: #FFF1EC; border-color: #F6C3B2; }}
    .muted {{ color: {GRIS}; font-size: 0.85rem; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------
# 1. Chargement des données (logique identique à la v1)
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
        return ds.dataset(path, format="parquet").to_table(columns=columns).to_pandas()
    except Exception:
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def charger_predictions(_sig) -> pd.DataFrame:
    if _sig is None:
        return pd.DataFrame()
    df = lire_parquet(PRED_DIR)
    if df.empty:
        return df
    for c in ["production_time", "recup_time"]:
        df[c] = en_heure_locale(df[c])
    df["image"] = df["image_path"].str.extract(r"([^/\\]+)$", expand=False)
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
    gap = df["heure_production"].diff().dt.total_seconds()
    df["test"] = (gap.isna() | (gap > PAUSE_TEST)).cumsum()
    return df


# ----------------------------------------------------------------------
# 2. Petits composants d'affichage
# ----------------------------------------------------------------------
def kpi(label, valeur, sous_titre="", style=""):
    return (f'<div class="kpi {style}"><div class="lbl">{label}</div>'
            f'<div class="val">{valeur}</div><div class="sub">{sous_titre}</div></div>')


def theme_graphique(chart, hauteur=280):
    return (
        chart.properties(height=hauteur)
        .configure_view(strokeWidth=0)
        .configure_axis(labelColor=GRIS, titleColor=GRIS, gridColor="#EFE6EC",
                        domainColor="#D9CBD4", labelFont="Inter", titleFont="Inter")
        .configure_legend(labelColor=ENCRE, titleColor=GRIS, orient="top", labelFont="Inter")
    )


ECHELLE_CLASSES = alt.Scale(domain=CLASSES, range=[COULEURS_CLASSES[c] for c in CLASSES])


# ----------------------------------------------------------------------
# 3. Barre latérale
# ----------------------------------------------------------------------
st.sidebar.markdown("## Réglages")
refresh_s = st.sidebar.slider("Rafraîchissement (s)", 1, 10, 2)
bloc = st.sidebar.radio("Médiane par bloc de", [1, 10, 100], index=2, horizontal=True)
st.sidebar.markdown("---")
st.sidebar.caption(f"Prédictions : `{PRED_DIR.relative_to(ROOT)}/`")
st.sidebar.caption(f"Stats fenêtrées : `{STATS_DIR.relative_to(ROOT)}/`")
st.sidebar.caption(f"Perf : `{PERF_CSV.relative_to(ROOT)}`")


# ----------------------------------------------------------------------
# 4. Phase 1 : entraînement (statique)
# ----------------------------------------------------------------------
def bloc_phase1():
    train = charger_train(signature_dossier(TRAIN_DIR))
    with st.expander("Phase 1 — entraînement du modèle", expanded=False):
        if train.empty:
            st.caption("Pas de données dans output/train/ (phase 1 pas encore lancée ?)")
            return
        repartition = train["label"].value_counts().reindex(CLASSES, fill_value=0)
        date_modele = (f"{datetime.fromtimestamp(MODEL.stat().st_mtime):%d/%m %H:%M}"
                       if MODEL.exists() else "—")
        st.markdown(
            '<div class="kpis" style="grid-template-columns: repeat(3, 1fr)">'
            + kpi("Images d'entraînement", f"{len(train)}")
            + kpi("Répartition", " / ".join(f"{n}" for n in repartition.values),
                  " / ".join(repartition.index))
            + kpi("Modèle ONNX exporté", date_modele, "ml-service/model/model.onnx", "accent")
            + "</div>",
            unsafe_allow_html=True,
        )
        st.caption("Producer → data/Train → Consumer (mode train) → features + labels → "
                   "ml-service/train.py → model.onnx")


# ----------------------------------------------------------------------
# 5. Tableau de bord rafraîchi toutes les refresh_s secondes
# ----------------------------------------------------------------------
@st.fragment(run_every=refresh_s)
def tableau_de_bord():
    preds = charger_predictions(signature_dossier(PRED_DIR))
    perf = charger_perf(signature_fichier(PERF_CSV))
    stats = charger_stats(signature_dossier(STATS_DIR))

    # --- Bandeau ------------------------------------------------------
    if preds.empty:
        statut = '<span class="pill idle">En attente</span>'
    else:
        age = (datetime.now() - preds["recup_time"].max()).total_seconds()
        statut = ('<span class="pill live"><span class="dot"></span>En direct</span>' if age < 15
                  else f'<span class="pill idle">Dernière image {preds["recup_time"].max():%H:%M:%S}</span>')
    st.markdown(
        f"""<div class="hero"><div>
              <h1>Lys ou tulipe ? Classification en temps réel</h1>
              <p>Producer Spark Core → Consumer Structured Streaming + ONNX → Streamlit</p>
            </div>{statut}</div>""",
        unsafe_allow_html=True,
    )

    bloc_phase1()

    if preds.empty:
        st.info("En attente des premières prédictions dans output/predictions/ … "
                "(consumer lancé en mode predict ?)")
        return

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

    st.markdown(
        '<div class="kpis">'
        + kpi("Images prédites", f"{n}", f"test en cours : {len(perf_test)}")
        + kpi("Accuracy", f"{accuracy:.1%}", f"{int(preds['correct'].sum())} bonnes", "good")
        + kpi("Confiance moyenne", f"{confiance:.1%}")
        + kpi("Débit", f"{debit:.1f}" if debit is not None else "—", "img/s (test en cours)")
        + kpi("Latence médiane", f"{latence:.0f}" if latence is not None else "—",
              "ms, production → écriture", "accent")
        + "</div>",
        unsafe_allow_html=True,
    )

    # --- Flux des dernières images (cartes) ---------------------------
    dernieres = preds.sort_values(["recup_time", "production_time"], ascending=False).head(8)
    cartes = []
    for _, r in dernieres.iterrows():
        couleur = COULEURS_CLASSES.get(r["predicted_label"], GRIS)
        ok = bool(r["correct"])
        cartes.append(
            f'<div class="carte {"" if ok else "ko"}"><b title="{r["image"]}">{r["image"]}</b>'
            f'<span class="tag" style="background:{couleur}">{r["predicted_label"]}</span>'
            f'{r["probability"]:.0%} · {"✓" if ok else "✗ vrai : " + str(r["true_label"])}'
            f'<div class="muted">{r["recup_time"]:%H:%M:%S}</div></div>'
        )
    st.markdown("### Dernières images classées")
    st.markdown(f'<div class="flux">{"".join(cartes)}</div>', unsafe_allow_html=True)

    # --- Courbe + matrice ----------------------------------------------
    g1, g2 = st.columns([2, 1], gap="large")
    with g1:
        st.markdown("### Images traitées au fil du temps")
        if len(perf_test) >= 2:
            courbe = perf_test.sort_values("heure_ecriture").reset_index(drop=True)
            t0 = courbe["heure_production"].min()
            courbe["t"] = (courbe["heure_ecriture"] - t0).dt.total_seconds()
            courbe["n"] = range(1, len(courbe) + 1)
            base = alt.Chart(courbe).encode(
                x=alt.X("t:Q", title="Temps écoulé (s)"),
                y=alt.Y("n:Q", title="Images écrites"),
            )
            chart = (base.mark_area(color=PRUNE, opacity=0.12)
                     + base.mark_line(color=PRUNE, strokeWidth=2.5))
            st.altair_chart(theme_graphique(chart, 300), width="stretch")
        else:
            st.caption("Pas encore assez de points dans perf.csv.")

    with g2:
        st.markdown("### Matrice de confusion")
        matrice = (
            pd.crosstab(preds["true_label"], preds["predicted_label"])
            .reindex(index=CLASSES, columns=CLASSES, fill_value=0)
            .rename_axis(index="Vrai", columns="Prédit")
            .stack().rename("n").reset_index()
        )
        matrice["diag"] = matrice["Vrai"] == matrice["Prédit"]
        base = alt.Chart(matrice).encode(
            x=alt.X("Prédit:N", sort=CLASSES, axis=alt.Axis(orient="top", labelAngle=0)),
            y=alt.Y("Vrai:N", sort=CLASSES),
        )
        carres = base.mark_rect(cornerRadius=8).encode(
            color=alt.condition("datum.diag", alt.value(PRUNE), alt.value("#F6D5C9")),
        )
        textes = base.mark_text(font="Fraunces", fontSize=30, fontWeight=700).encode(
            text="n:Q",
            color=alt.condition("datum.diag", alt.value("#FFFFFF"), alt.value(ORANGE)),
        )
        st.altair_chart(theme_graphique(carres + textes, 260), width="stretch")
        st.caption("Prune = bonnes prédictions, orange = erreurs")

    # --- Fenêtres de 30 s ----------------------------------------------
    st.markdown("### Fenêtres de 30 s (Structured Streaming, watermark 10 s)")
    if stats.empty:
        st.caption("Pas encore de fenêtre fermée dans output/stats/ "
                   "(une fenêtre n'est écrite qu'une fois le watermark de 10 s dépassé).")
    else:
        stats = stats.assign(Fenêtre=stats["debut_fenetre"].dt.strftime("%H:%M:%S"))
        s1, s2 = st.columns(2, gap="large")
        with s1:
            barres = alt.Chart(stats).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                x=alt.X("Fenêtre:N", title="Début de fenêtre", axis=alt.Axis(labelAngle=-40)),
                y=alt.Y("sum(nb_images):Q", title="Images"),
                color=alt.Color("predicted_label:N", title="Classe prédite", scale=ECHELLE_CLASSES),
                xOffset="predicted_label:N",
                tooltip=["Fenêtre", "predicted_label", "nb_images"],
            )
            st.altair_chart(theme_graphique(barres, 260), width="stretch")
        with s2:
            par_fenetre = (
                stats.assign(bonnes=stats["accuracy"] * stats["nb_images"])
                .groupby("Fenêtre", as_index=False)[["bonnes", "nb_images"]].sum()
            )
            par_fenetre["Accuracy"] = par_fenetre["bonnes"] / par_fenetre["nb_images"]
            base = alt.Chart(par_fenetre).encode(
                x=alt.X("Fenêtre:N", title="Début de fenêtre", axis=alt.Axis(labelAngle=-40)),
                y=alt.Y("Accuracy:Q", title="Accuracy",
                        scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                tooltip=["Fenêtre", alt.Tooltip("Accuracy:Q", format=".1%"), "nb_images"],
            )
            ligne = base.mark_line(color=VERT, strokeWidth=2.5) + base.mark_point(
                color=VERT, filled=True, size=60)
            st.altair_chart(theme_graphique(ligne, 260), width="stretch")
        with st.expander("Détail des fenêtres"):
            st.dataframe(
                stats[["Fenêtre", "predicted_label", "nb_images", "accuracy", "proba_moyenne"]]
                .rename(columns={"predicted_label": "Classe prédite", "nb_images": "Images",
                                 "accuracy": "Précision", "proba_moyenne": "Confiance moy."}),
                hide_index=True, width="stretch",
                column_config={
                    "Précision": st.column_config.NumberColumn(format="%.2f"),
                    "Confiance moy.": st.column_config.NumberColumn(format="%.2f"),
                },
            )
            st.caption("« Précision » = part de bonnes prédictions parmi les images "
                       "prédites dans cette classe.")

    # --- Horodatage par image ------------------------------------------
    st.markdown("### Horodatage par image")
    if perf_test.empty:
        st.caption("perf.csv vide pour l'instant.")
        return
    t1, t2 = st.columns([3, 2], gap="large")
    with t1:
        suivi = (
            perf_test.sort_values("heure_ecriture", ascending=False).head(20)
            .assign(
                production=lambda d: d["heure_production"].dt.strftime("%H:%M:%S.%f").str[:-3],
                ecriture=lambda d: d["heure_ecriture"].dt.strftime("%H:%M:%S.%f").str[:-3],
            )[["image", "production", "ecriture", "temps_recuperation_ms",
               "temps_ecriture_ms", "temps_total_ms"]]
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
            .groupby("Bloc", as_index=False)["temps_total_ms"].median()
        )
        base = alt.Chart(par_bloc).encode(
            x=alt.X("Bloc:Q", title=f"Bloc de {bloc} image(s)", axis=alt.Axis(format="d", tickMinStep=1)),
            y=alt.Y("temps_total_ms:Q", title="Médiane (ms)"),
            tooltip=["Bloc", alt.Tooltip("temps_total_ms:Q", format=".0f")],
        )
        chart = base.mark_line(color=ORANGE, strokeWidth=2.5) + base.mark_point(
            color=ORANGE, filled=True, size=40)
        st.altair_chart(theme_graphique(chart, 220), width="stretch")
        st.markdown(
            kpi("Temps médian de traitement", f"{perf_test['temps_ecriture_ms'].median():.0f} ms",
                "récupération → écriture (features + inférence + écriture)", "accent"),
            unsafe_allow_html=True,
        )


tableau_de_bord()
