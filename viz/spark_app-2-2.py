# ======================================================================
# VISUALISATION TEMPS RÉEL — Streamlit, version 2 (nouveau front)
#   Mêmes données que spark_app-2.py :
#     output/predictions/ (parquet),
#     output/train/ (parquet, phase 1) et output/perf.csv
#   Seule l'apparence change : thème prune / orange de la soutenance,
#   cartes KPI, graphiques Altair.
#   lancement depuis la racine du repo :  streamlit run viz/spark_app_v2.py
# ======================================================================

import time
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
DEST_DIR = ROOT / "dest"            # dossier surveillé par le Consumer
SOLO = "solo__"                     # préfixe des images envoyées depuis Streamlit
REF_SOLO_MS = 190                   # médiane mesurée le 14/12 (sweep, batch.size = 1)
REFRESH_S = 2                       # rafraîchissement du tableau de bord (s)
BLOC = 100                          # médiane du temps total par bloc de 100 images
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

st.set_page_config(page_title="Classification temps réel", page_icon="🌷", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Inter:wght@400;500;600&display=swap');
    html, body, [class*="css"], .stMarkdown, .stCaption {{ font-family: 'Inter', sans-serif; }}
    .stApp {{ background: #FFFFFF; }}
    header[data-testid="stHeader"] {{ background: transparent; }}
    .block-container {{ padding-top: 1.2rem; max-width: 1400px; }}
    section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {{ display: none; }}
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
    div[data-testid="stButton"] button[kind="primary"] {{ background: {ORANGE}; border-color: {ORANGE};
                 color: #fff; font-weight: 600; border-radius: 10px; }}
    div[data-testid="stButton"] button[kind="primary"]:hover {{ background: {PRUNE}; border-color: {PRUNE}; }}
    .tag-solo {{ display: inline-block; border-radius: 10px; padding: 2px 14px; color: #fff;
                 font-size: 1.6rem; }}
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
def charger_predictions(sig) -> pd.DataFrame:
    if sig is None:
        return pd.DataFrame()
    df = lire_parquet(PRED_DIR)
    if df.empty:
        return df
    for c in ["production_time", "recup_time"]:
        df[c] = en_heure_locale(df[c])
    df["image"] = df["image_path"].str.extract(r"([^/\\]+)$", expand=False)
    return df.sort_values("production_time").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def charger_train(sig) -> pd.DataFrame:
    if sig is None:
        return pd.DataFrame()
    return lire_parquet(TRAIN_DIR, columns=["label"])


@st.cache_data(show_spinner=False)
def charger_perf(sig) -> pd.DataFrame:
    if sig is None:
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
    # images envoyées depuis Streamlit (« Tester une image ») : mises à part,
    # pour ne pas fausser les chiffres du run affiché
    df["solo"] = df["image"].astype(str).str.startswith(SOLO)
    run = df[~df["solo"]]
    gap = run["heure_production"].diff().dt.total_seconds()
    df["test"] = 0
    df.loc[run.index, "test"] = (gap.isna() | (gap > PAUSE_TEST)).cumsum()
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
# 5. Tableau de bord rafraîchi toutes les REFRESH_S secondes
# ----------------------------------------------------------------------
def donnees_run():
    """Prédictions et perf du run, sans les images envoyées depuis « Tester une image »."""
    preds_all = charger_predictions(signature_dossier(PRED_DIR))
    perf = charger_perf(signature_fichier(PERF_CSV))
    preds = preds_all[~preds_all["image"].astype(str).str.startswith(SOLO)] if not preds_all.empty else preds_all
    perf_run = perf[~perf["solo"]] if not perf.empty else perf
    perf_test = perf_run[perf_run["test"] == perf_run["test"].max()] if not perf_run.empty else perf_run
    return preds_all, preds, perf_test


@st.fragment(run_every=REFRESH_S)
def haut_de_page():
    preds_all, preds, perf_test = donnees_run()

    # --- Bandeau ------------------------------------------------------
    if preds_all.empty:
        statut = '<span class="pill idle">En attente</span>'
    else:
        age = (datetime.now() - preds_all["recup_time"].max()).total_seconds()
        statut = ('<span class="pill live"><span class="dot"></span>En direct</span>' if age < 15
                  else f'<span class="pill idle">Dernière image {preds_all["recup_time"].max():%H:%M:%S}</span>')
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



@st.fragment(run_every=REFRESH_S)
def bas_de_page():
    _, preds, perf_test = donnees_run()
    if preds.empty:
        return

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
                y=alt.Y("n:Q", title="Images écrites", stack=None),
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
            .assign(Bloc=lambda d: d.index // BLOC + 1)
            .groupby("Bloc", as_index=False)["temps_total_ms"].median()
        )
        base = alt.Chart(par_bloc).encode(
            x=alt.X("Bloc:Q", title=f"Bloc de {BLOC} images", axis=alt.Axis(format="d", tickMinStep=1)),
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


# ----------------------------------------------------------------------
# 6. Tester une image (déposée par l'utilisateur)
#    Streamlit joue le rôle du Producer pour UNE image : il l'écrit dans
#    dest/ (fichier .tmp puis renommage, comme le Producer). C'est le Consumer
#    qui la détecte, la prédit et écrit sa ligne dans perf.csv : Streamlit
#    ne fait que lire le résultat. On retrouve ainsi les ~190 ms mesurées.
#    Le vrai label choisi est mis dans le nom du fichier, comme pour le
#    Producer (solo__lys_<horodatage>.jpg) : le Consumer le lit au même endroit.
# ----------------------------------------------------------------------
def deposer_image(contenu: bytes, extension: str, label: str) -> str:
    nom = f"{SOLO}{label}_{int(time.time() * 1000)}{extension}"
    DEST_DIR.mkdir(exist_ok=True)
    tmp = DEST_DIR / f".{nom}.tmp"                   # fichier caché : ignoré par Spark
    tmp.write_bytes(contenu)                         # date de modification = heure de dépôt
    tmp.replace(DEST_DIR / nom)                      # renommage atomique : jamais lu à moitié écrit
    return nom


def attendre_resultat(nom: str, timeout_s: float = 15.0):
    fin = time.time() + timeout_s
    while time.time() < fin:
        try:
            perf = pd.read_csv(PERF_CSV, sep=";")
            ligne = perf[perf["image"] == nom]
            if not ligne.empty:
                return ligne.iloc[-1]
        except Exception:
            pass                                     # perf.csv absent ou en cours d'écriture
        time.sleep(0.3)
    return None


@st.fragment
def tester_une_image():
    st.markdown("### Tester une image")
    st.caption("Déposez une image de lys ou de tulipe : Streamlit l'écrit dans dest/, comme le Producer. "
               "Le Consumer (en mode predict) la détecte, la prédit et écrit ses temps dans perf.csv.")
    if "tests_solo" not in st.session_state:
        st.session_state.tests_solo = []

    f1, f2 = st.columns([3, 2], gap="large")
    with f1:
        fichier = st.file_uploader("Image (.jpg, .jpeg ou .png)", type=["jpg", "jpeg", "png"])
    with f2:
        vrai = st.radio("Vrai label (pour savoir si la prédiction est juste)",
                        ["lys", "tulipes", "je ne sais pas"], horizontal=True)
        envoyer = st.button("Envoyer l'image au Consumer", type="primary", disabled=fichier is None)

    if envoyer and fichier is not None:
        contenu = fichier.getvalue()
        extension = Path(fichier.name).suffix.lower()
        label = vrai if vrai != "je ne sais pas" else "inconnu"
        nom = deposer_image(contenu, extension, label)
        with st.spinner(f"{nom} déposée dans dest/ … en attente du Consumer"):
            ligne = attendre_resultat(nom)
        if ligne is None:
            st.warning("Pas de résultat après 15 s : le Consumer tourne-t-il en mode predict ? "
                       "(une image illisible est aussi ignorée par le Consumer)")
        else:
            preds = lire_parquet(PRED_DIR)
            pred = preds[preds["image_path"].astype(str).str.endswith(nom)] if not preds.empty else preds
            p = pred.iloc[-1] if not pred.empty else None
            detection = int(ligne["temps_recuperation_ms"])
            traitement = int(ligne["temps_ecriture_ms"])
            st.session_state.tests_solo.append({
                "Image": fichier.name,
                "contenu": contenu,
                "Vrai": label,
                "Prédit": p["predicted_label"] if p is not None else "?",
                "Confiance": float(p["probability"]) if p is not None else None,
                "Vrai Label": (bool(p["correct"]) if label != "inconnu" else None) if p is not None else None,
                "Détection (ms)": detection,
                "Traitement (ms)": traitement,
                "Total (ms)": detection + traitement,
            })

    tests = st.session_state.tests_solo
    if not tests:
        st.caption(f"Référence : {REF_SOLO_MS} ms par image seule (médiane mesurée le 14/12).")
        return

    r = tests[-1]
    c1, c2 = st.columns([1, 4], gap="large")
    with c1:
        st.image(r["contenu"], width=170)
        st.caption(r["Image"])
    with c2:
        couleur = COULEURS_CLASSES.get(r["Prédit"], GRIS)
        if r["Vrai Label"] is None:
            verdict = "vrai label non indiqué"
        else:
            verdict = "✓ juste" if r["Vrai Label"] else f"✗ vrai : {r['Vrai']}"
        confiance = f"{r['Confiance']:.0%}" if r["Confiance"] is not None else "—"
        st.markdown(
            '<div class="kpis" style="grid-template-columns: repeat(4, 1fr)">'
            + kpi("Prédiction", f'<span class="tag-solo" style="background:{couleur}">{r["Prédit"]}</span>',
                  f"confiance {confiance} · {verdict}")
            + kpi("Détection", f"{r['Détection (ms)']}", "ms, dépôt → récupération par Spark")
            + kpi("Traitement", f"{r['Traitement (ms)']}", "ms, features + ONNX + écriture")
            + kpi("Total", f"{r['Total (ms)']}", f"ms · référence {REF_SOLO_MS} ms", "accent")
            + "</div>",
            unsafe_allow_html=True,
        )
        if len(tests) >= 2:
            totaux = pd.Series([t["Total (ms)"] for t in tests])
            st.markdown(f"**{len(tests)} images testées : médiane {totaux.median():.0f} ms** "
                        f"(référence {REF_SOLO_MS} ms)")
    if len(tests) >= 2:
        with st.expander("Toutes les images testées"):
            st.dataframe(
                pd.DataFrame(tests).drop(columns=["contenu", "Vrai Label"]).iloc[::-1],
                hide_index=True, width="stretch",
                column_config={"Confiance": st.column_config.NumberColumn(format="%.2f")},
            )


haut_de_page()
tester_une_image()
bas_de_page()