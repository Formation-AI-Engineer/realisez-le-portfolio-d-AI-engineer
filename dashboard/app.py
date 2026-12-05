"""Dashboard de la boucle MLOps (étape 4).

    uv run streamlit run dashboard/app.py

Il lit les résultats d'un rejeu (``reports/<rejeu>/cycles.jsonl``, voir ``dashboard/data.py``)
et répond aux questions du métier : quel modèle est en service, comment évolue sa
performance, quand la dérive apparaît, pourquoi on a réentraîné, promu ou refusé, et ce
que la boucle rapporte par rapport à un modèle jamais remplacé.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dashboard import data  # noqa: E402
from dashboard.data import Replay, list_replays, load_replay  # noqa: E402

MLFLOW_UI = os.environ.get("MLFLOW_UI_URL", "http://localhost:5000")
# Vitrine en ligne (palier 2, Space Hugging Face) : résultats exportés, sans MLflow à ouvrir
# ni rapport Evidently (valeurs individuelles des clients, non publiées).
VITRINE = os.environ.get("VITRINE", "") == "1"
REPO_URL = "https://github.com/Formation-AI-Engineer/realisez-le-portfolio-d-AI-engineer"
PORTFOLIO_URL = "https://formation-ai-engineer.github.io/realisez-le-portfolio-d-AI-engineer/"

st.set_page_config(page_title="Boucle MLOps — scoring crédit", page_icon="🔁", layout="wide")

# Palette de référence (validée : séparation daltonisme et contraste), pas clair / sombre.
DARK = getattr(getattr(st.context, "theme", None), "type", "light") == "dark"
SERIES = (["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"] if DARK
          else ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"])
LOOP, NO_LOOP = SERIES[0], SERIES[1]  # avec la boucle / modèle initial jamais remplacé
NEUTRAL = "#9c9c9c" if DARK else "#666666"
GRID = "#383838" if DARK else "#e5e5e5"
SEQ = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # séquentiel bleu
if DARK:
    SEQ = ["#191919", "#0e3d7e", "#1757ac", "#2370cd", "#519ced", "#b6d5f8"]


def layout(fig: go.Figure, height: int = 320, **kw) -> go.Figure:
    settings = dict(
        height=height, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    fig.update_layout(**{**settings, **kw})
    fig.update_xaxes(showgrid=False, linecolor=GRID, dtick=1, title="lot")
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def fmt(x: float | None, digits: int = 3) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{digits}f}"


# ------------------------------------------------------------------------------ données

replays = list_replays()
if not replays:
    st.title("Boucle MLOps — scoring crédit")
    st.warning(f"Aucun rejeu dans `{data.REPORTS_DIR}`. Lancer `uv run python scripts/run_cycle.py "
               "--all` pour en produire un.")
    st.stop()

with st.sidebar:
    st.header("Rejeu")
    name = st.selectbox("Scénario rejoué", replays, help="Un rejeu = le scénario complet : "
                        "modèle initial, puis un cycle par lot.")
    replay: Replay = load_replay(name)
    th = replay.thresholds
    st.markdown("**Règles appliquées**")
    st.markdown(
        f"- Réentraîner si dérive du score (KS, p < {th['score_p_value']}) **et** "
        f"(baisse d'AUC > {fmt(th.get('max_auc_drop'))} **ou** hausse du coût > "
        f"{fmt(th.get('max_cost_increase'))})\n"
        "- Promouvoir si le challenger a un coût plus bas, sans perte d'AUC notable, "
        "sur le même jeu de test"
    )
    if VITRINE:
        st.link_button("Portfolio (projet personnel)", PORTFOLIO_URL + "projet-personnel/")
        st.link_button("Code source (GitHub)", REPO_URL)
    else:
        st.link_button("Ouvrir MLflow (registre, runs)", MLFLOW_UI)

cycles, ev = replay.cycles, replay.evaluated
spans = replay.version_spans()

st.title("Boucle MLOps — scoring crédit")
st.caption(f"Prêt à Dépenser · {replay.name} · {len(ev)} lots évalués de 25 000 demandes · "
           "le métier découvre les défauts un lot plus tard : chaque cycle évalue le lot "
           "précédent, décide, puis sert le lot suivant.")
if VITRINE:
    st.info("**Vitrine en ligne** : résultats d'un rejeu exporté depuis la boucle locale "
            "(MLflow, Postgres, API, `docker compose`). Seules des métriques agrégées par lot "
            "sont publiées : ni données Home Credit, ni rapports Evidently détaillés.")

# --------------------------------------------------------------------------- indicateurs

last = ev.iloc[-1] if len(ev) else None
promoted = int((cycles["promoted"] == True).sum())  # noqa: E712 (None possible)
refused = int((cycles["promoted"] == False).sum())  # noqa: E712
c1, c2, c3, c4 = st.columns(4)
c1.metric("Modèle en service", f"v{cycles['champion_after'].iloc[-1]}",
          help="Version du registre MLflow qui porte l'alias @champion à la fin du rejeu.")
c2.metric("Réentraînements", int(cycles["retrain"].sum()),
          help="Cycles où la règle de déclenchement a demandé un challenger.")
c3.metric("Promotions / refus", f"{promoted} / {refused}")
if last is not None and not math.isnan(last["initial_cost"]):
    gain = last["initial_cost"] - last["cost"]
    c4.metric(f"Coût métier au lot {int(last['evaluated_batch'])}", fmt(last["cost"]),
              delta=f"{-gain:+.3f} par rapport au modèle initial", delta_color="inverse",
              help="Coût moyen par demande (faux négatif = 10, faux positif = 1). Comparé au "
              "coût qu'aurait eu le modèle initial s'il n'avait jamais été remplacé.")
elif last is not None:
    c4.metric(f"Coût métier au lot {int(last['evaluated_batch'])}", fmt(last["cost"]))

# ------------------------------------------------------------------------ frise versions

st.subheader("Versions en service")
fig = go.Figure()
for i, (version, first, lastlot) in enumerate(spans):
    color = SERIES[i % len(SERIES)]
    fig.add_trace(go.Bar(
        y=[""], x=[lastlot - first + 1], base=[first - 0.5], orientation="h",
        marker=dict(color=color, line=dict(width=2, color="rgba(0,0,0,0)")),
        text=f"v{version}", textposition="inside", insidetextanchor="middle",
        textfont=dict(color="#191919", size=14), showlegend=False,
        hovertemplate=f"v{version} : lots {first} à {lastlot}<extra></extra>",
    ))
next_version = str(cycles["champion_after"].iloc[-1])
last_lot = max((s[2] for s in spans), default=0)
pending = bool(spans) and next_version != spans[-1][0]
if pending:  # promue au dernier cycle : elle servira le prochain lot
    fig.add_trace(go.Bar(
        y=[""], x=[1], base=[last_lot + 0.5], orientation="h",
        marker=dict(color=SERIES[len(spans) % len(SERIES)], opacity=0.45,
                    pattern=dict(shape="/", fgcolor="#191919", fgopacity=0.25)),
        text=f"v{next_version} →", textposition="inside", insidetextanchor="middle",
        textfont=dict(color="#191919", size=14), showlegend=False,
        hovertemplate=f"v{next_version} : promue au dernier cycle, servira le prochain lot"
                      "<extra></extra>",
    ))
fig.update_layout(barmode="overlay", bargap=0.35)
layout(fig, height=130, hovermode="closest")
fig.update_xaxes(range=[0.5, last_lot + (1.5 if pending else 0.5)],
                 tickvals=list(range(1, last_lot + 1)))
fig.update_yaxes(showgrid=False, showticklabels=False)
st.plotly_chart(fig, width="stretch", theme="streamlit")
changes = [f"v{a[0]} → v{b[0]} au lot {b[1]}" for a, b in zip(spans, spans[1:], strict=False)]
if pending:
    changes.append(f"v{next_version} promue au dernier cycle (servira le prochain lot)")
st.caption("Chaque barre est une version du modèle ; elle sert les lots qu'elle couvre. "
           + ("Changements : " + " · ".join(changes) if changes else "Aucun changement."))

# ----------------------------------------------------------------------- performance

st.subheader("Performance par lot")
has_initial = ev["initial_cost"].notna().any()
has_base = ev["baseline_cost"].notna().any()
col_auc, col_cost = st.columns(2)
for col, key, label, base_key, limit_key, sign in (
    (col_auc, "auc", "AUC (plus haut = mieux)", "baseline_auc", "max_auc_drop", -1),
    (col_cost, "cost", "Coût métier par demande (plus bas = mieux)", "baseline_cost",
     "max_cost_increase", +1),
):
    x = ev["evaluated_batch"].astype(int)
    fig = go.Figure()
    if has_base and th.get(limit_key) is not None:
        limit = ev[base_key] + sign * th[limit_key]
        fig.add_trace(go.Scatter(
            x=x, y=limit, name="seuil de déclenchement", mode="lines",
            line=dict(color=NEUTRAL, width=1.5, dash="dot", shape="hvh"),
            hovertemplate="%{y:.3f}",
        ))
    if has_initial:
        fig.add_trace(go.Scatter(
            x=x, y=ev[f"initial_{key}"], name="sans boucle (modèle initial)",
            mode="lines+markers", line=dict(color=NO_LOOP, width=2),
            marker=dict(size=8, symbol="square"), hovertemplate="%{y:.3f}",
        ))
    fig.add_trace(go.Scatter(
        x=x, y=ev[key], name="avec la boucle (modèle en service)", mode="lines+markers",
        line=dict(color=LOOP, width=2), marker=dict(size=9),
        customdata=ev["served_version"], hovertemplate="%{y:.3f} (v%{customdata})",
    ))
    for _, row in ev[ev["promoted"] == True].iterrows():  # noqa: E712
        fig.add_vline(x=row["evaluated_batch"] + 0.5, line=dict(color=GRID, width=1.5))
    layout(fig)
    col.markdown(f"**{label}**")
    col.plotly_chart(fig, width="stretch", theme="streamlit")
st.caption(
    "Chaque lot est noté par la version en service à ce moment. Le pointillé est le seuil "
    "au-delà duquel la règle déclenche un réentraînement (performance de base de la version "
    "± tolérance calibrée sur les lots 1–2). Un trait vertical marque une promotion : la "
    "nouvelle version sert à partir du lot suivant."
    + ("" if has_initial else " Ce rejeu ne contient pas le contrefactuel « sans boucle » : "
       "relancer un rejeu pour l'obtenir.")
)

# ----------------------------------------------------------------------------- dérive

st.subheader("Dérive des données")
col_ks, col_feat = st.columns([2, 3])
p = ev["score_p_value"].clip(lower=1e-300)
fig = go.Figure(go.Bar(
    x=ev["evaluated_batch"].astype(int), y=-p.apply(math.log10), marker_color=LOOP,
    customdata=ev["score_p_value"], hovertemplate="p = %{customdata:.2g}<extra></extra>",
    name="dérive du score",
))
ks_limit = -math.log10(th["score_p_value"])
fig.add_hline(y=ks_limit, line=dict(color=NEUTRAL, dash="dot"))
fig.add_annotation(x=0, xref="paper", xanchor="left", y=math.log10(ks_limit), yanchor="bottom",
                   text=f"seuil p = {th['score_p_value']}", showarrow=False,
                   font=dict(color=NEUTRAL, size=12))
layout(fig, hovermode="closest", showlegend=False)
fig.update_yaxes(type="log", dtick=1, title=None)
col_ks.markdown("**Dérive du score prédit** (−log₁₀ p du test KS, échelle log)")
col_ks.plotly_chart(fig, width="stretch", theme="streamlit")

dist = replay.distances
if not dist.empty:
    order = dist.max().sort_values(ascending=False).index
    dist = dist[order]
    z = dist.T.to_numpy()
    text = [[f"{v:.2f}" if v > th["feature_distance"] else "" for v in r] for r in z]
    fig = go.Figure(go.Heatmap(
        z=z, x=[str(i) for i in dist.index], y=list(order), colorscale=SEQ, zmin=0,
        text=text, texttemplate="%{text}", xgap=2, ygap=2,
        colorbar=dict(title="distance", thickness=10),
        hovertemplate="%{y}, lot %{x} : %{z:.3f}<extra></extra>",
    ))
    layout(fig, height=520, hovermode="closest")
    col_feat.markdown(f"**Dérive par feature** (valeur affichée au-delà de "
                      f"{th['feature_distance']})")
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)", tickfont=dict(size=11))
    col_feat.plotly_chart(fig, width="stretch", theme="streamlit")
else:
    drifted = ev[["evaluated_batch", "drifted_features"]].copy()
    drifted["drifted_features"] = drifted["drifted_features"].apply(", ".join)
    col_feat.markdown("**Features en dérive par lot**")
    col_feat.dataframe(drifted.rename(columns={"evaluated_batch": "lot",
                                               "drifted_features": "features"}),
                       hide_index=True, width="stretch")
st.caption("Le test KS sur le score déclenche ; la dérive par feature sert au diagnostic "
           "(Wasserstein pour les variables continues, Jensen-Shannon pour les discrètes). "
           "Comparaison toujours faite avec la référence de la version qui a servi le lot.")

# ---------------------------------------------------------------- champion / challenger

rt = replay.retrains
if len(rt):
    st.subheader("Réentraînements : champion contre challenger")
    if rt["test_challenger_cost"].notna().any():
        labels = [f"lot {int(r.evaluated_batch)} · {r.decision}" for r in rt.itertuples()]
        fig = go.Figure()
        for name_, col_, color in (("champion", "test_champion_cost", NO_LOOP),
                                   ("challenger", "test_challenger_cost", LOOP)):
            fig.add_trace(go.Bar(
                x=labels, y=rt[col_], name=name_, marker=dict(color=color, cornerradius=4),
                text=rt[col_].map(lambda v: f"{v:.3f}"), textposition="outside",
                hovertemplate=f"{name_} : %{{y:.3f}}<extra></extra>",
            ))
        layout(fig, barmode="group", bargap=0.3, bargroupgap=0.08, hovermode="closest")
        top = rt[["test_champion_cost", "test_challenger_cost"]].max().max()
        fig.update_yaxes(range=[0, top * 1.15])  # place pour les valeurs au-dessus des barres
        st.markdown("**Coût métier sur le jeu de test commun** (plus bas = mieux)")
        fig.update_xaxes(dtick=None, title=None)
        st.plotly_chart(fig, width="stretch", theme="streamlit")
    st.caption("Champion et challenger sont notés sur la même moitié du dernier lot labellisé, "
               "que le challenger n'a jamais vue, chacun à son propre seuil de décision.")

# -------------------------------------------------------------------- journal décisions

st.subheader("Journal des décisions")
table = pd.DataFrame({
    "lot évalué": ev["evaluated_batch"].astype(int),
    "version": "v" + ev["served_version"].astype(str),
    "AUC": ev["auc"].round(3),
    "coût": ev["cost"].round(3),
    "baisse AUC": ev["auc_drop"].round(3),
    "hausse coût": ev["cost_increase"].round(3),
    "KS p": ev["score_p_value"].map(lambda v: f"{v:.1e}"),
    "features en dérive": ev["drifted_features"].apply(", ".join),
    "décision": ev["decision"],
    "raison": [r.promotion_reason or r.trigger_reason for r in ev.itertuples()],
})
st.dataframe(table.dropna(axis=1, how="all"), hide_index=True, width="stretch")
st.download_button("Télécharger (CSV)", table.to_csv(index=False).encode("utf-8"),
                   file_name=f"{replay.name}-decisions.csv", mime="text/csv")

# --------------------------------------------------------------------- rapport Evidently

reports = ev[ev["drift_report"].notna()]
if len(reports):
    st.subheader("Rapport de dérive détaillé (Evidently)")
    lot = st.selectbox("Lot", reports["evaluated_batch"].astype(int).tolist(),
                       index=len(reports) - 1)
    path = reports.loc[reports["evaluated_batch"] == lot, "drift_report"].iloc[0]
    if st.toggle("Afficher le rapport", value=False, help="Rapport HTML de plusieurs Mo."):
        components.html(Path(path).read_text(encoding="utf-8"), height=900, scrolling=True)
