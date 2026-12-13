"""Leakage demonstration app - the SAME campaign scored by two models side by side.

Version A (honest)  : launch-time features only            - test ROC-AUC 0.768
Version B (leaked)  : the same model plus `updates` and
                      `update_frequency`, which are only
                      observable *during* a campaign        - test ROC-AUC 0.905

This app exists to make the leak visible, not to provide advice. Version B scores
higher on every metric and is still useless in practice: a creator deciding on a goal
and a duration has no update count yet, because the campaign has not launched. Slide
the update count and watch Version B's prediction swing while Version A - which only
sees things a creator actually controls - does not move at all.

For the real tool, use app/streamlit_app.py.

Run:  PYTHONPATH=src .venv/bin/streamlit run app/streamlit_app_with_updates.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib
import pandas as pd
import streamlit as st

import recommender as rc

st.set_page_config(page_title="Kickstarter: the cost of leakage", layout="wide")

LEAKY_PATH = ROOT / "models" / "final_model_leaky.joblib"


@st.cache_resource
def _setup():
    honest = rc.load_model()
    if not LEAKY_PATH.exists():
        return honest, None, None, None
    leaky = joblib.load(LEAKY_PATH)
    results = json.loads((ROOT / "reports" / "m4_results.json").read_text())
    cutoff = results["task1_at_risk_definition"]["chosen_threshold"]["success_prob_cutoff"]
    scores = pd.read_csv(ROOT / "reports" / "leakage_experiment.csv")
    return honest, leaky, cutoff, scores


honest, leaky, CUTOFF, scores = _setup()

st.title("Two versions of the same model")
st.caption("A side-by-side demonstration of what post-launch leakage does to a score.")

if leaky is None:
    st.error("models/final_model_leaky.joblib not found. Build it first:\n\n"
             "`PYTHONPATH=src python src/leakage_experiment.py`")
    st.stop()

st.warning(
    "**Version B is not a usable model.** `updates` is the number of posts a creator made "
    "*during* the campaign, so it does not exist at the moment someone is choosing a goal and a "
    "duration - and it partly records the outcome itself, since creators stop posting when a "
    "campaign is visibly failing. It is shown only to measure the leak.",
    icon="⚠️",
)

ref = rc.reference_data()
cats = sorted(ref["category"].unique())
with st.sidebar:
    st.header("Your campaign")
    category = st.selectbox("Category", cats, index=cats.index("Games") if "Games" in cats else 0)
    subs = sorted(ref.loc[ref["category"] == category, "subcategory"].unique())
    subcategory = st.selectbox("Subcategory", subs)
    states = sorted(ref["state"].unique())
    state = st.selectbox("US state", states, index=states.index("CA") if "CA" in states else 0)
    st.divider()
    st.caption("Pre-launch settings - both versions see these")
    goal = st.number_input("Funding goal ($)", 500, 1_000_000, 25_000, step=500)
    duration = st.slider("Duration (days)", 1, 60, 60)
    tiers = st.slider("Number of reward tiers", 1, 20, 5)
    rmin = st.number_input("Cheapest reward ($)", 1, 100, 25)
    rmax = st.number_input("Most expensive reward ($)", 10, 10_000, 1_000)
    month = st.slider("Launch month", 1, 12, 6)
    dow = st.selectbox("Launch weekday", list(range(7)),
                       format_func=lambda d: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][d],
                       index=1)
    st.divider()
    st.caption("Post-launch - ONLY Version B sees this")
    updates = st.slider("Updates posted during the campaign", 0, 40, 0,
                        help="Does not exist before launch. Version A ignores it entirely.")

spec = rc.CampaignSpec(
    category=category, subcategory=subcategory, state=state, goal=float(goal),
    duration_days=float(duration), n_reward_tiers=int(tiers), reward_min=float(rmin),
    reward_max=float(rmax), launch_year=2012, launch_month=int(month), launch_dow=int(dow),
)

row = rc.spec_to_row(spec)
p_honest = float(honest["pipeline"].predict_proba(row[honest["features"]])[:, 1][0])

leaky_row = row.copy()
leaky_row["updates"] = float(updates)
leaky_row["update_frequency"] = float(updates) / max(float(duration), 1.0)
p_leaky = float(leaky["pipeline"].predict_proba(leaky_row[leaky["features"]])[:, 1][0])


def tier(p: float) -> str:
    return "High risk" if p < CUTOFF else ("Medium risk" if p < 0.60 else "Low risk")


left, right = st.columns(2)
with left:
    st.subheader("Version A — launch-time only")
    st.caption("The reported model. Everything it uses, a creator controls before launching.")
    st.metric("Predicted success", f"{p_honest:.0%}", help="Does not change when you move the updates slider.")
    st.write(f"**Risk tier:** {tier(p_honest)}")
    st.caption(f"{len(honest['features'])} features · test ROC-AUC 0.768 · accuracy 0.702")
with right:
    st.subheader("Version B — with post-launch updates")
    st.caption("Same algorithm, same splits, two extra columns that leak the outcome.")
    st.metric("Predicted success", f"{p_leaky:.0%}", delta=f"{(p_leaky - p_honest) * 100:+.0f} pp vs A")
    st.write(f"**Risk tier:** {tier(p_leaky)}")
    st.caption(f"{len(leaky['features'])} features · test ROC-AUC 0.905 · accuracy 0.831")

st.divider()
st.subheader("What the update count does to Version B")

sweep = []
for u in range(0, 41):
    r = row.copy()
    r["updates"] = float(u)
    r["update_frequency"] = float(u) / max(float(duration), 1.0)
    sweep.append({"updates posted": u,
                  "Version A (launch-time only)": p_honest,
                  "Version B (with updates)": float(leaky["pipeline"].predict_proba(r[leaky["features"]])[:, 1][0])})
sweep = pd.DataFrame(sweep).set_index("updates posted")
st.line_chart(sweep)
st.caption(
    "Version A is a flat line: the update count is not one of its inputs, so the campaign's "
    "configuration alone determines the score. Version B sweeps across most of the probability "
    "range on a single post-launch column - which is what a leak looks like."
)

st.divider()
st.subheader("Measured on the held-out test set")
st.dataframe(scores[["features", "n_features", "cv_roc_auc", "val_roc_auc",
                     "test_roc_auc", "test_accuracy", "test_f1"]],
             width="stretch", hide_index=True)
st.caption(
    "`updates` scores 0.814 ROC-AUC entirely on its own — higher than Version A's 23 legitimate "
    "features combined. A genuine feature never does that; the gap is the signature of leakage. "
    "33% of campaigns posted zero updates and 79.7% of those failed, because creators stop posting "
    "when a campaign is visibly dying. The column records the outcome rather than predicting it."
)
