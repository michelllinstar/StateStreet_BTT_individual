"""Milestone 4 Task #5 - interactive prototype.

Run:  PYTHONPATH=src .venv/bin/streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import streamlit as st

import data_setup as ds
import recommender as rc

st.set_page_config(page_title="Kickstarter Campaign Risk Advisor", layout="wide")


@st.cache_resource
def _setup():
    bundle = rc.load_model()
    ref = rc.reference_data()
    results = json.loads((ROOT / "reports" / "m4_results.json").read_text())
    cutoff = results["task1_at_risk_definition"]["chosen_threshold"]["success_prob_cutoff"]
    return bundle, ref, cutoff


bundle, ref, CUTOFF = _setup()

st.title("Kickstarter Campaign Risk Advisor")
st.caption(
    f"Model: {bundle['model_name']} - trained on US campaigns (2009-2012). "
    f"Campaigns below a predicted success probability of {CUTOFF:.0%} are flagged as at risk."
)

cats = sorted(ref["category"].unique())
with st.sidebar:
    st.header("Your campaign")
    category = st.selectbox("Category (fixed)", cats, index=cats.index("Games") if "Games" in cats else 0)
    subs = sorted(ref.loc[ref["category"] == category, "subcategory"].unique())
    subcategory = st.selectbox("Subcategory (fixed)", subs)
    states = sorted(ref["state"].unique())
    state = st.selectbox("US state (fixed)", states, index=states.index("CA") if "CA" in states else 0)
    st.divider()
    st.caption("Actionable settings")
    goal = st.number_input("Funding goal ($)", 500, 1_000_000, 25_000, step=500)
    duration = st.slider("Duration (days)", 1, 60, 60)
    tiers = st.slider("Number of reward tiers", 1, 20, 5)
    rmin = st.number_input("Cheapest reward ($)", 1, 100, 25)
    rmax = st.number_input("Most expensive reward ($)", 10, 10_000, 1_000)
    month = st.slider("Launch month", 1, 12, 6)
    dow = st.selectbox("Launch weekday", list(range(7)),
                       format_func=lambda d: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][d], index=1)
    go = st.button("Analyse campaign", type="primary")

spec = rc.CampaignSpec(
    category=category, subcategory=subcategory, state=state, goal=float(goal),
    duration_days=float(duration), n_reward_tiers=int(tiers), reward_min=float(rmin),
    reward_max=float(rmax), launch_year=2012, launch_month=int(month), launch_dow=int(dow),
)

if go or True:
    with st.spinner("Scoring campaign and searching for improvements..."):
        rec = rc.recommend(spec, CUTOFF)

    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted success", f"{rec['base_success_prob']:.0%}")
    c2.metric("Risk level", rec["risk_tier"])
    c3.metric("At-risk cutoff", f"{CUTOFF:.0%}")
    if rec["at_risk"]:
        st.error("This campaign is flagged **at risk**.")
    else:
        st.success("This campaign is not flagged as at risk.")

    st.subheader("How you compare with successful peers")
    for s in rec["peer_comparison"]:
        st.write("- " + s)
    peers = rec["peer_stats"]["successful_peers_nearest"]
    st.dataframe(pd.DataFrame({
        "yours": [spec.goal, spec.duration_days, spec.n_reward_tiers, spec.reward_min, spec.reward_max],
        "successful peers (median)": [peers["goal_median"], peers["duration_median"],
                                      peers["n_reward_tiers_median"], peers["reward_min_median"],
                                      peers["reward_max_median"]],
    }, index=["goal ($)", "duration (days)", "reward tiers", "cheapest reward ($)",
              "top reward ($)"]).round(1), width="stretch")

    st.subheader("Top recommendations")
    if rec["recommendations"]:
        st.dataframe(pd.DataFrame(rec["recommendations"])[
            ["rank", "label", "action", "predicted_success_after", "gain_pp"]],
            width="stretch", hide_index=True)
    else:
        st.info("No single realistic change moves the prediction much for this campaign.")

    cf = rec["counterfactual"]
    st.subheader(f"Smallest change set ({cf['n_changes']} change(s)): "
                 f"{cf['base_prob']:.0%} -> {cf['new_prob']:.0%}")
    for c in cf["changes"]:
        st.write("- " + c["description"].capitalize())

    st.subheader("What-if curves")
    knob = st.selectbox("Actionable feature", ["goal", "duration_days", "n_reward_tiers", "reward_min"])
    curve = rc.what_if_curve(spec, knob).set_index(knob)
    st.line_chart(curve["success_prob"])

    with st.expander("Why the model sees risk here (SHAP)"):
        for s in rec["why_risky"]:
            st.write("- " + s)

    st.caption(
        "The model captures correlation, not causation: following a recommendation raises the "
        "predicted probability of success but does not guarantee a funded campaign."
    )
