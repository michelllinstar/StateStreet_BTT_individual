"""Milestone 4 - Tasks #1-#6 end to end. Produces reports/ + figures/milestone4.

Run:  PYTHONPATH=src .venv/bin/python src/milestone4_analysis.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

import data_setup as ds
import recommender as rc

FIG = ds.ROOT / "figures" / "milestone4"
REPORTS = ds.ROOT / "reports"
FIG.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

N_CASES = 40


def main() -> None:
    out: dict = {}
    bundle = rc.load_model()
    feats = bundle["features"]
    train, val, test, _, _ = ds.prepare("stratified")

    # ------------------------------------------------------------- Task #1 ---
    pv = bundle["pipeline"].predict_proba(val[feats])[:, 1]
    yv = val[ds.TARGET].to_numpy()
    thr = rc.choose_risk_threshold(yv, pv, min_precision=0.80)
    cutoff = thr["success_prob_cutoff"]

    sweep = []
    for c in np.arange(0.20, 0.65, 0.05):
        flagged = pv < c
        if flagged.sum() == 0:
            continue
        sweep.append({
            "cutoff": round(float(c), 2),
            "share_flagged": float(flagged.mean()),
            "precision_of_flag": float((yv[flagged] == 0).mean()),
            "recall_of_failures": float(((pv < c) & (yv == 0)).sum() / (yv == 0).sum()),
        })
    tiers = pd.Series([rc.risk_tier(p, cutoff) for p in pv]).value_counts(normalize=True)
    out["task1_at_risk_definition"] = {
        "chosen_threshold": thr,
        "threshold_sweep_validation": sweep,
        "tiers": {"High risk": f"P(success) < {cutoff:.2f}",
                  "Medium risk": f"{cutoff:.2f} <= P(success) < 0.60",
                  "Low risk": "P(success) >= 0.60"},
        "tier_distribution_validation": tiers.round(4).to_dict(),
    }

    prec, rec, t = precision_recall_curve(1 - yv, 1 - pv)
    plt.figure(figsize=(7, 5.5))
    plt.plot(rec, prec, label="flagging failures")
    i = int(np.argmin(np.abs((1 - t) - cutoff)))
    plt.scatter([rec[i]], [prec[i]], color="crimson", zorder=5,
                label=f"chosen cutoff P(success)<{cutoff:.2f}")
    plt.axhline(0.80, ls="--", c="grey", lw=1, label="precision target 0.80")
    plt.xlabel("Recall (share of real failures flagged)")
    plt.ylabel("Precision (share of flags that really failed)")
    plt.title("Choosing the at-risk cutoff from the Precision-Recall curve")
    plt.legend(); plt.tight_layout(); plt.savefig(FIG / "m4_threshold_pr_curve.png", dpi=140); plt.close()

    # ------------------------------------------------------------- Task #2 ---
    out["task2_feature_policy"] = {
        "actionable": {k: {kk: vv for kk, vv in v.items()} for k, v in rc.ACTIONABLE_KNOBS.items()},
        "fixed": rc.FIXED_FIELDS,
        "notes": [
            "Only actionable knobs are ever turned into a recommendation.",
            "Derived features (goal_per_day, backers_needed_at_mean_reward, reward_min_to_goal, "
            "is_default_30d, tiers_per_week, goal_vs_*_median) are recomputed from the knobs, "
            "so a what-if change propagates consistently instead of leaving the row incoherent.",
            "Goals are never recommended below $500 or below 40% of the creator's own goal; "
            "duration stays within 1-60 days.",
        ],
    }

    # ----------------------------------------------- Tasks #3-#5 on test set --
    pt = bundle["pipeline"].predict_proba(test[feats])[:, 1]
    test = test.assign(pred_prob=pt, risk_tier=[rc.risk_tier(p, cutoff) for p in pt])
    at_risk = test[test["pred_prob"] < cutoff].copy()
    out["at_risk_population_test"] = {
        "n_test": int(len(test)),
        "n_flagged": int(len(at_risk)),
        "share_flagged": float(len(at_risk) / len(test)),
        "actual_failure_rate_among_flagged": float(1 - at_risk[ds.TARGET].mean()),
        "actual_failure_rate_overall": float(1 - test[ds.TARGET].mean()),
    }

    cases = at_risk.sample(min(N_CASES, len(at_risk)), random_state=ds.RANDOM_STATE)
    rows, reports, cf_rows = [], [], []
    for i, (_, r) in enumerate(cases.iterrows()):
        spec = rc.row_to_spec(r)
        rec = rc.recommend(spec, cutoff, with_shap=False)
        reports.append(rc.plain_language_report(spec, rec))
        top = rec["recommendations"][0] if rec["recommendations"] else None
        rows.append({
            "case": i,
            "category": spec.category, "subcategory": spec.subcategory,
            "goal": spec.goal, "duration_days": spec.duration_days,
            "n_reward_tiers": spec.n_reward_tiers,
            "base_prob": rec["base_success_prob"],
            "actual_success": int(r[ds.TARGET]),
            "top_feature": top["feature"] if top else None,
            "top_action": top["action"] if top else None,
            "top_gain_pp": top["gain_pp"] if top else 0.0,
            "n_recommendations": len(rec["recommendations"]),
            "cf_n_changes": rec["counterfactual"]["n_changes"],
            "cf_new_prob": rec["counterfactual"]["new_prob"],
            "cf_reached_target": rec["counterfactual"]["reached_target"],
        })
        for c in rec["counterfactual"]["changes"]:
            cf_rows.append({"case": i, **c})

    case_df = pd.DataFrame(rows)
    case_df.to_csv(REPORTS / "m4_at_risk_cases.csv", index=False)
    pd.DataFrame(cf_rows).to_csv(REPORTS / "m4_counterfactual_changes.csv", index=False)
    (REPORTS / "m4_example_recommendations.txt").write_text(
        ("\n\n" + "=" * 78 + "\n\n").join(reports[:8]))

    # Task #3 detail for one worked example
    example = rc.row_to_spec(cases.iloc[0])
    bench = rc.peer_benchmark(example)
    out["task3_peer_benchmarking_example"] = {
        "campaign": example.__dict__ | {"reward_prices": None},
        "sentences": rc.peer_sentences(example, bench),
        "stats": {k: v for k, v in bench.items() if k != "neighbor_rows"},
    }
    comp = pd.DataFrame({
        "yours": [bench["yours"]["goal"], bench["yours"]["duration_days"],
                  bench["yours"]["n_reward_tiers"]],
        "successful peers (median)": [bench["successful_peers_nearest"]["goal_median"],
                                      bench["successful_peers_nearest"]["duration_median"],
                                      bench["successful_peers_nearest"]["n_reward_tiers_median"]],
    }, index=["goal ($)", "duration (days)", "reward tiers"])
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, idx in zip(axes, comp.index):
        comp.loc[idx].plot.bar(ax=ax, color=["#C44E52", "#55A868"], rot=0)
        ax.set_title(idx)
    plt.suptitle(f"Peer benchmark - {example.subcategory} at-risk campaign")
    plt.tight_layout(); plt.savefig(FIG / "m4_peer_benchmark_example.png", dpi=140); plt.close()

    # Task #4 what-if curves for the same campaign
    knobs = ["goal", "duration_days", "n_reward_tiers", "reward_min"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    whatif = {}
    for ax, knob in zip(axes.ravel(), knobs):
        c = rc.what_if_curve(example, knob)
        whatif[knob] = c.to_dict(orient="list")
        ax.plot(c[knob], c["success_prob"], marker="o", ms=3)
        ax.axhline(cutoff, ls="--", c="crimson", lw=1)
        ax.set_xlabel(rc.ACTIONABLE_KNOBS[knob]["label"]); ax.set_ylabel("P(success)")
        if knob == "goal":
            ax.set_xscale("log")
    plt.suptitle("What-if: one actionable feature at a time (red line = at-risk cutoff)")
    plt.tight_layout(); plt.savefig(FIG / "m4_what_if_curves.png", dpi=140); plt.close()

    cf_example = rc.counterfactual_search(example, min(0.75, cutoff + 0.15), bench)
    out["task4_what_if"] = {
        "example_curves": whatif,
        "example_counterfactual": cf_example,
        "single_change_top10": rc.single_change_effects(example, bench).head(10).to_dict(orient="records"),
    }

    # Task #5 summary
    out["task5_recommendations"] = {
        "cases_analysed": int(len(case_df)),
        "mean_top_gain_pp": float(case_df["top_gain_pp"].mean()),
        "median_top_gain_pp": float(case_df["top_gain_pp"].median()),
        "share_with_any_recommendation": float((case_df["n_recommendations"] > 0).mean()),
        "most_common_top_lever": case_df["top_feature"].value_counts().to_dict(),
        "example_report": reports[0],
        "prototype": "app/streamlit_app.py (run: .venv/bin/streamlit run app/streamlit_app.py)",
    }
    case_df["top_feature"].value_counts().plot.barh(figsize=(7, 4), color="#4C72B0")
    plt.title("Most effective lever across at-risk test campaigns")
    plt.xlabel("number of campaigns"); plt.tight_layout()
    plt.savefig(FIG / "m4_top_levers.png", dpi=140); plt.close()

    plt.figure(figsize=(7, 5))
    plt.scatter(case_df["base_prob"], case_df["cf_new_prob"], c="#4C72B0")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.axhline(cutoff, ls="--", c="crimson", lw=1)
    plt.xlabel("predicted success before"); plt.ylabel("predicted success after recommended changes")
    plt.title("Effect of the smallest recommended change set")
    plt.tight_layout(); plt.savefig(FIG / "m4_before_after.png", dpi=140); plt.close()

    # ------------------------------------------------------------- Task #6 ---
    cf_all = pd.DataFrame(cf_rows)
    realism = {"bound_violations": [], "contradictions": []}
    for case, grp in cf_all.groupby("case") if len(cf_all) else []:
        feats_used = grp["feature"].tolist()
        if len(feats_used) != len(set(feats_used)):
            realism["contradictions"].append(int(case))
        spec = rc.row_to_spec(cases.iloc[int(case)])
        for _, c in grp.iterrows():
            cfg = rc.ACTIONABLE_KNOBS[c["feature"]]
            v = float(c["new_value"])
            if not (cfg["min"] <= v <= cfg["max"]):
                realism["bound_violations"].append({"case": int(case), **c.to_dict()})
            if c["feature"] == "goal" and v < spec.goal * (1 - cfg["max_relative_drop"]) - 1e-6:
                realism["bound_violations"].append({"case": int(case), "reason": "goal cut too deep", **c.to_dict()})

    entry = cf_all[cf_all["feature"] == "reward_min"] if len(cf_all) else pd.DataFrame()
    raised_entry = []
    if len(entry):
        for _, c in entry.iterrows():
            spec = rc.row_to_spec(cases.iloc[int(c["case"])])
            if float(c["new_value"]) > spec.reward_min:
                raised_entry.append({"case": int(c["case"]), "from": spec.reward_min,
                                     "to": float(c["new_value"])})

    # EDA consistency: direction of recommended goal / duration changes
    goal_recs = cf_all[cf_all["feature"] == "goal"] if len(cf_all) else pd.DataFrame()
    dur_recs = cf_all[cf_all["feature"] == "duration_days"] if len(cf_all) else pd.DataFrame()
    direction = {}
    if len(goal_recs):
        base_goals = [rc.row_to_spec(cases.iloc[int(c)]).goal for c in goal_recs["case"]]
        direction["share_goal_recs_that_lower_the_goal"] = float(
            np.mean(np.asarray(goal_recs["new_value"], dtype=float) < np.asarray(base_goals)))
    if len(dur_recs):
        base_dur = [rc.row_to_spec(cases.iloc[int(c)]).duration_days for c in dur_recs["case"]]
        direction["share_duration_recs_that_shorten"] = float(
            np.mean(np.asarray(dur_recs["new_value"], dtype=float) < np.asarray(base_dur)))

    # sanity: averaged what-if slope over many at-risk campaigns
    slopes = []
    for _, r in cases.head(15).iterrows():
        s = rc.row_to_spec(r)
        c = rc.what_if_curve(s, "goal")
        slopes.append(np.polyfit(np.log(c["goal"]), c["success_prob"], 1)[0])
    out["task6_evaluation"] = {
        "realism_checks": {
            "n_change_sets": int(cf_all["case"].nunique()) if len(cf_all) else 0,
            "bound_violations": realism["bound_violations"],
            "contradictory_sets": realism["contradictions"],
            "max_changes_per_campaign": int(cf_all.groupby("case").size().max()) if len(cf_all) else 0,
            "entry_price_raised_against_eda": raised_entry,
            "n_entry_price_changes": int(len(entry)),
        },
        "eda_consistency": direction | {
            "mean_slope_of_success_vs_log_goal": float(np.mean(slopes)),
            "interpretation": "negative slope matches the Milestone 2 finding that higher goals lower success",
        },
        "effectiveness_on_sample_at_risk_campaigns": {
            "share_lifted_above_cutoff": float((case_df["cf_new_prob"] >= cutoff).mean()),
            "share_reaching_stretch_target": float(case_df["cf_reached_target"].mean()),
            "mean_probability_gain_pp": float((case_df["cf_new_prob"] - case_df["base_prob"]).mean() * 100),
            "median_changes_needed": float(case_df["cf_n_changes"].median()),
        },
        "limitations": [
            "The model learns correlation from 2009-2012 US Kickstarter data; a recommendation "
            "raises the predicted probability but cannot guarantee real-world funding.",
            "Unobserved drivers (video quality, creator audience, press, product appeal) are not in "
            "the data, so part of success is simply unexplainable here.",
            "Lowering a goal raises predicted success partly because small goals historically "
            "succeeded more often - it also lowers the money raised if funded, a trade-off the "
            "model does not see.",
            "Peer benchmarks are descriptive: successful peers chose those settings, which does not "
            "prove the settings caused success (survivorship).",
            "Platform behaviour has changed since 2012, so absolute probabilities should be read as "
            "relative risk scores, not calibrated forecasts.",
        ],
    }

    (REPORTS / "m4_results.json").write_text(json.dumps(out, indent=2, default=str))
    print("cutoff", cutoff)
    print(json.dumps(out["task6_evaluation"]["effectiveness_on_sample_at_risk_campaigns"], indent=2))


if __name__ == "__main__":
    main()
