"""Builds and executes the Milestone 3 and Milestone 4 notebooks from the saved
artifacts in reports/ and figures/, so the committed notebooks carry outputs.

Run:  PYTHONPATH=src .venv/bin/python src/build_notebooks.py
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"

SETUP = """\
import json, sys
from pathlib import Path
import pandas as pd, numpy as np
from IPython.display import Image, Markdown, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
pd.set_option("display.width", 160, "display.max_columns", 60, "display.float_format", "{:.4f}".format)

M3 = json.loads((ROOT / "reports" / "m3_results.json").read_text())
FIG3 = ROOT / "figures" / "milestone3"
print("loaded Milestone 3 artifacts:", sorted(p.name for p in FIG3.glob("*.png")))
"""

M3_CELLS = [
    ("md", """# Milestone 3 - Predictive Modeling

Predicting whether a US Kickstarter campaign reaches its funding goal, using the cleaned
dataset and the engineered features from Milestones 1-2.

This notebook reports the six Milestone 3 tasks. All training, tuning and SHAP computation
lives in `src/milestone3_modeling.py`; this notebook loads the saved artifacts so the results
are reproducible and the notebook stays fast to re-run.

| Task | Where |
|---|---|
| #1 Train/test split & validation setup | `src/data_setup.py` |
| #2 Baseline models | `src/milestone3_modeling.py` |
| #3 Feature selection & refinement | same |
| #4 Advanced models & tuning | same |
| #5 Model comparison & evaluation | same |
| #6 Interpretability | same |
"""),
    ("code", SETUP),
    ("md", """## Task #1 - Train/test split & validation setup

* **Stratified split** 70/15/15 keeps the success rate identical in train, validation and test.
* **Time-based split** by `launch_date` gives a second, harder test: the model is trained on
  earlier campaigns and scored on later ones.
* **5-fold StratifiedKFold** cross-validation on the training split drives all model selection.
* **Leakage control:** scaling and one-hot encoding sit inside a `Pipeline`, so they are fitted
  on training folds only; the rare-subcategory grouping map is counted on train and replayed on
  validation/test; post-launch columns (`updates`, `update_frequency`) are dropped outright.
"""),
    ("code", """s = M3["task1_splits"]
display(pd.DataFrame(s["stratified"]).T.rename_axis("stratified split"))
display(pd.DataFrame(s["time_based"]).T.rename_axis("time-based split"))
print(s["cv"]); print(s["class_balance_note"])
display(Markdown("**Leakage controls**\\n\\n" + "\\n".join(f"- `{k}`: {v}" for k, v in s["leakage_controls"].items())))"""),
    ("md", """## Task #2 - Baseline models

A majority-class classifier and a plain logistic regression set the bar every later model has
to clear. Accuracy, precision, recall, F1 and ROC-AUC are recorded for both.
"""),
    ("code", """base = pd.DataFrame(M3["task2_baselines"])
cols = ["model", "accuracy", "precision", "recall", "f1", "roc_auc", "avg_precision", "fit_seconds"]
display(base[cols])
display(base[[c for c in base.columns if c.startswith("cv_") and not c.endswith("_std")] + ["model"]].set_index("model"))"""),
    ("md", """## Task #3 - Feature selection & refinement

Three selection views plus an ablation of the engineered extras:

1. **Mutual information** between each numeric feature and `success`.
2. **L1 logistic regression** - which encoded columns get zeroed out.
3. **RFECV** with a random forest and ROC-AUC scoring.
4. **Ablation** - does adding Goal x Category interactions and grouping rare subcategories
   actually improve validation scores?
"""),
    ("code", """t3 = M3["task3_feature_selection"]
display(pd.Series(t3["mutual_information"], name="mutual information").head(15).to_frame())
display(Image(filename=str(FIG3 / "m3_mutual_information.png")))
print("features L1 zeroed out:", len(t3["l1_zeroed_features"]))
print(t3["l1_zeroed_features"][:20])
print("\\nRFECV kept", t3["rfecv_n_selected"], "numeric features:")
print(t3["rfecv_selected_numeric"])
print("\\ndropped as leaking:", t3["removed_as_leaking"])
display(pd.DataFrame(t3["ablations_logreg_validation"]).T)"""),
    ("md", """## Task #4 - Advanced models & hyperparameter tuning

Random Forest, XGBoost and LightGBM, each tuned with `RandomizedSearchCV` over the
5-fold stratified CV and scored on ROC-AUC. `class_weight` is in the Random Forest grid; the
target is close to balanced (≈55% success), so SMOTE is not needed.
"""),
    ("code", """for name, info in M3["task4_tuning"].items():
    print(f"{name}: best CV ROC-AUC = {info['best_cv_roc_auc']:.4f}")
    for k, v in info["best_params"].items():
        print("   ", k, "=", v)
    print()"""),
    ("md", """## Task #5 - Model comparison & evaluation

All models side by side on cross-validated metrics and on the held-out validation split, with
ROC and Precision-Recall curves and the confusion matrix of the winner. The selected model is
then refit on train+validation and scored **once** on the untouched test set.
"""),
    ("code", """t5 = M3["task5_comparison"]
tab = pd.DataFrame(t5["validation_table"])
show = ["model", "cv_roc_auc", "cv_f1", "accuracy", "precision", "recall", "f1", "roc_auc", "fit_seconds"]
display(tab[show].sort_values("cv_roc_auc", ascending=False))
print("selected:", t5["selected_model"], "-", t5["selection_rationale"])
display(pd.DataFrame({"held-out test": t5["held_out_test"], "time-split test": t5["time_split_test"]}))"""),
    ("code", """display(Image(filename=str(FIG3 / "m3_roc_curves.png")))
display(Image(filename=str(FIG3 / "m3_pr_curves.png")))
display(Image(filename=str(FIG3 / "m3_confusion_matrix_test.png")))"""),
    ("md", """## Task #6 - Model interpretability

Built-in feature importance, SHAP (global summary, global bar, and a single-campaign
waterfall), and partial dependence for the main actionable features. The final block checks the
SHAP directions against the Milestone 2 EDA.
"""),
    ("code", """t6 = M3["task6_interpretability"]
display(pd.Series(t6["top_importances"], name="gain importance").to_frame())
display(pd.Series(t6["top_shap_mean_abs"], name="mean |SHAP|").to_frame())
display(Image(filename=str(FIG3 / "m3_feature_importance.png")))"""),
    ("code", """display(Image(filename=str(FIG3 / "m3_shap_summary.png")))
display(Image(filename=str(FIG3 / "m3_shap_bar.png")))
display(Image(filename=str(FIG3 / "m3_shap_waterfall_example.png")))
display(Image(filename=str(FIG3 / "m3_partial_dependence.png")))"""),
    ("code", """checks = pd.DataFrame(t6["eda_direction_checks"]).T
display(checks)
print("all directions agree with the Milestone 2 EDA:", bool(checks["matches_eda"].all()))"""),
    ("md", """## Insights and limitations

**Scores.** The tuned **XGBoost** model wins on cross-validated ROC-AUC (0.777) ahead of LightGBM
(0.775), Random Forest (0.767) and logistic regression (0.762); the majority-class baseline sits at
0.500. On the untouched test set it reaches **ROC-AUC 0.768, F1 0.745, accuracy 0.702**. Retrained
on the chronological split it scores ROC-AUC 0.789 on later campaigns, so the model is not relying
on anything specific to the random split - the gradient-boosting gain over plain logistic
regression is real but modest (about +1.5 AUC points), which says most of the signal in this
dataset is close to linear.

**What drives the prediction**

* **Goal size dominates.** `goal_log` is the second-largest mean |SHAP| contributor, and SHAP falls
  as the goal rises (correlation -0.92) - exactly the Milestone 2 pattern that bigger asks fail
  more often. `backers_needed_at_mean_reward` and `reward_min_to_goal`, both goal-relative, follow
  close behind.
* **Reward design is the other big lever.** `tiers_per_week` is the single largest SHAP
  contributor and `n_reward_tiers` is third, both positive (correlation +0.90): campaigns offering
  more ways to pledge, especially relative to how long they run, score higher.
* **Longer is not better.** Duration contributes much less than goal or rewards, and its effect is
  mildly negative (correlation -0.15) once the goal is accounted for.
* **Niche and location matter but are fixed.** Encoded category and state columns (Music, NY)
  appear in the top importances; Milestone 4 therefore treats them as context rather than advice.
* **The engineered extras barely moved the linear model.** Goal x Category interactions and
  grouping rare subcategories changed validation ROC-AUC by under 0.002 either way
  (0.7598 plain vs 0.7591 with both). They are kept because the tree models do use them -
  `tiers_per_week` ends up the top SHAP feature - but they are not what makes the model work.

**Limitations**

* Data covers US campaigns from 2009-2012 only; platform norms have shifted since, so the
  probabilities are best read as relative risk scores rather than calibrated forecasts.
* The strongest real-world drivers - video quality, creator audience, press coverage, product
  appeal - are not in the dataset, which caps achievable accuracy around the high-0.7s AUC seen
  here.
* Importances and SHAP values describe **association**, not causation. A campaign with a smaller
  goal scores higher partly because small-goal campaigns historically succeeded more often.
* Accuracy of 0.70 against a 55% base rate means roughly one prediction in three is wrong; the
  model is a triage tool, not a verdict.
"""),
]

SETUP4 = """\
import json, sys
from pathlib import Path
import pandas as pd, numpy as np
from IPython.display import Image, Markdown, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
pd.set_option("display.width", 170, "display.max_columns", 60, "display.float_format", "{:.4f}".format)

import data_setup as ds
import recommender as rc

M4 = json.loads((ROOT / "reports" / "m4_results.json").read_text())
FIG4 = ROOT / "figures" / "milestone4"
CUTOFF = M4["task1_at_risk_definition"]["chosen_threshold"]["success_prob_cutoff"]
print("final model:", rc.load_model()["model_name"], "| at-risk cutoff:", CUTOFF)
"""

M4_CELLS = [
    ("md", """# Milestone 4 - Risk Flags, Peer Benchmarks and Recommendations

Turning the Milestone 3 classifier into advice: flag at-risk campaigns, compare them with
successful peers in the same niche, search for the smallest realistic changes that move them out
of the risk zone, and surface the result as ranked plain-language recommendations plus an
interactive prototype.

Engine: `src/recommender.py`. Analysis run: `src/milestone4_analysis.py`.
Prototype: `app/streamlit_app.py`.
"""),
    ("code", SETUP4),
    ("md", """## Task #1 - Defining "at-risk"

A campaign is at risk when its predicted probability of success is low. Choosing the cutoff is a
precision/recall trade-off, so it is read off the Precision-Recall curve of the *failure*
problem: take the most generous cutoff whose flags are still at least **80%** real failures, which
keeps false alarms (healthy campaigns told they are doomed) in check. That lands at
**P(success) < 0.43**, flagging 30% of the test set, of which 75% really did fail against a 45%
failure rate overall.

Tiers: **High risk** below the cutoff, **Medium risk** up to 0.60, **Low risk** above.
"""),
    ("code", """t1 = M4["task1_at_risk_definition"]
display(pd.Series(t1["chosen_threshold"]).to_frame("chosen threshold"))
display(pd.DataFrame(t1["threshold_sweep_validation"]).set_index("cutoff"))
display(pd.Series(t1["tiers"]).to_frame("definition"))
display(pd.Series(t1["tier_distribution_validation"]).to_frame("share of validation campaigns"))
display(Image(filename=str(FIG4 / "m4_threshold_pr_curve.png")))
display(pd.Series(M4["at_risk_population_test"]).to_frame("held-out test set"))"""),
    ("md", """## Task #2 - Actionable vs fixed features

Only features a creator can actually set before launch become recommendations, each with a
realistic range. Category, subcategory, US state and launch year are context: the model uses
them, but the advisor never tells someone to change their category.

Derived columns are recomputed from the knobs, so a what-if change propagates the way it would
have at data-prep time instead of leaving an incoherent row (e.g. changing the goal updates
`goal_per_day`, `backers_needed_at_mean_reward`, `reward_min_to_goal` and
`goal_vs_category_median` together).
"""),
    ("code", """t2 = M4["task2_feature_policy"]
display(pd.DataFrame(t2["actionable"]).T)
print("fixed / context features:", t2["fixed"])
display(Markdown("\\n".join("- " + n for n in t2["notes"])))"""),
    ("md", """## Task #3 - Peer benchmarking from successful campaigns

For an at-risk campaign we take successful campaigns in the same subcategory (falling back to
category when the niche is thin), standardise the five comparable settings, and pull the 50
nearest neighbours. The campaign is then described against those peers' medians.
"""),
    ("code", """t3 = M4["task3_peer_benchmarking_example"]
display(pd.Series(t3["campaign"]).to_frame("example at-risk campaign"))
display(Markdown("\\n".join("- " + s for s in t3["sentences"])))
display(pd.DataFrame({
    "all successful peers": t3["stats"]["successful_peers_all"],
    "nearest successful peers": t3["stats"]["successful_peers_nearest"],
    "yours": t3["stats"]["yours"],
}))
display(Image(filename=str(FIG4 / "m4_peer_benchmark_example.png")))"""),
    ("md", """## Task #4 - What-if and counterfactual analysis

**What-if:** move one actionable feature across its realistic range and re-score. The red line is
the at-risk cutoff, so the crossing point is the setting at which the campaign stops being
flagged.

**Counterfactual:** a beam search over a discrete grid of realistic single changes finds the
*smallest* combination that lifts the campaign past the target probability - the same job DiCE
does, implemented directly so the Task #2 bounds are enforced inside the search rather than
filtered afterwards.
"""),
    ("code", """display(Image(filename=str(FIG4 / "m4_what_if_curves.png")))
t4 = M4["task4_what_if"]
display(pd.DataFrame(t4["single_change_top10"])[["feature", "change", "success_prob", "gain"]])
cf = t4["example_counterfactual"]
print(f"smallest change set: {cf['n_changes']} change(s), "
      f"{cf['base_prob']:.1%} -> {cf['new_prob']:.1%}, target reached: {cf['reached_target']}")
for c in cf["changes"]:
    print("  -", c["description"])"""),
    ("md", """### Live demo on a hand-built campaign

A deliberately over-ambitious board-game campaign, scored and advised end to end.
"""),
    ("code", """spec = rc.CampaignSpec(
    category="Games", subcategory="Board & Card Games", state="CA",
    goal=25_000, duration_days=60, n_reward_tiers=4, reward_min=35, reward_max=500,
    launch_year=2012, launch_month=11, launch_dow=4,
)
rec = rc.recommend(spec, CUTOFF)
print(rc.plain_language_report(spec, rec))"""),
    ("md", """## Task #5 - Ranked recommendations and the prototype

Recommendations are one per lever, keeping the best realistic value for that lever, ranked by the
gain in predicted success probability and phrased in plain language. The same engine backs a
Streamlit prototype where a creator types in their campaign and sees the prediction, the risk
tier, the peer comparison, the ranked advice and the what-if curves:

```bash
PYTHONPATH=src .venv/bin/streamlit run app/streamlit_app.py
```
"""),
    ("code", """display(pd.DataFrame(rec["recommendations"])[["rank", "label", "action", "predicted_success_after", "gain_pp"]])
t5 = M4["task5_recommendations"]
display(pd.Series({k: v for k, v in t5.items() if k not in ("example_report", "most_common_top_lever")}).to_frame("across sampled at-risk test campaigns"))
display(pd.Series(t5["most_common_top_lever"]).to_frame("times this lever ranked first"))
display(Image(filename=str(FIG4 / "m4_top_levers.png")))"""),
    ("md", """## Task #6 - Evaluating the recommendations, and limitations

Three checks: are the suggestions **realistic** (inside bounds, never contradictory, few changes
per campaign), are they **consistent with the Milestone 2 EDA** (goal reductions and shorter
campaigns should dominate, success should fall with log-goal), and do they **work on sample
at-risk campaigns** from the held-out test set?

One result deserves a flag rather than a quiet pass: in 8 of the 40 change sets the engine raises
the *cheapest* reward price, always from \$1 up to \$10-\$50. Read naively that contradicts
"a low entry price helps", but it is moving the campaign toward the successful-peer median
(\$5-\$10) and away from the \$1 token tier, which historically correlates with failure. It is a
correlation the model picked up, not advice to make backing expensive, and a creator should treat
it as "replace the \$1 novelty tier with a real cheapest reward".
"""),
    ("code", """t6 = M4["task6_evaluation"]
display(pd.Series(t6["realism_checks"]).to_frame("realism"))
display(pd.Series(t6["eda_consistency"]).to_frame("EDA consistency"))
display(pd.Series(t6["effectiveness_on_sample_at_risk_campaigns"]).to_frame("effect on sampled at-risk campaigns"))
display(Image(filename=str(FIG4 / "m4_before_after.png")))
cases = pd.read_csv(ROOT / "reports" / "m4_at_risk_cases.csv")
display(cases.head(12))"""),
    ("code", """display(Markdown("### Documented limitations\\n\\n" + "\\n".join("- " + l for l in t6["limitations"])))"""),
    ("md", """## Final summary and next steps

**What was built.** A tuned gradient-boosted classifier (Milestone 3) scores a campaign from only
pre-launch information; campaigns below the PR-curve cutoff are flagged at risk and sorted into
risk tiers. For each flagged campaign the system pulls its nearest *successful* peers, runs
what-if curves over the features a creator controls, beam-searches the smallest realistic change
set that clears the risk zone, and prints ranked plain-language advice. A Streamlit prototype
exposes the whole flow interactively.

**What the recommendations say in aggregate.** Goal size is the dominant lever, followed by reward
design (more tiers, a low entry price) and then duration; launch timing moves the needle least.
That ordering matches the Milestone 2 EDA, which is the main reason to trust it.

**Correlation, not causation.** Every number here is a *predicted* probability learned from how
2009-2012 campaigns were configured and how they turned out. Lowering a goal raises the predicted
probability because small-goal campaigns historically succeeded more often - it does not create
backers, and it also lowers the money raised if the campaign funds. Peer benchmarks are
descriptive and survivorship-prone. The advice should be read as "configure your campaign the way
comparable successful campaigns were configured", not as a guarantee.

**Next steps.**

1. Refresh with recent Kickstarter data and re-check whether the drivers still hold.
2. Add pre-launch signals the current data lacks: video present, description length and
   readability, creator history, social reach.
3. Calibrate probabilities (Platt / isotonic) so the risk tiers carry an honest absolute meaning.
4. Validate causally - an A/B or quasi-experimental study on goal and reward-tier choices - before
   presenting any of this as guidance rather than benchmarking.
5. Add a money-raised objective so goal-reduction advice is traded off against the funds a
   creator actually needs.
"""),
]


def build(cells, path: Path) -> None:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src)
        for kind, src in cells
    ]
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(NB)}}).execute()
    nbf.write(nb, str(path))
    print("wrote", path)


if __name__ == "__main__":
    build(M3_CELLS, NB / "kickstarter_modeling.ipynb")
    build(M4_CELLS, NB / "kickstarter_recommendations.ipynb")
