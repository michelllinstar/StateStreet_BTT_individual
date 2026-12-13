# Predicting and De-Risking Kickstarter Campaigns — Final Report

**Author:** Michelle Lin · Break Through Tech AI Studio × State Street
**Scope:** Milestones 1–4 · US Kickstarter campaigns, 2009 – mid-2012 (38,492 campaigns after cleaning)

---

## 1. Problem

A creator sets a funding goal, a duration, and a ladder of reward tiers, and then finds out weeks
later whether the campaign funded. The question this project answers is twofold:

1. **Can success be predicted from pre-launch information alone?**
2. **If a campaign looks likely to fail, what should the creator change?**

The second half is the point. A classifier that only scores campaigns tells a creator they are
doomed; the system here flags the campaign, compares it with successful campaigns in the same
niche, and searches for the smallest realistic set of changes that moves it out of the risk zone.

---

## 2. Data and preparation (Milestones 1–2)

- **Source:** Kaggle Kickstarter scrape; filtered to US campaigns with a resolved outcome.
- **Cleaning:** parsed the reward-level strings into numeric ladders, derived `launch_date` from
  deadline and duration, repaired durations, dropped unusable rows.
- **Engineered features:** `goal_log`, `goal_per_day`, `backers_needed_at_mean_reward`,
  `reward_min/max/mean/median/spread`, `reward_min_to_goal`, `n_reward_tiers`, `is_default_30d`,
  launch year/month/weekday/quarter, and later `tiers_per_week`, `goal_x_duration`, and goal
  relative to the category and subcategory median.
- **Base rate:** 54.7% of campaigns succeeded — close enough to balanced that no resampling was
  needed.
- **Key EDA findings:** success falls sharply as the goal rises; shorter campaigns do better;
  reward-tier count correlates positively with success; category and subcategory matter a great
  deal (Design/Games/Comics high, Fashion/Food low).

**The leakage that had to go.** The original ~80% accuracy benchmark leaned on `updates` and
`update_frequency` — how often the creator posted during the campaign. That information does not
exist before launch and partly reflects the outcome itself. Both columns are dropped, which is why
the honest numbers below sit near 0.70 accuracy rather than 0.80.

---

## 3. Modeling (Milestone 3)

**Validation design.** Stratified 70/15/15 train/validation/test (success rate 0.547 in each) for
model selection, plus a chronological split by launch date as a forward-looking test. All selection
uses 5-fold `StratifiedKFold` on the training split. Scaling and one-hot encoding live inside a
`Pipeline`, so they fit on training folds only; the rare-subcategory grouping map is counted on
train and replayed elsewhere.

**Results on the validation split** (selection by cross-validated ROC-AUC):

| Model | CV ROC-AUC | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|-----------|----------|-----------|--------|----|---------|
| Majority class | — | 0.547 | 0.547 | 1.000 | 0.707 | 0.500 |
| Logistic Regression | 0.762 | 0.705 | 0.710 | 0.779 | 0.743 | 0.759 |
| Random Forest (tuned) | 0.767 | 0.705 | 0.716 | 0.764 | 0.739 | 0.757 |
| **XGBoost (tuned)** | **0.777** | 0.712 | 0.711 | 0.796 | 0.751 | 0.772 |
| LightGBM (tuned) | 0.775 | 0.708 | 0.708 | 0.793 | 0.748 | 0.768 |

**Final model: tuned XGBoost**, refit on train+validation and scored once on the untouched test
set: **accuracy 0.702 · precision 0.699 · recall 0.799 · F1 0.745 · ROC-AUC 0.768 · AP 0.781**.
Retrained on the chronological split it reaches **ROC-AUC 0.789** on later campaigns, so the result
is not an artefact of the random partition.

**Feature selection.** Mutual information, L1 logistic regression and RFECV all converge on the
goal- and reward-related features. The engineered interactions and rare-subcategory grouping shifted
the linear model's validation ROC-AUC by under 0.002 either way; they are kept because the tree
models do exploit them (`tiers_per_week` ends up the top SHAP feature), not because they rescue the
model.

**Interpretability.** SHAP, gain importance and partial dependence agree on the ordering:

1. **Goal size dominates** — `goal_log` is a top-two contributor with a strongly negative effect
   (SHAP ↔ value correlation −0.92), alongside the goal-relative `backers_needed_at_mean_reward`
   and `reward_min_to_goal`.
2. **Reward design is the second lever** — `tiers_per_week` is the largest single contributor and
   `n_reward_tiers` third, both positive (+0.90).
3. **Duration matters least of the three** and is mildly negative (−0.15) once the goal is known.
4. **Niche and location** (category, state) carry real weight but are fixed context.

All four automated direction checks against the Milestone 2 EDA pass.

---

## 4. From predictions to advice (Milestone 4)

**Defining "at-risk."** The cutoff is chosen from the Precision–Recall curve of the *failure*
problem: the most generous cutoff whose flags are still ≥80% real failures. That is
**P(success) < 0.43**. On the test set it flags 30% of campaigns, **74.6% of which really failed**,
against a 45.3% overall failure rate. Tiers: High risk < 0.43, Medium risk < 0.60, Low risk above.

**Actionable vs fixed.** Only what a creator sets before launch becomes advice — goal, duration,
reward-tier count, cheapest/most expensive reward, launch month and weekday — each inside a
realistic range (duration 1–60 days; goal never below \$500 nor below 60% of the creator's own
goal). Category, subcategory, state and launch year are context the model uses but never
recommends changing. Derived columns are recomputed from the knobs, so changing the goal updates
`goal_per_day`, `backers_needed_at_mean_reward`, `reward_min_to_goal` and the goal-vs-median
features together rather than leaving an incoherent row.

**Peer benchmarking.** For a flagged campaign the system takes successful campaigns in the same
subcategory (falling back to category when the niche is thin), standardises the five comparable
settings, and pulls the 50 nearest neighbours — producing lines like *"Successful Board & Card Games
campaigns similar to yours average a \$8,486 goal over 47 days with 9 reward tiers; yours is
\$25,000 over 60 days with 4 tiers."*

**What-if and counterfactuals.** One-feature sensitivity curves show where a campaign crosses the
risk cutoff. A beam search over the bounded discrete grid then finds the smallest combination that
clears a stretch target — the job DiCE does, implemented directly so the Task-2 bounds are enforced
inside the search rather than filtered afterwards.

**Prototype.** `app/streamlit_app.py` exposes the whole flow: enter a campaign, see the predicted
success probability, the risk tier, the peer comparison table, the ranked recommendations, the
smallest change set, what-if curves, and the SHAP reasons behind the score.

---

## 5. Do the recommendations hold up?

Tested on 40 at-risk campaigns sampled from the held-out test set:

| Check | Result |
|---|---|
| Bound violations | 0 |
| Contradictory change sets | 0 |
| Changes needed (median) | 2 (max 3) |
| Lifted above the risk cutoff | 40 / 40 |
| Reached the stretch target | 97.5% |
| Mean predicted gain | +46 percentage points |
| Most common top lever | reward-tier count (31 / 40) |

**Consistency with the EDA.** Every recommended goal change lowers the goal; every duration change
shortens the campaign; the averaged what-if slope of success against log-goal is −0.16. All three
match Milestone 2.

**One result worth flagging rather than hiding.** In 8 of the 40 change sets the engine raises the
*cheapest* reward price — always from \$1 up to \$10–\$50. Read naively that contradicts "a low
entry price helps." In context it is moving the campaign toward the successful-peer median of
\$5–\$10 and away from the \$1 token tier, which historically correlates with failure. It should be
read as "replace the \$1 novelty tier with a real cheapest reward," not as advice to make backing
expensive.

**Why the +46pp average is not as impressive as it looks.** The search picks the best combination
the *model* believes in, for campaigns that start out with very low predicted probabilities. It
measures how much the model's score can be moved, not how much real-world funding would change.

---

## 6. Limitations

- **Correlation, not causation.** Every figure is a predicted probability learned from how
  2009–2012 campaigns were configured and how they turned out. Following a recommendation raises
  the prediction; it does not create backers.
- **The goal trade-off is invisible to the model.** Halving a goal raises predicted success and
  halves the money raised if funded. The model only optimises the first.
- **Survivorship in the benchmarks.** Successful peers chose those settings *and* succeeded; that
  does not prove the settings caused the success.
- **Unobserved drivers.** Video quality, creator audience, press coverage and product appeal are
  absent from the data and plausibly dominate real outcomes — which is why accuracy plateaus near
  0.70 against a 0.55 base rate.
- **Era.** The data ends in mid-2012. Platform norms have shifted, so probabilities are best read
  as relative risk scores, not calibrated forecasts.
- **Uncalibrated.** No Platt or isotonic calibration was applied, so "43%" is a ranking position
  rather than a literal frequency.

---

## 7. Next steps

1. Refresh with post-2012 data and re-check whether the drivers still hold.
2. Add the missing pre-launch signals: video present, description length and readability, creator
   history, social reach.
3. Calibrate the probabilities so the risk tiers carry an honest absolute meaning.
4. Validate causally — an A/B or quasi-experimental study on goal and reward-tier choices — before
   presenting any of this as guidance rather than benchmarking.
5. Add a money-raised objective so goal-reduction advice is traded off against the funds a creator
   actually needs.
6. Harden the prototype: input validation, caching, and a persisted threshold config.

---

## Artefacts

| What | Where |
|---|---|
| Milestones 1–2 notebook | `notebooks/kickstarter_data_prep_and_eda.ipynb` |
| Milestone 3 notebook | `notebooks/kickstarter_modeling.ipynb` |
| Milestone 4 notebook | `notebooks/kickstarter_recommendations.ipynb` |
| Modeling code | `src/data_setup.py`, `src/milestone3_modeling.py` |
| Recommendation engine | `src/recommender.py`, `src/milestone4_analysis.py` |
| Prototype | `app/streamlit_app.py` |
| Metrics | `reports/m3_results.json`, `reports/m3_model_comparison.csv`, `reports/m4_results.json` |
| Worked examples | `reports/m4_example_recommendations.txt`, `reports/m4_at_risk_cases.csv` |
| Figures | `figures/milestone3/`, `figures/milestone4/` |
