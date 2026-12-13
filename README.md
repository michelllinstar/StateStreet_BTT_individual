# Kickstarter Crowdfunding Recommendation Engine

Built for a **State Street** challenge in the **Break Through Tech AI Studio (Fall 2026)** program. The project predicts whether a Kickstarter campaign will succeed or fail using information available at launch, explains which factors drive those predictions, and prototypes recommendations for campaigns at risk of failing.

**Project board:** [GitHub Projects board](https://github.com/users/michelllinstar/projects/2)

---

## Team Members

| Name | GitHub Handle | Contributions |
|------|---------------|---------------|
| Michelle Lin | [@michelllinstar](https://github.com/michelllinstar) | **All milestones.** Data ingestion and U.S. filtering; cleaning, missing-value handling, and leakage audit; feature engineering (launch-date recovery, reward-tier statistics, pacing ratios); encoding and scaling pipeline; the full six-task EDA with significance testing and feature selection; modeling (baselines, feature selection, tuned Random Forest / XGBoost / LightGBM, chronological validation); interpretability (SHAP, partial dependence, EDA-agreement checks); the recommendation engine (risk thresholds, peer benchmarking, what-if, counterfactual search) and its evaluation; the Streamlit prototype; and all documentation. |

| Role | Name |
|---|---|
| Challenge Advisor (State Street) | Parth Rana |
| AI Studio Coach | Darshan Ugale |

> This project began as a team project and continued as an individual project, so all technical work
> in this repository is my own.

---

## Project Highlights

- Built a reproducible end-to-end pipeline that turns **45,957 raw campaigns** into **38,492 U.S. campaigns** with a final success/fail outcome and a **32-column, launch-time-only model matrix** — recovering the missing launch date (deadline − duration) and engineering reward-tier, pacing, and launch-timing features.
- **Found and removed data leakage** that had inflated the original team benchmark to ~80% accuracy: `pledged`, `funded percentage`, `backers`, `comments`, `updates`, and `update_frequency` are all post-launch. Reporting the honest, lower number is the project's central methodological result.
- **EDA identified goal size as the dominant launch-time driver** (69.0% success under \$1k → 13.0% above \$50k, ρ = −0.26), with reward-tier *count* second and duration third; reward *prices* and launch timing are near-flat.
- **Tuned XGBoost reached ROC-AUC 0.768 / accuracy 0.702 on the held-out test set** (ROC-AUC 0.789 on a forward-looking chronological split) against a 0.547-accuracy / 0.500-AUC majority-class baseline — and SHAP confirms the model learned the same drivers the EDA found.
- **Turned predictions into advice:** a risk-tier flag calibrated to ≥80% precision on failures (P(success) < 0.43), peer benchmarking against similar successful campaigns, and a bounded counterfactual search that lifted **40/40 sampled at-risk campaigns** out of the risk zone with a **median of 2 changes**, delivered through a Streamlit prototype.

---

## Setup and Installation

**1. Clone the repository**
```bash
git clone https://github.com/michelllinstar/StateStreet_BTT_individual.git
cd StateStreet_BTT_individual
```

**2. Create a virtual environment**

**Python 3.11 or newer is required.** On older interpreters (3.8/3.9, which ship with macOS and
are often first on `PATH`) `pip` finds no prebuilt wheels for current pandas and falls back to
compiling from source, which hangs for a long time and then fails. Check before creating the
environment:

```bash
python3 --version        # must be 3.11+; if not, point explicitly at a newer one
python3.13 -m venv .venv && source .venv/bin/activate
# Windows PowerShell
py -3.13 -m venv .venv; .venv\Scripts\Activate.ps1
```

All commands below assume this environment is active. On macOS also run `brew install libomp`,
which XGBoost and LightGBM need.

**3. Install dependencies**
```bash
pip install -r requirements.txt
python -m ipykernel install --user --name kickstarter   # register the kernel for Jupyter
```

**4. Get the data**
Download [the Kickstarter Projects dataset from Kaggle](https://www.kaggle.com/datasets/parienza/kickstarter) (a free Kaggle account is
required) and save the CSV as:
```
data/DSI_kickstarterscrape_dataset.csv
```
The file is 12.9 MB and git-ignored, so it is not in the repository. Keep the filename exactly as
above — the notebook and `src/data_setup.py` both look for that path.

**5. Run the EDA notebook** (Jupyter or VS Code — select the `kickstarter` kernel)

`notebooks/kickstarter_data_prep_and_eda.ipynb` is self-contained and must run first: it writes
`data/processed/`, which everything downstream reads.

**6. Build the Milestone 3–4 artifacts**

The modeling and recommendation notebooks *load* saved artifacts rather than recomputing them, so
these scripts have to run before those notebooks will execute:

```bash
PYTHONPATH=src python src/milestone3_modeling.py    # ~20 min first run, cached in models/ after
PYTHONPATH=src python src/milestone4_analysis.py    # ~1 min
PYTHONPATH=src python src/leakage_experiment.py     # ~2 min, optional (leakage measurement)
```

**7. Run the Milestone 3–4 notebooks** — `kickstarter_modeling.ipynb`, then
`kickstarter_recommendations.ipynb`. To rebuild and re-execute both from the artifacts in one step:
`PYTHONPATH=src python src/build_notebooks.py`.

**8. Launch the prototype**

```bash
PYTHONPATH=src streamlit run app/streamlit_app.py                  # the advisor
PYTHONPATH=src streamlit run app/streamlit_app_with_updates.py     # optional leakage demo
```

### The notebooks

| Notebook | Tasks | What it does |
|----------|-------|--------------|
| `notebooks/kickstarter_data_prep_and_eda.ipynb` | 1–5 | Ingestion & US filtering, cleaning & missing values, feature engineering, encoding & scaling, and the full six-task EDA (goal/duration, category/subcategory, location, rewards & updates, interactions & significance tests, feature-selection write-up). Self-contained — runs top to bottom with no other project files. |
| `notebooks/kickstarter_modeling.ipynb` | Milestone 3 | Splits and leakage controls, feature selection (mutual information, L1, RFECV), baselines vs. tuned Random Forest / XGBoost / LightGBM, and interpretability (SHAP, partial dependence). Loads the artifacts written by `src/milestone3_modeling.py`. |
| `notebooks/kickstarter_recommendations.ipynb` | Milestone 4 | Risk-threshold selection, peer benchmarking, what-if curves, counterfactual change sets, and the evaluation of the recommendations. Loads the artifacts written by `src/milestone4_analysis.py`. |

Running the EDA notebook end to end writes:

| Output | Contents |
|---|---|
| `data/processed/kickstarter_us_clean.csv` | 38,492 × 30 — cleaned, unscaled, real units. Use for EDA and for reading rows by eye. |
| `data/processed/train_encoded.csv` | 30,793 × 33 — encoded and scaled, plus the `success` label. |
| `data/processed/test_encoded.csv` | 7,699 × 33 — same transform, fitted on train only. |
| `figures/eda_*.png` | 15 EDA charts. |

---

## Repository structure

```
.
├── data/
│   ├── DSI_kickstarterscrape_dataset.csv   # raw Kaggle file (git-ignored, download yourself)
│   └── processed/                          # written by the prep notebook (git-ignored)
├── figures/
│   ├── eda_*.png                           # Milestone 2 EDA charts (15)
│   ├── milestone3/                         # model comparison, SHAP, PDP, leakage
│   └── milestone4/                         # threshold, peer benchmark, what-if
├── notebooks/
│   ├── kickstarter_data_prep_and_eda.ipynb     # Milestones 1–2
│   ├── kickstarter_modeling.ipynb              # Milestone 3, Tasks 1–6
│   └── kickstarter_recommendations.ipynb       # Milestone 4, Tasks 1–6
├── src/
│   ├── data_setup.py             # feature policy, splits, CV, leakage controls
│   ├── milestone3_modeling.py    # baselines → tuning → comparison → SHAP
│   ├── recommender.py            # risk tiers, peer benchmarks, what-if, counterfactuals
│   ├── milestone4_analysis.py    # Milestone 4 run, writes reports/ + figures/milestone4
│   ├── leakage_experiment.py     # measures what the post-launch columns are worth
│   └── build_notebooks.py        # builds + executes the two notebooks from the artifacts
├── app/
│   ├── streamlit_app.py                    # interactive prototype (Milestone 4 Task 5)
│   └── streamlit_app_with_updates.py       # leakage demo: honest vs leaked model, side by side
├── models/                       # final_model.joblib, final_model_leaky.joblib, cached searches (git-ignored)
├── reports/                      # metrics JSON/CSV, example recommendations, final report
├── requirements.txt
├── LICENSE
└── README.md
```

Milestones 1–2 live entirely in their notebook. Milestones 3–4 keep the heavy computation in `src/`
so it is reproducible and testable; the two notebooks load the saved artifacts and carry the
write-ups, which also keeps them fast to re-run — and is why the scripts in step 6 run before the
notebooks in step 7.

Milestones 1–2 are reproduced by step 5 above; Milestones 3–4 by steps 6–8.

---

## Project Overview

Crowdfunding creators often set goals and campaign lengths without knowing what tends to work. This project uses past Kickstarter data to (1) predict whether a campaign will succeed and (2) turn the patterns behind successful campaigns into practical advice, such as setting a more realistic goal or a shorter campaign.

**Scope.** U.S. campaigns only, launched 2009–mid-2012, with a resolved outcome (successful or
failed). The model may use *only* information a creator has fixed before launch; everything
observable after the campaign goes live is excluded by design. Out of scope: non-U.S. campaigns,
live/canceled/suspended campaigns, forecasting dollars pledged, and causal claims.

**Goals.**
1. Predict pre-launch whether a campaign will succeed, using launch-time features only.
2. Explain *which* settings drive the prediction, and check those explanations against the EDA.
3. Flag at-risk campaigns and recommend the smallest realistic set of changes that clears the risk zone.

**ML problem type:** supervised binary classification (1 = successful, 0 = failed).
**Baseline to beat:** 54.7% — always predicting "successful". Classes are near-balanced, so accuracy
is a meaningful headline metric, reported alongside precision, recall, F1 and ROC-AUC.
**Target:** ~80% accuracy, carried over from the original team project's Random Forest
(≈80.2% accuracy, F1 ≈ 0.834). That figure was produced **before** the leakage columns were
identified, so it is treated as a loose reference rather than a goal to match — a clean
launch-time-only model should be expected to score lower, and that is the correct outcome.

### Relevance to the business

State Street's challenge framing is about **evaluating early-stage ventures from limited,
pre-decision information** — the same shape of problem as underwriting, credit screening, or
assessing a fund's prospects before capital is committed. Kickstarter is an unusually clean public
proxy: thousands of comparable ventures, each with a small set of choices fixed at launch and an
unambiguous binary outcome.

What transfers to a financial-services setting is less the Kickstarter numbers than the method:

- **Leakage discipline.** The headline finding here is that an ~80% accuracy benchmark collapsed to
  ~70% once post-launch columns were removed. In any deployed risk model, a feature that is only
  observable after the decision point produces exactly this kind of flattering, useless score —
  finding it before deployment is the whole job.
- **Scoring is not enough; the decision needs an action.** A probability alone does not tell anyone
  what to do. The Milestone 4 layer separates *actionable* levers from *fixed* context, bounds every
  recommendation to a realistic range, and surfaces peer benchmarks — the pattern behind any
  risk-mitigation or advisory product.
- **Explainability as a requirement, not a nice-to-have.** SHAP attributions are checked
  automatically against the independent EDA findings, so the model's reasoning is auditable rather
  than asserted — the standard a regulated institution would apply.
- **Honest uncertainty.** The limitations section states plainly what the model cannot support
  (causal claims, calibrated absolute probabilities, post-2012 generalization), which is the
  information a decision-maker actually needs in order to use a score responsibly.

---

## Data Exploration

**Dataset:** Kickstarter Projects (Kaggle), 45,957 rows × 17 columns (CSV).
**Coverage:** campaigns launched 2009-04-21 → 2012-05-29 (deadlines through 2012-06-03). This is
early-platform Kickstarter, so conclusions do not automatically transfer to the platform today.

### Data preparation log

| Step | Rows after |
|------|-----------|
| Raw data | 45,957 |
| Keep `successful` / `failed` (drop live, canceled, suspended) | 41,965 |
| Fix HTML codes in labels (14 → 13 categories) | 41,965 |
| Keep U.S. campaigns (valid 2-letter state), split location into city and state | 38,533 |
| Drop rows missing essential fields | **38,492** |

**Leakage quarantined:** `pledged`, `funded percentage`, `backers`, `comments`, `updates`, and
`update_frequency` are only
observable after a campaign runs. `funded date` is the deadline — it is kept just long enough to
recover the launch date, then dropped.

**Encoding:** one-hot for `category` (13 levels); cross-fitted target encoding for `subcategory`
(49) and `state` (51); `city` dropped (3,153 values, captured by `state`).
**Scaling:** `StandardScaler` on all numerics, with `log1p` applied first to the skewed money
columns. Encoders and scalers are fitted on the **training split only**.

**Engineered features:** `duration_days` and launch calendar position (recovered from
deadline − duration), reward-tier statistics (`min`/`max`/`mean`/`median`/`spread`, `n_reward_tiers`),
and pacing ratios (`goal_per_day`, `backers_needed_at_mean_reward`, `reward_min_to_goal`), plus an
`is_default_30d` flag.

### Key EDA findings
Overall success rate: **54.7%** (classes are fairly balanced).

| Factor | Finding | Spearman ρ |
|--------|---------|-----------|
| Goal | 69.0% under \$1k → 13.0% above \$50k, monotonic across every band | −0.26 |
| Reward tiers (count) | 36.1% at 1–3 tiers → 68.9% at 13+ | +0.15 |
| Duration | 67.8% under 15 days → 41.6% past 60 days | −0.13 |
| Category | Dance 76.1%, Theater 70.5%, Music 67.8% / Fashion 32.5%, Technology 38.3% | — |
| State | 37.0% (FL) → 65.2% (NY) among states with 200+ campaigns; CA + NY = 38% of all | — |
| Reward *prices* | Near-flat — `reward_min`/`mean`/`max`/`spread` all \|ρ\| ≤ 0.03 | ~0 |
| Launch timing | Near-flat — year moves only 56.5% (2009) → 53.3% (2012) | ~0 |
| Subcategory | Widest categorical spread: 28.3% → 76.1% across 49 levels, all 119+ campaigns | — |
| Updates (leakage) | 20.3% at zero updates → 93.4% past 20 — excluded from the model | — |

### Charts

All fifteen figures are regenerated by the notebook into `figures/` as `eda_*.png`.

**Goal — distribution, split by outcome, and success rate by band**
![Goal](figures/eda_goal.png)
*Annotation: goals are heavily right-skewed (hence the `log1p` transform), the failed distribution
sits visibly to the right of the successful one, and the right-hand panel falls monotonically across
every band — 69.0% under \$1k down to 13.0% above \$50k. This single chart is the strongest
launch-time signal in the dataset and the reason `goal_log` leads both the feature ranking and the
SHAP ordering.*

**Duration — distribution, split by outcome, and success rate by band**
![Duration](figures/eda_duration.png)
*Annotation: shorter is better overall (67.8% under 15 days → 41.6% past 60), but the trend breaks
at exactly 30 days — the 53.6% at the platform default underperforms the 61.0% of the 31–45 day
band. The spike at 30 in the left panel shows why: that band is dominated by creators who accepted
the default rather than chose a length, a selection effect captured by the `is_default_30d` flag.*

**Reward tiers — count, cheapest tier, and average tier price by outcome**
![Rewards](figures/eda_rewards.png)
*Annotation: the **count** of reward tiers separates the outcomes clearly (36.1% success at 1–3
tiers → 68.9% at 13+), while the **prices** of those tiers barely move the needle (|ρ| ≤ 0.03,
visible as nearly identical distributions in the middle and right panels). This split — structure
matters, price does not — is what justified dropping `reward_mean/median/max/spread` and keeping
`n_reward_tiers`.*

**Success rate by category**
![Category](figures/eda_category.png)
*Annotation: a 44-point spread from Dance (76.1%) to Fashion (32.5%), wider than any numeric feature
produces — but category is fixed context a creator cannot change, so it informs the model without
ever becoming a recommendation.*

**Success rate by state** (200+ campaigns)
![State](figures/eda_state.png)

**Launch timing — year, month, weekday**
![Timing](figures/eda_timing.png)

**Spearman correlation, launch-time features only**
![Correlation](figures/eda_correlation.png)

**Goal × duration interaction** (cells with 30+ campaigns)
![Goal x duration](figures/eda_goal_duration.png)

**Best and worst subcategories** (100+ campaigns, parent category in parentheses)
![Subcategory](figures/eda_subcategory.png)

**Success rate by city** (150+ campaigns)
![City](figures/eda_city.png)

**Success rate by state — tile map**
![State map](figures/eda_state_map.png)

**Updates — post-launch, shown only to size the leak**
![Updates](figures/eda_updates.png)

**Pairwise relationships among the leading launch-time features**
![Pairplot](figures/eda_pairplot.png)

**Category × goal and category × duration interactions**
![Interactions](figures/eda_interactions.png)

### Statistical confirmation and feature selection

With 38,492 rows every effect is significant at p < 0.01, so the ranking rests on effect sizes rather
than p-values.

| Test | Feature | Effect size | Verdict |
|---|---|---|---|
| Chi-square | `subcategory` / `category` / `state` | Cramér's V 0.261 / 0.221 / 0.157 | Keep all three |
| Chi-square | `region` (4 Census regions) | 0.101 | Lossy recoding of `state` — dropped |
| Chi-square | `launch_dow`, `is_default_30d`, `launch_month`, `launch_year` | 0.020–0.030 | Significant but trivial |
| Mann-Whitney | `goal_log` | rank-biserial −0.302 (medium) | Strongest numeric |
| Mann-Whitney | `backers_needed_at_mean_reward`, `goal_per_day`, `reward_min_to_goal`, `n_reward_tiers`, `duration_days` | −0.283 → +0.170 (small) | Keep |
| Mann-Whitney | `reward_mean/min/max/median/spread` | \|r\| ≤ 0.032 (negligible) | Drop or collapse |

The Welch t-test and Mann-Whitney disagree on the reward prices (`reward_max`: t = −14.4, p = 5e-47
vs. U-test p = 0.20); the t-test is reacting to the \$10,000 censoring in the tail, so the rank-based
result is the one trusted.

**Location.** Observed and category-mix-expected state rates correlate at 0.65, and controlling for
each state's category composition shrinks the spread only from 28.3 to 25.6 points — geography is not
just a category artifact. Residual leaders: NY +9.3, MA +7.6, OR +7.1; trailers: FL −16.3, NV −13.6,
GA −11.1.

![State, category-adjusted](figures/eda_state_adjusted.png)
*Annotation: observed vs. category-mix-expected success rate per state. Points far from the diagonal
are states whose performance is **not** explained by the kinds of projects launched there — which is
the evidence for keeping `state` as a target-encoded feature.*

`state` is therefore kept (target-encoded), `region` is not used, and `city` (3,153 levels)
is dropped.

**Interactions.** Within-category ρ(`goal_log`, success) runs from −0.30 (Food, Publishing) to −0.13
(Dance), so the goal penalty is category-dependent — an argument for tree ensembles or explicit
Goal × Category terms over plain logistic regression.

**Collinearity (|ρ| ≥ 0.8).** `reward_max`/`reward_spread` 0.993, `reward_mean`/`reward_max` 0.979,
`reward_mean`/`reward_spread` 0.960, `goal_log`/`goal_per_day` 0.929,
`reward_mean`/`reward_median` 0.828.

**Recommended feature set for Milestone 3**
- *Keep (ranked):* `goal_log`, `backers_needed_at_mean_reward`, `goal_per_day`, `subcategory`,
  `category`, `n_reward_tiers`, `duration_days`, `state`.
- *Keep but expect little:* `reward_min_to_goal`, `is_default_30d`, `launch_month`, `launch_dow`,
  `launch_year`.
- *Drop:* `reward_mean`, `reward_median`, `reward_max`, `reward_spread` (negligible and mutually
  collinear), `region`, `city`, and every post-launch column.
- *Linear baseline only:* keep one of the three goal-derived features; tree models can take all three.
- *Class imbalance:* none worth correcting at 54.7% / 45.3% — no resampling or class weighting.

### Challenges
- **Data leakage:** `funded percentage` (ρ = 0.86), `backers` (0.72), `pledged` (0.70),
  `update_frequency` (0.57), `updates` (0.55) and `comments` (0.47) all beat every genuine
  launch-time feature. All six are excluded from the model matrix.
- **The 30-day artifact:** the exactly-30-day band (53.6%) underperforms the 31–45 day band (61.0%),
  breaking the otherwise-downward duration trend. 30 days is Kickstarter's default, so that band is
  dominated by creators who accepted it rather than chose it — a selection effect, handled with the
  `is_default_30d` flag.
- **Skewed and censored values:** goals reach \$21.47M (= 2³¹ cents, an overflow sentinel rather than
  a real goal) and reward amounts cap at exactly \$10,000 in the source scrape. Log transforms and
  rank-based correlation limit the damage; a hard upper clip is worth testing at the modeling stage.
- **Correlated features:** `goal_log`, `goal_per_day` and `backers_needed_at_mean_reward` share
  terms, as do the reward statistics. Tree models tolerate this; a linear baseline needs
  regularization.

---

## Model Development *(Milestone 3 — complete)*

Notebook: `notebooks/kickstarter_modeling.ipynb`. Code: `src/data_setup.py`, `src/milestone3_modeling.py`.

### Why these methods

| Choice | Justification |
|---|---|
| **Tree ensembles (RF, XGBoost, LightGBM)** as the main candidates | EDA showed the goal penalty is *category-dependent* (within-category ρ ranges −0.30 to −0.13), i.e. genuine interactions. Gradient-boosted trees capture those without hand-specifying every term, and they tolerate the heavy collinearity among the goal-derived features (ρ up to 0.93) that would destabilize a plain linear fit. |
| **Logistic regression kept as a second baseline** | Cheap, interpretable, and the honest test of whether the ensembles earn their complexity. They beat it by only ~1.5 AUC points — a finding worth reporting, not hiding. |
| **Majority-class baseline** | At a 54.7% base rate, accuracy is easy to fake. Every model is reported against the 0.547-accuracy / 0.500-AUC floor. |
| **ROC-AUC for model selection** | Threshold-free and robust on near-balanced classes, so selection is not entangled with the risk cutoff, which is chosen separately in Milestone 4 from a precision constraint. |
| **`RandomizedSearchCV` over grid search** | Covers a wide hyperparameter space at a fraction of the cost; the ~0.01 AUC spread between the three tuned ensembles indicates the search was not the binding constraint. |
| **`Pipeline` + `ColumnTransformer` for all preprocessing** | The only reliable way to keep scalers, encoders, and the rare-subcategory map from seeing validation folds. Given that leakage was the project's core problem, this was non-negotiable. |
| **Stratified *and* chronological splits** | Random splits let a model peek at contemporaneous campaigns. The time-ordered split answers the question that actually matters — does it work on *later* campaigns? |
| **SHAP for interpretability** | Per-prediction attributions are what the recommendation layer needs ("why is this campaign flagged?"), and they are directly comparable to the EDA, enabling the automated direction checks. Gain importance alone is global and biased toward high-cardinality features. |
| **No SMOTE / class weighting** | 54.7% / 45.3% needs no correction; resampling would only distort the probabilities the risk tiers depend on. Class weights were tested and did not help. |
| **Hand-written counterfactual beam search instead of DiCE** | The Milestone 4 bounds (goal ≥ \$500 and ≥ 60% of the creator's own goal, duration 1–60 days) must be enforced *inside* the search; a library that filters afterwards wastes the search budget and can return nothing feasible. |

- **Splits.** Stratified 70/15/15 train/validation/test (success rate 0.547 in all three) plus a
  **chronological** split by `launch_date` as a harder, forward-looking test. Model selection runs
  on 5-fold `StratifiedKFold` over the training split.
- **Leakage control.** Scaling and one-hot encoding sit inside a `Pipeline`, so they fit on
  training folds only; the rare-subcategory grouping map is counted on train and replayed on
  validation/test; the post-launch columns `updates` and `update_frequency` are dropped outright,
  which is what the original ~80% benchmark had been leaning on.
- **Feature selection.** Mutual information, L1 logistic regression, and RFECV, plus an ablation of
  the engineered extras (Goal × Category interactions, grouped rare subcategories).

![Mutual information](figures/milestone3/m3_mutual_information.png)
*Mutual information with `success` on the training split. The goal-relative features lead —
`goal_vs_category_median`, `backers_needed_at_mean_reward`, `goal_vs_subcategory_median` — which is
why the engineered interactions were kept. The four launch-timing features and `is_default_30d`
register essentially zero, matching the near-flat timing result from the EDA.*
- **Models.** Majority-class and logistic-regression baselines; Random Forest, XGBoost and LightGBM
  each tuned with `RandomizedSearchCV` on ROC-AUC. The target is near balanced (~55% success), so
  class weights were tested and SMOTE was not needed.
- **Interpretability.** Gain importance, SHAP (global summary, global bar, single-campaign
  waterfall), partial dependence, and an automated check that SHAP directions agree with the
  Milestone 2 EDA — all four checks pass.

---

## Code Highlights

| File | What it does | Key functions |
|---|---|---|
| `src/data_setup.py` | Single source of truth for the feature policy and all split/CV logic, so modeling and recommendations cannot disagree about what a feature means. | `prepare()` — one call returns splits + a fitted preprocessor for a given config; `make_preprocessor()` — the `ColumnTransformer` that keeps scaling/encoding leak-free; `stratified_splits()` / `time_splits()` — the 70/15/15 random and chronological partitions; `group_rare_subcategories()` — counts rare levels on **train** and replays the map elsewhere; `add_interactions()` — `tiers_per_week`, `goal_x_duration`, goal-vs-category-median. |
| `src/milestone3_modeling.py` | The modeling run: baselines → feature selection → tuned ensembles → test-set scoring → SHAP. Writes `reports/m3_*` and `figures/milestone3/`. | `main()` — the whole pipeline end to end; `evaluate()` — uniform CV + holdout scoring for every model, which is what makes the comparison table apples-to-apples; `metrics_at()` — the six metrics; `cached_fit()` — caches each `RandomizedSearchCV` to `models/`, turning a ~20-minute run into seconds on re-run. |
| `src/recommender.py` | The recommendation engine. A `CampaignSpec` dataclass holds only the creator-settable knobs; everything derived is recomputed from it, so a what-if change propagates coherently instead of leaving an inconsistent row. | `choose_risk_threshold()` — picks the cutoff from the failure PR curve under a ≥80%-precision constraint; `peer_benchmark()` / `peer_sentences()` — nearest-neighbour matching against successful peers, rendered as plain English; `what_if_curve()` — single-knob sensitivity; `counterfactual_search()` — bounded beam search for the smallest clearing change set; `_bounded()` — the realism guardrail every candidate passes through; `shap_reasons()` — per-campaign explanation; `recommend()` / `plain_language_report()` — the public entry points. |
| `src/milestone4_analysis.py` | Runs the recommendation engine over the at-risk test campaigns and produces the evaluation (bound violations, contradictions, change counts, predicted gains). Writes `reports/m4_*` and `figures/milestone4/`. | `main()` |
| `src/leakage_experiment.py` | Diagnostic that measures the post-launch leak: holds the model config and splits fixed and varies only the feature set, adding `updates` / `update_frequency` back. Writes `reports/leakage_experiment.*` and `figures/milestone3/m3_leakage_auc.png`. | `main()`, `build()` — rebuilds the pipeline per feature set so the comparison is clean |
| `src/build_notebooks.py` | Builds and executes both Milestone 3–4 notebooks from the saved artifacts, so the write-ups never drift from the numbers. | `build()` |
| `app/streamlit_app.py` | **The real tool.** Enter a campaign → probability, risk tier, peer table, ranked recommendations, smallest change set, what-if curves, SHAP reasons. Launch-time features only. | — |
| `app/streamlit_app_with_updates.py` | **Teaching version, not a tool.** Scores the same campaign through the honest model and the leaked one side by side, with a slider for the post-launch update count. Requires `models/final_model_leaky.joblib` from the leakage experiment. | — |
| `notebooks/kickstarter_data_prep_and_eda.ipynb` | Self-contained Milestones 1–2: ingestion, cleaning, feature engineering, encoding, and the full EDA. Writes `data/processed/` and `figures/eda_*.png`. | — |

---

## Results & Key Findings

**Validation split (cross-validated ROC-AUC drives selection):**

| Model | CV ROC-AUC | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|-----------|----------|-----------|--------|----|---------|
| Majority class | — | 0.547 | 0.547 | 1.000 | 0.707 | 0.500 |
| Logistic Regression | 0.762 | 0.705 | 0.710 | 0.779 | 0.743 | 0.759 |
| Random Forest (tuned) | 0.767 | 0.705 | 0.716 | 0.764 | 0.739 | 0.757 |
| **XGBoost (tuned)** | **0.777** | 0.712 | 0.711 | 0.796 | 0.751 | 0.772 |
| LightGBM (tuned) | 0.775 | 0.708 | 0.708 | 0.793 | 0.748 | 0.768 |

**Selected model: tuned XGBoost**, refit on train+validation and scored once on the held-out test
set: **accuracy 0.702, precision 0.699, recall 0.799, F1 0.745, ROC-AUC 0.768, average precision
0.781**. Retrained on the chronological split it reaches **ROC-AUC 0.789** on later campaigns, so
the result is not an artefact of the random partition.

**What the model learned**

- **Goal size dominates.** `goal_log` is a top-two SHAP feature and its effect is strongly negative
  (SHAP ↔ value correlation −0.92), with the goal-relative features
  `backers_needed_at_mean_reward` and `reward_min_to_goal` right behind.
- **Reward design is the other big lever.** `tiers_per_week` is the largest SHAP contributor and
  `n_reward_tiers` third, both positive (+0.90).
- **Duration matters least of the three** and is mildly negative (−0.15) once the goal is known.
- **Gradient boosting beats logistic regression by only ~1.5 AUC points**, and the engineered
  interactions moved the linear model by under 0.002 — most of the signal here is close to linear.

**Every model against the baseline, and cross-validated AUC by model**

| Against the baseline | CV ROC-AUC by model |
|---|---|
| ![Baseline vs model](figures/milestone3/m3_baseline_vs_model.png) | ![CV AUC](figures/milestone3/m3_cv_auc_by_model.png) |

*All four models clear the 0.547-accuracy / 0.500-AUC majority-class floor, and the gap between the
best and worst of them (0.762 → 0.777 CV AUC) is far smaller than the gap to the baseline. The
right-hand panel is what model selection actually used.*

**ROC and precision–recall curves**

| ROC | Precision–Recall |
|---|---|
| ![ROC](figures/milestone3/m3_roc_curves.png) | ![PR](figures/milestone3/m3_pr_curves.png) |

**Test-set confusion matrix**
![Confusion matrix](figures/milestone3/m3_confusion_matrix_test.png)
*The model is tuned toward recall (0.799): it catches most successes at the cost of some false
positives — the right trade-off here, since the risk flag in Milestone 4 is derived from a separate,
precision-constrained cutoff rather than from this 0.5 threshold.*

**Gain importance vs. SHAP — why the method matters**

| XGBoost gain importance | Mean absolute SHAP |
|---|---|
| ![Gain importance](figures/milestone3/m3_feature_importance.png) | ![SHAP bar](figures/milestone3/m3_shap_bar.png) |

*These two disagree, and the disagreement is the point. Gain importance puts one-hot category and
state columns on top (`category_Music` first), because split-gain rewards high-cardinality
categoricals that carve out small pure groups. SHAP, which attributes the actual effect on each
prediction, puts `tiers_per_week` and the goal-derived features first. The SHAP ordering is the one
the recommendation layer uses and the one that matches the Milestone 2 EDA — which is exactly the
reason the method table lists gain importance as insufficient on its own.*

**SHAP global summary — what the model actually uses**
![SHAP summary](figures/milestone3/m3_shap_summary.png)
*Reward-tier density (`tiers_per_week`) and the goal-derived features lead, and their directions
match the Milestone 2 EDA: high goals push the prediction down, more reward tiers push it up. All
four automated direction checks pass.*

**One campaign, explained**
![SHAP waterfall](figures/milestone3/m3_shap_waterfall_example.png)
*A single prediction decomposed: this campaign starts at the base rate E[f(X)] = 0.188 and lands at
f(x) = 0.631. A dense reward ladder (`tiers_per_week` = 1.92) contributes +0.39 and being in DC adds
+0.26, while its duration and goal-per-day pull it back down. This per-prediction view is what the
prototype shows a creator under "why the model sees risk here" — a global ranking cannot answer that
question for one campaign.*

**Partial dependence**
![Partial dependence](figures/milestone3/m3_partial_dependence.png)

### Measuring the leak

The claim that the original ~80% benchmark was leakage rather than signal is testable, so it is
tested. `src/leakage_experiment.py` holds the selected XGBoost configuration and the splits fixed
and varies *only* the feature set, adding the post-launch columns back one at a time:

| Feature set | Features | CV ROC-AUC | Val ROC-AUC | **Test ROC-AUC** | Test accuracy | Test F1 |
|---|---|---|---|---|---|---|
| **Launch-time only (reported)** | 23 | 0.7769 | 0.7716 | **0.7680** | 0.7016 | 0.7454 |
| + `updates` | 24 | 0.9045 | 0.8995 | 0.9053 | 0.8277 | 0.8452 |
| + `update_frequency` | 24 | 0.9041 | 0.8985 | 0.9055 | 0.8290 | 0.8458 |
| + both (what the original benchmark had) | 25 | 0.9039 | 0.8990 | 0.9053 | 0.8307 | 0.8477 |

![Leakage](figures/milestone3/m3_leakage_auc.png)

**Only the first row is a model.** The other three score a campaign using how many updates its
creator posted *during* the campaign — information that does not exist at the moment a creator is
choosing a goal and a duration, and that partly reflects the outcome itself (creators post more when
a campaign is going well). They cannot be deployed for pre-launch advice and are reported here
purely as a measurement.

**The leak needs no model at all.** Scoring each raw column on its own against the label:

| Column | AUC alone | Available before launch? |
|---|---|---|
| `funded percentage` | **1.0000** | No — it *is* the label (≥100% means successful) |
| `backers` | 0.9184 | No |
| `pledged` | 0.9083 | No |
| `updates` | 0.8143 | No |
| `comments` | 0.7541 | No |
| `goal` | 0.6494 | **Yes** |
| `n_reward_tiers` | 0.5849 | **Yes** |
| `duration_days` | 0.5742 | **Yes** |

`updates` alone (0.814) outscores the entire 23-feature launch-time model (0.768). A legitimate
feature never does that — the gap is the signature of a leak. The mechanism is behavioural and runs
backwards from what a predictor needs: **33% of campaigns posted zero updates and 79.7% of those
failed**, because creators stop posting when a campaign is visibly dying and keep posting when it is
winning. The column records the outcome rather than anticipating it.

Three further things worth noting:

- **The leak is worth +0.137 ROC-AUC and +12.9 accuracy points** — 0.768 → 0.905 and 0.702 → 0.831.
  That accounts for essentially the entire gap to the original ~80% benchmark, which is the
  quantitative version of this project's central claim.
- **A single column does all of it.** `updates` alone reaches 0.9053; adding `update_frequency` on
  top moves test AUC by 0.0000 (they are near-duplicates of each other, ρ = 0.55 and 0.57 with the label). There is no
  partial-credit version of this leak to keep.
- **Cross-validation does not catch it.** CV ROC-AUC rises to 0.904 right alongside the test score,
  because the column is leaky in every fold. No amount of careful splitting detects a feature that
  should not have been collected in the first place — only reasoning about *when* each value becomes
  known does.

The honest row reproduces the reported 0.7680 exactly, which also serves as a regression check that
the experiment harness matches the Milestone 3 pipeline.

`app/streamlit_app_with_updates.py` makes this interactive: it scores the *same* campaign through
both models side by side. Version A is a flat line as you move the update slider — the column is not
one of its inputs — while Version B sweeps from 1% to 92% on that slider alone.

To reproduce:

```bash
PYTHONPATH=src python src/leakage_experiment.py                      # ~2 min, also writes the leaked model
PYTHONPATH=src streamlit run app/streamlit_app_with_updates.py       # side-by-side comparison
```

The `include_leaky=True` flag on `data_setup.prepare()` exists only for this script. Every other
result in this repository uses the default, which drops both columns.

---

## Risk Flags & Recommendations *(Milestone 4 — complete)*

Notebook: `notebooks/kickstarter_recommendations.ipynb`. Code: `src/recommender.py`,
`src/milestone4_analysis.py`. Prototype: `app/streamlit_app.py`.

- **At-risk definition.** The cutoff is read off the Precision–Recall curve of the *failure*
  problem: the most generous cutoff whose flags are still ≥80% real failures lands at
  **P(success) < 0.43**. On the test set that flags 30% of campaigns, **75% of which really failed**
  against a 45% base failure rate. Tiers: High risk < 0.43, Medium risk < 0.60, Low risk above.
- **Actionable vs fixed.** Only goal, duration, reward-tier count, reward prices and launch timing
  become recommendations, each bounded (duration 1–60 days, goal never below \$500 or below 60% of
  the creator's own goal). Category, subcategory, state and launch year are context. Derived
  columns are recomputed from the knobs so a what-if change propagates coherently.
- **Peer benchmarking.** Nearest-neighbour matching against *successful* campaigns in the same
  subcategory (falling back to category) produces lines like “Successful Board & Card Games
  campaigns similar to yours average a \$8,486 goal over 47 days with 9 reward tiers; yours is
  \$25,000 over 60 days with 4 tiers.”
![Peer benchmark](figures/milestone4/m4_peer_benchmark_example.png)
*A flagged Webseries campaign against the median of its matched successful peers: the same 30-day
duration, but a goal 50% higher (\$7,500 vs \$5,000) and two fewer reward tiers (6 vs 8). The
comparison is what makes a recommendation concrete — it names a target the creator can aim at
instead of telling them the goal is "too high".*

- **What-if and counterfactuals.** One-feature sensitivity curves, plus a beam search over a
  bounded discrete grid that finds the smallest realistic change set clearing the risk zone — the
  job DiCE does, implemented directly so the bounds are enforced inside the search.
- **Evaluation.** Across 40 sampled at-risk test campaigns: **median 2 changes**, mean predicted
  gain **+46 percentage points**, all 40 lifted above the cutoff and 97.5% past the stretch target.
  Zero bound violations, zero contradictory change sets. Reward-tier count was the top lever for
  31 of 40 campaigns. Every recommended goal change lowers the goal and every duration change
  shortens the campaign, matching the Milestone 2 EDA.
- **Honest caveat.** These are *predicted* probabilities learned from 2009–2012 correlations.
  Following a recommendation raises the prediction; it does not guarantee funding. Full discussion
  in `reports/final_report.md`.

**Choosing the risk cutoff from the failure PR curve**
![Threshold](figures/milestone4/m4_threshold_pr_curve.png)
*P(success) < 0.43 is the most generous cutoff whose flags are still ≥80% real failures.*

**Which levers the engine reaches for, and the effect of the change sets**

| Top levers | Before → after |
|---|---|
| ![Top levers](figures/milestone4/m4_top_levers.png) | ![Before and after](figures/milestone4/m4_before_after.png) |

*Reward-tier count was the top lever for 31 of 40 campaigns; all 40 cleared the cutoff.*

**What-if sensitivity curves for one flagged campaign**
![What-if](figures/milestone4/m4_what_if_curves.png)

---

## Discussion and Reflection

### What worked

- **Treating leakage detection as a first-class task.** Running correlations against the label
  *before* modeling is what surfaced `funded percentage` (ρ = 0.86), `backers` (0.72), `pledged`
  (0.70) and `updates` (0.55). Had modeling started first, the ~80% number would have looked like
  success and the project would have shipped a model that cannot run before launch.
- **Letting the EDA drive the model class.** The within-category goal correlations (−0.30 to −0.13)
  predicted that interactions matter, and the collinearity findings predicted that a plain linear
  model would struggle — both of which held up, and the tree ensembles were chosen on that evidence
  rather than by default.
- **Using effect sizes instead of p-values.** At 38,492 rows everything is significant at p < 0.01,
  so the significance tests were worthless for ranking. Cramér's V and rank-biserial correlation
  produced a ranking that the model's SHAP ordering later independently reproduced.
- **Separating actionable knobs from fixed context.** This one design decision is what made the
  recommendations credible. The model is free to use category, subcategory, and state; the
  recommender is structurally incapable of telling a creator to move to New York.
- **Keeping heavy computation in `src/` and the write-ups in notebooks.** Caching the hyperparameter
  searches to `models/` turned a ~20-minute run into seconds, which made iteration on the
  recommendation layer practical.

### What didn't work, and why

- **The ~80% accuracy target was unreachable, and correctly so.** The honest model lands at 0.702
  accuracy / 0.768 AUC. The missing 10 points were leakage, not modeling skill. Reporting the lower
  number was the right call, but it meant abandoning the project's original success criterion
  mid-stream.
- **Gradient boosting barely beat logistic regression** — ~1.5 AUC points, with the engineered
  interactions moving the linear model by under 0.002. The interaction evidence from the EDA was
  real but weak in aggregate, so most of the signal is close to linear and the ensemble's
  complexity buys very little.
- **Reward *prices* turned out to be noise.** Five engineered features (`reward_mean/min/max/
  median/spread`) were built on the assumption that pricing structure matters; all came in at
  |ρ| ≤ 0.03 and were dropped. The Welch t-test initially suggested otherwise (`reward_max`:
  p = 5e-47), which was the \$10,000 censoring in the tail fooling a mean-based test — a useful
  lesson in trusting the rank-based result when the data is censored.
- **The +46pp mean predicted gain is a weaker result than it appears.** The counterfactual search
  optimizes the *model's* score for campaigns that start with very low probabilities, so a large
  movement is close to guaranteed. It measures model sensitivity, not real-world lift, and is
  reported that way.
- **Accuracy plateaued near 0.70 regardless of model or tuning.** The drivers that plausibly
  dominate real outcomes — video quality, creator audience, press, product appeal — are simply not
  in the dataset. More modeling effort would not have moved this; more *features* would.
- **One counterfactual result looked wrong before it looked right.** In 8 of 40 change sets the
  engine *raises* the cheapest reward price (\$1 → \$10–\$50), which reads as contradicting
  "low entry price helps." It is actually moving the campaign toward the successful-peer median and
  away from the \$1 token tier. Catching this required reading the outputs case by case rather than
  trusting the aggregate evaluation metrics.

### Reflection

The most valuable output of this project is not the 0.768 AUC — it is the documented gap between
0.80 and 0.70 and the explanation of where it went. A model that scores well on information it
could not possibly have at decision time is worse than a weaker honest model, because it will be
trusted. The second lesson is that a probability is not a product: nearly all of the work that makes
this usable sits in Milestone 4, in deciding what a creator can actually change, what a realistic
change looks like, and how to say so in a sentence.

---

## Next Steps

- Refresh with post-2012 Kickstarter data and re-check whether the same drivers hold.
- Add pre-launch signals the dataset lacks: video present, description length/readability, creator
  history, social reach.
- Calibrate probabilities (Platt or isotonic) so the risk tiers carry an honest absolute meaning.
- Validate causally — an A/B or quasi-experimental study on goal and reward-tier choices — before
  presenting any of this as guidance rather than benchmarking.
- Add a money-raised objective so goal-reduction advice is traded off against the funds a creator
  actually needs.
- Test a hard upper clip on `goal` to handle the \$21.47M overflow sentinel.

Known limitations, carried forward:

- **Association, not causation.** More reward tiers correlate with success, most plausibly as a
  proxy for creator preparation. Recommendations are framed accordingly.
- **Era.** The data stops in mid-2012.
- **Ceiling.** The strongest real-world drivers (video, audience, press, product appeal) are not in
  the data, which caps accuracy around the high-0.7s AUC seen here.

---

## License

The code in this repository is released under the [MIT License](LICENSE) — free to use, modify, and
distribute with attribution.

The underlying **Kickstarter Projects dataset is not covered by this license**. It is a third-party
Kaggle dataset, is git-ignored rather than redistributed here, and must be downloaded from Kaggle
under its own terms. Figures and reports derived from it are shared for educational purposes.

---

## References

- [Kickstarter](https://www.kickstarter.com/)
- [Kickstarter Projects dataset (Kaggle)](https://www.kaggle.com/datasets/parienza/kickstarter) — the raw `DSI_kickstarterscrape_dataset.csv` used here
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [pandas documentation](https://pandas.pydata.org/docs/)
- [XGBoost documentation](https://xgboost.readthedocs.io/)
- [SHAP documentation](https://shap.readthedocs.io/)

---

## Acknowledgements

Thank you to Challenge Advisor **Parth Rana** and AI Studio Coach **Darshan Ugale** for their guidance, and to Break Through Tech AI Studio.
