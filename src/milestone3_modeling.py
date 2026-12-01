"""Milestone 3 - Tasks #1-#6: splits, baselines, feature selection, tuning,
comparison, interpretability. Writes metrics/figures/models used by the notebooks.

Run:  .venv/bin/python src/milestone3_modeling.py
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFECV, mutual_info_classif
from sklearn.inspection import PartialDependenceDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, cross_validate
from sklearn.pipeline import Pipeline

import data_setup as ds

warnings.filterwarnings("ignore")

ROOT = ds.ROOT
FIG = ROOT / "figures" / "milestone3"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"
for p in (FIG, REPORTS, MODELS):
    p.mkdir(parents=True, exist_ok=True)

SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}


def cached_fit(name: str, search, X, y):
    """Fit a search once and reuse it on re-runs (the searches dominate runtime)."""
    path = MODELS / f"search_{name}.joblib"
    if path.exists():
        return joblib.load(path)
    search.fit(X, y)
    joblib.dump(search, path)
    return search


def metrics_at(y_true, y_pred, y_prob) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "avg_precision": average_precision_score(y_true, y_prob),
    }


def evaluate(name, pipe, Xtr, ytr, Xev, yev, cv_scores=True) -> dict:
    t0 = time.time()
    pipe.fit(Xtr, ytr)
    fit_s = time.time() - t0
    prob = pipe.predict_proba(Xev)[:, 1]
    row = {"model": name, **metrics_at(yev, (prob >= 0.5).astype(int), prob), "fit_seconds": fit_s}
    if cv_scores:
        cvres = cross_validate(pipe, Xtr, ytr, cv=ds.cv(), scoring=SCORING, n_jobs=-1)
        for k in SCORING:
            row[f"cv_{k}"] = float(np.mean(cvres[f"test_{k}"]))
            row[f"cv_{k}_std"] = float(np.std(cvres[f"test_{k}"]))
    return row


def main() -> None:
    out: dict = {}

    # ---------------- Task #1: splits & validation setup --------------------
    train, val, test, numeric, categorical = ds.prepare("stratified")
    t_train, t_val, t_test, _, _ = ds.prepare("time")
    features = numeric + categorical
    Xtr, ytr = train[features], train[ds.TARGET]
    Xva, yva = val[features], val[ds.TARGET]
    Xte, yte = test[features], test[ds.TARGET]

    out["task1_splits"] = {
        "stratified": {
            k: {"n": int(len(d)), "success_rate": float(d[ds.TARGET].mean())}
            for k, d in [("train", train), ("val", val), ("test", test)]
        },
        "time_based": {
            k: {
                "n": int(len(d)),
                "success_rate": float(d[ds.TARGET].mean()),
                "launch_from": str(d["launch_date"].min().date()),
                "launch_to": str(d["launch_date"].max().date()),
            }
            for k, d in [("train", t_train), ("val", t_val), ("test", t_test)]
        },
        "cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42) on the training split",
        "leakage_controls": {
            "dropped_leaky_features": ds.LEAKY,
            "scaler_and_encoder": "fit inside a Pipeline on training folds only",
            "rare_subcategory_map": "counted on train, replayed on val/test",
        },
        "class_balance_note": (
            f"success rate {train[ds.TARGET].mean():.3f} - close to balanced, so "
            "class_weight is tested but SMOTE is not required"
        ),
    }

    pre = ds.make_preprocessor(numeric, categorical)
    results: list[dict] = []

    # ---------------- Task #2: baselines ------------------------------------
    majority = Pipeline([("pre", pre), ("clf", DummyClassifier(strategy="most_frequent"))])
    logreg = Pipeline(
        [("pre", pre), ("clf", LogisticRegression(max_iter=2000, random_state=ds.RANDOM_STATE))]
    )
    results.append(evaluate("Majority class (baseline)", majority, Xtr, ytr, Xva, yva, cv_scores=False))
    results.append(evaluate("Logistic Regression (baseline)", logreg, Xtr, ytr, Xva, yva))
    out["task2_baselines"] = results.copy()

    # ---------------- Task #3: feature selection & refinement ---------------
    # a) mutual information on numeric features
    mi = mutual_info_classif(Xtr[numeric], ytr, random_state=ds.RANDOM_STATE)
    mi_s = pd.Series(mi, index=numeric).sort_values(ascending=False)

    # b) L1 logistic regression coefficients (sparse selection)
    l1 = Pipeline(
        [
            ("pre", ds.make_preprocessor(numeric, categorical)),
            (
                "clf",
                LogisticRegression(
                    penalty="l1", C=0.1, solver="liblinear", max_iter=4000,
                    random_state=ds.RANDOM_STATE,
                ),
            ),
        ]
    )
    l1.fit(Xtr, ytr)
    names = l1.named_steps["pre"].get_feature_names_out()
    coefs = pd.Series(l1.named_steps["clf"].coef_[0], index=names)
    l1_zeroed = sorted(coefs[coefs.abs() < 1e-8].index.tolist())

    # c) RFECV on numeric features with a small forest
    rfe = RFECV(
        RandomForestClassifier(n_estimators=120, max_depth=14, random_state=ds.RANDOM_STATE, n_jobs=-1),
        step=3,
        cv=ds.cv(),
        scoring="roc_auc",
        n_jobs=-1,
        min_features_to_select=5,
    )
    rfe = cached_fit("rfecv", rfe, Xtr[numeric], ytr)
    rfe_keep = [f for f, k in zip(numeric, rfe.support_) if k]

    # d) do the engineered extras actually help? compare with / without
    base_numeric = [f for f in numeric if f not in ds.INTERACTION_FEATURES]
    ablations = {}
    for label, nums, cats, grp in [
        ("no_interactions_no_grouping", base_numeric, categorical, False),
        ("interactions_only", numeric, categorical, False),
        ("grouping_only", base_numeric, categorical, True),
        ("interactions_plus_grouping", numeric, categorical, True),
    ]:
        tr_a, va_a, _, num_a, cat_a = ds.prepare(
            "stratified", interactions=("interactions" in label), group_rare=grp
        )
        feats_a = nums + cats
        pipe_a = Pipeline(
            [
                ("pre", ds.make_preprocessor(nums, cats)),
                ("clf", LogisticRegression(max_iter=2000, random_state=ds.RANDOM_STATE)),
            ]
        )
        pipe_a.fit(tr_a[feats_a], tr_a[ds.TARGET])
        p = pipe_a.predict_proba(va_a[feats_a])[:, 1]
        ablations[label] = {
            "val_roc_auc": float(roc_auc_score(va_a[ds.TARGET], p)),
            "val_f1": float(f1_score(va_a[ds.TARGET], (p >= 0.5).astype(int))),
            "n_numeric": len(nums),
        }

    out["task3_feature_selection"] = {
        "mutual_information": mi_s.round(4).to_dict(),
        "l1_zeroed_features": l1_zeroed,
        "rfecv_selected_numeric": rfe_keep,
        "rfecv_n_selected": int(rfe.n_features_),
        "ablations_logreg_validation": ablations,
        "removed_as_leaking": ds.LEAKY,
    }
    mi_s.sort_values().plot.barh(figsize=(8, 7), color="#4C72B0")
    plt.title("Mutual information with success (training split)")
    plt.tight_layout(); plt.savefig(FIG / "m3_mutual_information.png", dpi=140); plt.close()

    # ---------------- Task #4: advanced models & tuning ---------------------
    rf_search = RandomizedSearchCV(
        Pipeline([("pre", pre), ("clf", RandomForestClassifier(random_state=ds.RANDOM_STATE, n_jobs=-1))]),
        {
            "clf__n_estimators": [200, 350],
            "clf__max_depth": [12, 20, None],
            "clf__min_samples_leaf": [1, 2, 5, 10],
            "clf__max_features": ["sqrt", 0.3, 0.5],
            "clf__class_weight": [None, "balanced"],
        },
        n_iter=8, cv=ds.cv(), scoring="roc_auc", random_state=ds.RANDOM_STATE, n_jobs=-1,
    )
    rf_search = cached_fit("rf", rf_search, Xtr, ytr)

    from xgboost import XGBClassifier
    xgb_search = RandomizedSearchCV(
        Pipeline([("pre", pre), ("clf", XGBClassifier(
            random_state=ds.RANDOM_STATE, eval_metric="logloss", tree_method="hist", n_jobs=-1))]),
        {
            "clf__n_estimators": [300, 600],
            "clf__max_depth": [3, 5, 7],
            "clf__learning_rate": [0.03, 0.05, 0.1],
            "clf__subsample": [0.7, 0.85, 1.0],
            "clf__colsample_bytree": [0.6, 0.8, 1.0],
            "clf__min_child_weight": [1, 5, 10],
            "clf__reg_lambda": [1.0, 5.0],
        },
        n_iter=12, cv=ds.cv(), scoring="roc_auc", random_state=ds.RANDOM_STATE, n_jobs=-1,
    )
    xgb_search = cached_fit("xgb", xgb_search, Xtr, ytr)

    from lightgbm import LGBMClassifier
    lgb_search = RandomizedSearchCV(
        Pipeline([("pre", pre), ("clf", LGBMClassifier(
            random_state=ds.RANDOM_STATE, n_jobs=-1, verbose=-1))]),
        {
            "clf__n_estimators": [300, 600],
            "clf__num_leaves": [15, 31, 63],
            "clf__learning_rate": [0.03, 0.05, 0.1],
            "clf__min_child_samples": [10, 20, 50],
            "clf__subsample": [0.7, 0.9, 1.0],
            "clf__colsample_bytree": [0.6, 0.8, 1.0],
        },
        n_iter=12, cv=ds.cv(), scoring="roc_auc", random_state=ds.RANDOM_STATE, n_jobs=-1,
    )
    lgb_search = cached_fit("lgb", lgb_search, Xtr, ytr)

    tuned = {
        "Random Forest (tuned)": rf_search,
        "XGBoost (tuned)": xgb_search,
        "LightGBM (tuned)": lgb_search,
    }
    out["task4_tuning"] = {
        name: {"best_params": {k: str(v) for k, v in s.best_params_.items()},
               "best_cv_roc_auc": float(s.best_score_)}
        for name, s in tuned.items()
    }
    for name, s in tuned.items():
        results.append(evaluate(name, s.best_estimator_, Xtr, ytr, Xva, yva))

    # ---------------- Task #5: comparison & held-out test -------------------
    table = pd.DataFrame(results)
    table.to_csv(REPORTS / "m3_model_comparison.csv", index=False)

    best_name = table.sort_values("cv_roc_auc", ascending=False).iloc[0]["model"]
    # clone first: refitting the search's own estimator in place would leave the
    # ROC/PR curves below drawn with a model that had already seen the validation rows
    best_pipe = clone(
        tuned[best_name].best_estimator_ if best_name in tuned
        else {"Logistic Regression (baseline)": logreg, "Majority class (baseline)": majority}[best_name]
    )

    # refit the winner on train + validation, then touch the test set once
    Xfull = pd.concat([Xtr, Xva]); yfull = pd.concat([ytr, yva])
    best_pipe.fit(Xfull, yfull)
    prob_te = best_pipe.predict_proba(Xte)[:, 1]
    test_metrics = metrics_at(yte, (prob_te >= 0.5).astype(int), prob_te)

    # same winner, re-trained on the chronological split (generalisation check)
    time_feats = features
    t_pipe = clone(best_pipe)
    t_pipe.fit(pd.concat([t_train, t_val])[time_feats], pd.concat([t_train, t_val])[ds.TARGET])
    t_prob = t_pipe.predict_proba(t_test[time_feats])[:, 1]
    time_metrics = metrics_at(t_test[ds.TARGET], (t_prob >= 0.5).astype(int), t_prob)

    out["task5_comparison"] = {
        "validation_table": table.to_dict(orient="records"),
        "selected_model": best_name,
        "selection_rationale": (
            "highest cross-validated ROC-AUC on the training split; gradient boosting "
            "also fits in seconds, so there is no practical cost over the simpler models"
        ),
        "held_out_test": test_metrics,
        "time_split_test": time_metrics,
    }

    plt.figure(figsize=(7, 6))
    for name, pipe in [("Logistic Regression", logreg)] + [(n, s.best_estimator_) for n, s in tuned.items()]:
        p = pipe.predict_proba(Xva)[:, 1]
        fpr, tpr, _ = roc_curve(yva, p)
        plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(yva, p):.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("ROC curves - validation split"); plt.legend()
    plt.tight_layout(); plt.savefig(FIG / "m3_roc_curves.png", dpi=140); plt.close()

    plt.figure(figsize=(7, 6))
    for name, pipe in [("Logistic Regression", logreg)] + [(n, s.best_estimator_) for n, s in tuned.items()]:
        p = pipe.predict_proba(Xva)[:, 1]
        prec, rec, _ = precision_recall_curve(yva, p)
        plt.plot(rec, prec, label=f"{name} (AP={average_precision_score(yva, p):.3f})")
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title("Precision-Recall curves - validation split"); plt.legend()
    plt.tight_layout(); plt.savefig(FIG / "m3_pr_curves.png", dpi=140); plt.close()

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        yte, (prob_te >= 0.5).astype(int), display_labels=["failed", "successful"],
        cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"{best_name} - held-out test set")
    plt.tight_layout(); plt.savefig(FIG / "m3_confusion_matrix_test.png", dpi=140); plt.close()

    joblib.dump(
        {"pipeline": best_pipe, "features": features, "numeric": numeric,
         "categorical": categorical, "model_name": best_name},
        MODELS / "final_model.joblib",
    )

    # ---------------- Task #6: interpretability -----------------------------
    pre_fitted = best_pipe.named_steps["pre"]
    feat_names = list(pre_fitted.get_feature_names_out())
    clf = best_pipe.named_steps["clf"]
    imp = pd.Series(getattr(clf, "feature_importances_", np.zeros(len(feat_names))), index=feat_names)
    imp.sort_values(ascending=False).head(25).to_csv(REPORTS / "m3_feature_importance.csv")
    imp.sort_values(ascending=False).head(20).sort_values().plot.barh(figsize=(8, 8), color="#55A868")
    plt.title(f"{best_name} - top 20 feature importances")
    plt.tight_layout(); plt.savefig(FIG / "m3_feature_importance.png", dpi=140); plt.close()

    import shap
    Xs = pre_fitted.transform(Xte.sample(min(3000, len(Xte)), random_state=ds.RANDOM_STATE))
    Xs = pd.DataFrame(Xs, columns=feat_names)
    explainer = shap.TreeExplainer(clf)
    sv = explainer(Xs)
    shap.summary_plot(sv, Xs, show=False, max_display=20)
    plt.tight_layout(); plt.savefig(FIG / "m3_shap_summary.png", dpi=140, bbox_inches="tight"); plt.close()
    shap.plots.bar(sv, show=False, max_display=20)
    plt.tight_layout(); plt.savefig(FIG / "m3_shap_bar.png", dpi=140, bbox_inches="tight"); plt.close()

    # one single-campaign explanation (waterfall)
    shap.plots.waterfall(sv[0], show=False, max_display=14)
    plt.tight_layout(); plt.savefig(FIG / "m3_shap_waterfall_example.png", dpi=140, bbox_inches="tight")
    plt.close()

    mean_abs = pd.Series(np.abs(sv.values).mean(axis=0), index=feat_names).sort_values(ascending=False)
    mean_abs.head(25).to_csv(REPORTS / "m3_shap_mean_abs.csv")

    pdp_feats = ["goal_log", "duration_days", "n_reward_tiers", "reward_min"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    Xte_pdp = Xte.copy()
    for c in numeric:
        Xte_pdp[c] = Xte_pdp[c].astype(float)
    PartialDependenceDisplay.from_estimator(
        best_pipe, Xte_pdp, pdp_feats, ax=axes.ravel()[: len(pdp_feats)], grid_resolution=30)
    plt.suptitle(f"Partial dependence - {best_name}")
    plt.tight_layout(); plt.savefig(FIG / "m3_partial_dependence.png", dpi=140); plt.close()

    # direction sanity check against Milestone 2 EDA
    checks = {}
    for f, expected in [("goal_log", "negative"), ("backers_needed_at_mean_reward", "negative"),
                        ("n_reward_tiers", "positive"), ("duration_days", "negative")]:
        name = f if f in feat_names else next(n for n in feat_names if n.endswith(f))
        col = Xs[name]
        s = sv.values[:, feat_names.index(name)]
        corr = float(np.corrcoef(col, s)[0, 1])
        checks[f] = {
            "expected_direction": expected,
            "corr_feature_value_vs_shap": round(corr, 3),
            "matches_eda": (corr < 0) if expected == "negative" else (corr > 0),
        }
    out["task6_interpretability"] = {
        "top_importances": imp.sort_values(ascending=False).head(15).round(4).to_dict(),
        "top_shap_mean_abs": mean_abs.head(15).round(4).to_dict(),
        "eda_direction_checks": checks,
    }

    joblib.dump(
        {"pipeline": best_pipe, "features": features, "numeric": numeric,
         "categorical": categorical, "model_name": best_name},
        MODELS / "final_model.joblib",
    )
    (REPORTS / "m3_results.json").write_text(json.dumps(out, indent=2, default=str))
    print("best model:", best_name)
    print("test metrics:", json.dumps(test_metrics, indent=2))


if __name__ == "__main__":
    main()
