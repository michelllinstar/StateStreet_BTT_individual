"""Quantify the post-launch leakage: how much do `updates` / `update_frequency` inflate the score?

This is a diagnostic, not a model. `updates` is the number of posts a creator made
*during* the campaign and `update_frequency` is derived from it, so neither exists at
the moment a creator is deciding how to configure a launch. A model using them cannot
be deployed for pre-launch advice; it can only tell us how much of the original ~80%
benchmark was leakage rather than signal.

Trains the selected Milestone 3 XGBoost configuration four ways:

  1. honest            - launch-time features only (the reported model)
  2. + updates         - adds the raw post-launch update count
  3. + update_frequency- adds the derived rate
  4. + both            - the feature set the original benchmark effectively had

Run:  PYTHONPATH=src python src/leakage_experiment.py
Writes reports/leakage_experiment.csv, figures/milestone3/m3_leakage_auc.png, and
models/final_model_leaky.joblib (the "+ both" model, used by the comparison app).
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

import data_setup as ds

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGURES = ROOT / "figures"
MODELS = ROOT / "models"

# The configuration RandomizedSearchCV selected in Milestone 3, held fixed so the only
# thing varying between runs is the feature set.
BEST_PARAMS = dict(
    n_estimators=600, max_depth=5, learning_rate=0.03, subsample=0.85,
    colsample_bytree=0.6, min_child_weight=10, reg_lambda=5.0,
)

RUNS = [
    ("Launch-time only (reported)", []),
    ("+ updates", ["updates"]),
    ("+ update_frequency", ["update_frequency"]),
    ("+ both (original benchmark)", ["updates", "update_frequency"]),
]


def build(numeric, categorical):
    return Pipeline([
        ("pre", ds.make_preprocessor(numeric, categorical)),
        ("clf", XGBClassifier(random_state=ds.RANDOM_STATE, eval_metric="logloss",
                              tree_method="hist", n_jobs=-1, **BEST_PARAMS)),
    ])


def main() -> None:
    # One prepare() call with the leaky columns available; each run then selects which
    # of them to actually use, so the splits are identical across runs.
    train, val, test, numeric_all, categorical = ds.prepare(include_leaky=True)
    base_numeric = [c for c in numeric_all if c not in ds.LEAKY_NUMERIC]

    ytr, yva, yte = train[ds.TARGET], val[ds.TARGET], test[ds.TARGET]
    rows, curves = [], {}

    for label, extra in RUNS:
        numeric = base_numeric + extra
        cols = numeric + categorical
        pipe = build(numeric, categorical)

        cv_auc = cross_val_score(pipe, train[cols], ytr, cv=ds.cv(),
                                 scoring="roc_auc", n_jobs=-1).mean()
        pipe.fit(train[cols], ytr)
        va_auc = roc_auc_score(yva, pipe.predict_proba(val[cols])[:, 1])

        # refit on train+validation, score once on test, exactly as Milestone 3 did
        trval = pd.concat([train, val], ignore_index=True)
        final = build(numeric, categorical).fit(trval[cols], trval[ds.TARGET])
        prob = final.predict_proba(test[cols])[:, 1]
        pred = (prob >= 0.5).astype(int)

        rows.append({
            "features": label,
            "n_features": len(cols),
            "cv_roc_auc": round(cv_auc, 4),
            "val_roc_auc": round(va_auc, 4),
            "test_roc_auc": round(roc_auc_score(yte, prob), 4),
            "test_accuracy": round(accuracy_score(yte, pred), 4),
            "test_precision": round(precision_score(yte, pred), 4),
            "test_recall": round(recall_score(yte, pred), 4),
            "test_f1": round(f1_score(yte, pred), 4),
            "test_avg_precision": round(average_precision_score(yte, prob), 4),
        })
        curves[label] = roc_curve(yte, prob)

        if extra == ["updates", "update_frequency"]:
            # Saved so app/streamlit_app_with_updates.py can show the leaked model
            # side by side with the honest one. Same bundle shape as final_model.joblib.
            MODELS.mkdir(exist_ok=True)
            joblib.dump({"pipeline": final, "features": cols, "numeric": numeric,
                         "categorical": categorical,
                         "model_name": "XGBoost (tuned, WITH post-launch updates)",
                         "leaky": True, "leaky_columns": list(extra)},
                        MODELS / "final_model_leaky.joblib")
        print(f"{label:<30} cv {cv_auc:.4f}  val {va_auc:.4f}  test {rows[-1]['test_roc_auc']:.4f}")

    out = pd.DataFrame(rows)
    REPORTS.mkdir(exist_ok=True)
    out.to_csv(REPORTS / "leakage_experiment.csv", index=False)

    honest, leaked = out.iloc[0], out.iloc[-1]
    summary = {
        "honest_test_roc_auc": honest["test_roc_auc"],
        "leaked_test_roc_auc": leaked["test_roc_auc"],
        "roc_auc_inflation": round(leaked["test_roc_auc"] - honest["test_roc_auc"], 4),
        "honest_test_accuracy": honest["test_accuracy"],
        "leaked_test_accuracy": leaked["test_accuracy"],
        "accuracy_inflation": round(leaked["test_accuracy"] - honest["test_accuracy"], 4),
    }
    (REPORTS / "leakage_experiment.json").write_text(json.dumps(summary, indent=2))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for label, (fpr, tpr, _) in curves.items():
        auc = out.loc[out["features"] == label, "test_roc_auc"].iloc[0]
        ax1.plot(fpr, tpr, label=f"{label} (AUC {auc:.3f})",
                 lw=2.2 if label == RUNS[0][0] else 1.6,
                 ls="-" if label == RUNS[0][0] else "--")
    ax1.plot([0, 1], [0, 1], color="grey", lw=0.8, ls=":")
    ax1.set(xlabel="False positive rate", ylabel="True positive rate",
            title="Test ROC: the cost of leakage")
    ax1.legend(loc="lower right", fontsize=8)

    colors = ["#2b6cb0"] + ["#c05621"] * 3
    ax2.barh(out["features"], out["test_roc_auc"], color=colors)
    ax2.axvline(0.5, color="grey", ls=":", lw=0.8)
    for i, v in enumerate(out["test_roc_auc"]):
        ax2.text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=9)
    ax2.set(xlim=(0.5, 1.0), xlabel="Test ROC-AUC",
            title="Only the top bar is a pre-launch model")
    fig.tight_layout()
    (FIGURES / "milestone3").mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "milestone3" / "m3_leakage_auc.png", dpi=150)

    print(f"\nROC-AUC inflation from leakage: +{summary['roc_auc_inflation']:.4f}")
    print(f"Accuracy inflation from leakage: +{summary['accuracy_inflation']:.4f}")
    print("Wrote reports/leakage_experiment.{csv,json}, figures/milestone3/m3_leakage_auc.png,")
    print("      and models/final_model_leaky.joblib")


if __name__ == "__main__":
    main()
