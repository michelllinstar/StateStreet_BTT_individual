"""Milestone 3 Task #1 - data loading, feature policy, and split/validation setup.

Everything downstream imports from here so that the exact same feature policy and
splits are used by the modeling notebook, the recommender, and the prototype app.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CLEAN_CSV = ROOT / "data" / "processed" / "kickstarter_us_clean.csv"
TARGET = "success"
RANDOM_STATE = 42

# --- Feature policy (Milestone 3 Task #3 uses this as its starting point) -----
# Post-launch outcome information: knowing how many updates a creator posted (or
# how often) is only available *after* the campaign ran, so it leaks.
LEAKY = ["updates", "update_frequency"]
# `updates` and `update_frequency` are never part of the honest feature set. They are
# exposed only so that src/leakage_experiment.py can measure how much they inflate the
# score; see that script and the README's leakage section for the numbers.
LEAKY_NUMERIC = ["updates", "update_frequency"]
# Raw text / duplicate columns replaced by engineered versions in Milestone 1.
DROPPED = ["funded date", "deadline", "reward levels", "levels", "duration", "city"]

# Features a creator can actually change before launching (Milestone 4 Task #2).
ACTIONABLE_NUMERIC = [
    "goal_log",
    "duration_days",
    "n_reward_tiers",
    "reward_min",
    "reward_max",
    "reward_mean",
    "reward_median",
    "reward_spread",
    "goal_per_day",
    "backers_needed_at_mean_reward",
    "reward_min_to_goal",
    "launch_month",
    "launch_dow",
    "launch_quarter",
    "is_default_30d",
]
# Context the creator cannot (or should not) change.
FIXED_NUMERIC = ["launch_year"]
FIXED_CATEGORICAL = ["category", "subcategory", "state"]

NUMERIC_FEATURES = ACTIONABLE_NUMERIC + FIXED_NUMERIC
CATEGORICAL_FEATURES = FIXED_CATEGORICAL
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

RARE_SUBCATEGORY_MIN_COUNT = 150


def load_clean() -> pd.DataFrame:
    df = pd.read_csv(CLEAN_CSV, low_memory=False)
    df["launch_date"] = pd.to_datetime(df["launch_date"], utc=True, errors="coerce")
    df = df.dropna(subset=["launch_date", TARGET]).sort_values("launch_date").reset_index(drop=True)
    return df


def group_rare_subcategories(df: pd.DataFrame, counts: pd.Series | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Collapse thin subcategories into '<Category> - Other'.

    `counts` must come from the training split only; the same mapping is then
    replayed on validation/test so no test information is used.
    """
    df = df.copy()
    if counts is None:
        counts = df["subcategory"].value_counts()
    keep = set(counts[counts >= RARE_SUBCATEGORY_MIN_COUNT].index)
    df["subcategory"] = np.where(
        df["subcategory"].isin(keep), df["subcategory"], df["category"] + " - Other"
    )
    return df, counts


def add_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """Goal x Category style interactions tested in Task #3."""
    df = df.copy()
    cat_goal = df.groupby("category")["goal_log"].transform("median")
    sub_goal = df.groupby("subcategory")["goal_log"].transform("median")
    df["goal_vs_category_median"] = df["goal_log"] - cat_goal
    df["goal_vs_subcategory_median"] = df["goal_log"] - sub_goal
    df["goal_x_duration"] = df["goal_log"] * df["duration_days"]
    df["tiers_per_week"] = df["n_reward_tiers"] / (df["duration_days"] / 7).clip(lower=0.5)
    return df


INTERACTION_FEATURES = [
    "goal_vs_category_median",
    "goal_vs_subcategory_median",
    "goal_x_duration",
    "tiers_per_week",
]


def make_preprocessor(numeric: list[str], categorical: list[str], scale: bool = True) -> ColumnTransformer:
    num_steps = [("scale", StandardScaler())] if scale else [("passthrough", "passthrough")]
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps) if scale else "passthrough", numeric),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", min_frequency=30, sparse_output=False),
                categorical,
            ),
        ],
        remainder="drop",
    )


def stratified_splits(df: pd.DataFrame, test_size: float = 0.15, val_size: float = 0.15):
    """Stratified train/validation/test split that preserves the success rate."""
    y = df[TARGET]
    train_val, test = train_test_split(
        df, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )
    rel_val = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val,
        test_size=rel_val,
        stratify=train_val[TARGET],
        random_state=RANDOM_STATE,
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def time_splits(df: pd.DataFrame, val_frac: float = 0.15, test_frac: float = 0.15):
    """Chronological split by launch date: the model is tested on later campaigns."""
    df = df.sort_values("launch_date").reset_index(drop=True)
    n = len(df)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    n_train = n - n_val - n_test
    return (
        df.iloc[:n_train].reset_index(drop=True),
        df.iloc[n_train : n_train + n_val].reset_index(drop=True),
        df.iloc[n_train + n_val :].reset_index(drop=True),
    )


def cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def prepare(split_kind: str = "stratified", interactions: bool = True, group_rare: bool = True,
            include_leaky: bool = False):
    """Return (train, val, test, feature lists) with all fitting done on train only.

    `include_leaky=True` keeps the post-launch columns `updates` and
    `update_frequency` in the feature set. This is NOT a modeling option: those
    values do not exist before a campaign launches, so any score produced with them
    is not a pre-launch prediction. It exists purely so the size of the leak can be
    measured (src/leakage_experiment.py). Every reported result uses the default.
    """
    df = load_clean()
    drop = list(DROPPED) if include_leaky else LEAKY + DROPPED
    df = df.drop(columns=[c for c in drop if c in df.columns])
    splitter = stratified_splits if split_kind == "stratified" else time_splits
    train, val, test = splitter(df)

    if group_rare:
        train, counts = group_rare_subcategories(train)
        val, _ = group_rare_subcategories(val, counts)
        test, _ = group_rare_subcategories(test, counts)

    numeric = list(NUMERIC_FEATURES)
    if include_leaky:
        numeric = numeric + [c for c in LEAKY_NUMERIC if c in train.columns]
    if interactions:
        # medians are computed per split frame; they only use that frame's own rows,
        # so validation/test rows never see training targets (and vice versa).
        train, val, test = (add_interactions(x) for x in (train, val, test))
        numeric = numeric + INTERACTION_FEATURES
    return train, val, test, numeric, list(CATEGORICAL_FEATURES)
