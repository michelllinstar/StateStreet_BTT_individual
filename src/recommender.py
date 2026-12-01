"""Milestone 4 core engine - Tasks #1-#5.

Holds everything the notebook and the Streamlit prototype share:
  * risk thresholding / tiers            (Task #1)
  * actionable vs fixed feature policy   (Task #2)
  * peer benchmarking                    (Task #3)
  * what-if and counterfactual search    (Task #4)
  * plain-language ranked recommendations (Task #5)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from sklearn.neighbors import NearestNeighbors

import data_setup as ds

ROOT = ds.ROOT
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

# ----------------------------------------------------------------- Task #2 ---
# What a creator can change before launch, with realistic bounds.
ACTIONABLE_KNOBS: dict[str, dict] = {
    "goal": {"label": "Funding goal", "min": 500.0, "max": 1_000_000.0,
             "max_relative_drop": 0.6,  # never recommend cutting a goal by >60%
             "unit": "$"},
    "duration_days": {"label": "Campaign duration", "min": 1.0, "max": 60.0, "unit": "days"},
    "n_reward_tiers": {"label": "Number of reward tiers", "min": 1, "max": 20, "unit": "tiers"},
    "reward_min": {"label": "Cheapest reward price", "min": 1.0, "max": 100.0, "unit": "$"},
    "reward_max": {"label": "Most expensive reward price", "min": 10.0, "max": 10_000.0, "unit": "$"},
    "launch_month": {"label": "Launch month", "min": 1, "max": 12, "unit": "month"},
    "launch_dow": {"label": "Launch day of week", "min": 0, "max": 6, "unit": "weekday"},
}
# Context the creator cannot (or should not) change.
FIXED_FIELDS = ["category", "subcategory", "state", "launch_year"]

RISK_TIERS = [("High risk", 0.0), ("Medium risk", None), ("Low risk", None)]  # filled by thresholds


@dataclass
class CampaignSpec:
    """A campaign described in the terms a creator actually controls."""
    category: str
    subcategory: str
    state: str
    goal: float
    duration_days: float
    n_reward_tiers: int
    reward_min: float
    reward_max: float
    launch_year: int = 2012
    launch_month: int = 6
    launch_dow: int = 1
    reward_prices: list[float] | None = field(default=None)

    def copy_with(self, **kw) -> "CampaignSpec":
        d = {**self.__dict__, **kw}
        return CampaignSpec(**d)


def _reward_ladder(spec: CampaignSpec) -> np.ndarray:
    """Reward prices: use the real ladder when known, else a log-spaced stand-in."""
    if spec.reward_prices:
        return np.asarray(sorted(spec.reward_prices), dtype=float)
    n = max(int(spec.n_reward_tiers), 1)
    lo, hi = max(spec.reward_min, 1.0), max(spec.reward_max, spec.reward_min + 1.0)
    return np.geomspace(lo, hi, n) if n > 1 else np.array([lo])


@lru_cache(maxsize=1)
def load_model():
    bundle = joblib.load(MODELS / "final_model.joblib")
    return bundle


@lru_cache(maxsize=1)
def reference_data() -> pd.DataFrame:
    """Training-split campaigns used for peer benchmarking and medians."""
    train, _, _, _, _ = ds.prepare("stratified")
    return train


@lru_cache(maxsize=1)
def _goal_medians():
    tr = reference_data()
    return (
        tr.groupby("category")["goal_log"].median().to_dict(),
        tr.groupby("subcategory")["goal_log"].median().to_dict(),
        float(tr["goal_log"].median()),
    )


def spec_to_row(spec: CampaignSpec) -> pd.DataFrame:
    """Rebuild every engineered feature from the knobs, so a what-if change
    propagates the same way it would have at data-prep time."""
    cat_med, sub_med, overall = _goal_medians()
    prices = _reward_ladder(spec)
    goal = float(max(spec.goal, 1.0))
    dur = float(np.clip(spec.duration_days, 0.1, 365))
    row = {
        "category": spec.category,
        "subcategory": spec.subcategory,
        "state": spec.state,
        "goal_log": float(np.log(goal)),
        "duration_days": dur,
        "n_reward_tiers": int(len(prices)),
        "reward_min": float(prices.min()),
        "reward_max": float(prices.max()),
        "reward_mean": float(prices.mean()),
        "reward_median": float(np.median(prices)),
        "reward_spread": float(prices.max() - prices.min()),
        "goal_per_day": goal / dur,
        "backers_needed_at_mean_reward": goal / max(prices.mean(), 1e-6),
        "reward_min_to_goal": float(prices.min()) / goal,
        "launch_year": int(spec.launch_year),
        "launch_month": int(spec.launch_month),
        "launch_dow": int(spec.launch_dow),
        "launch_quarter": int((int(spec.launch_month) - 1) // 3 + 1),
        "is_default_30d": int(abs(dur - 30.0) < 0.5),
    }
    row["goal_vs_category_median"] = row["goal_log"] - cat_med.get(spec.category, overall)
    row["goal_vs_subcategory_median"] = row["goal_log"] - sub_med.get(spec.subcategory, overall)
    row["goal_x_duration"] = row["goal_log"] * row["duration_days"]
    row["tiers_per_week"] = row["n_reward_tiers"] / max(dur / 7, 0.5)
    return pd.DataFrame([row])


def predict_proba(spec: CampaignSpec) -> float:
    b = load_model()
    return float(b["pipeline"].predict_proba(spec_to_row(spec)[b["features"]])[0, 1])


def predict_proba_frame(df: pd.DataFrame) -> np.ndarray:
    b = load_model()
    return b["pipeline"].predict_proba(df[b["features"]])[:, 1]


def row_to_spec(row: pd.Series) -> CampaignSpec:
    return CampaignSpec(
        category=row["category"], subcategory=row["subcategory"], state=row["state"],
        goal=float(np.exp(row["goal_log"])), duration_days=float(row["duration_days"]),
        n_reward_tiers=int(row["n_reward_tiers"]), reward_min=float(row["reward_min"]),
        reward_max=float(row["reward_max"]), launch_year=int(row["launch_year"]),
        launch_month=int(row["launch_month"]), launch_dow=int(row["launch_dow"]),
    )


# ----------------------------------------------------------------- Task #1 ---
def choose_risk_threshold(y_true, y_prob, min_precision: float = 0.80) -> dict:
    """Pick the at-risk cutoff from the PR curve of the *failure* problem.

    We flag campaigns whose predicted success probability is low, so the positive
    class for thresholding is "campaign fails". We take the highest success-probability
    cutoff whose failure-precision still clears `min_precision`, which keeps false
    alarms (healthy campaigns told they are at risk) under control.
    """
    y_fail = 1 - np.asarray(y_true)
    fail_score = 1 - np.asarray(y_prob)
    prec, rec, thr = precision_recall_curve(y_fail, fail_score)
    ok = np.where(prec[:-1] >= min_precision)[0]
    if len(ok) == 0:
        idx = int(np.argmax(prec[:-1]))
    else:
        idx = int(ok[np.argmax(rec[:-1][ok])])  # most coverage among precise enough cutoffs
    cutoff = float(1 - thr[idx])
    f1 = 2 * prec[idx] * rec[idx] / max(prec[idx] + rec[idx], 1e-9)
    return {
        "success_prob_cutoff": round(cutoff, 4),
        "flagged_precision": float(prec[idx]),
        "flagged_recall": float(rec[idx]),
        "flagged_f1": float(f1),
        "min_precision_target": min_precision,
    }


def risk_tier(prob: float, high: float, medium: float = 0.60) -> str:
    if prob < high:
        return "High risk"
    if prob < medium:
        return "Medium risk"
    return "Low risk"


# ----------------------------------------------------------------- Task #3 ---
PEER_FEATURES = ["goal_log", "duration_days", "n_reward_tiers", "reward_min", "reward_max"]


def peer_benchmark(spec: CampaignSpec, k: int = 50) -> dict:
    """Compare the campaign against successful peers in its own niche."""
    ref = reference_data()
    pool = ref[(ref["subcategory"] == spec.subcategory) & (ref[ds.TARGET] == 1)]
    level = "subcategory"
    if len(pool) < 30:
        pool = ref[(ref["category"] == spec.category) & (ref[ds.TARGET] == 1)]
        level = "category"
    if len(pool) < 10:
        pool = ref[ref[ds.TARGET] == 1]
        level = "all campaigns"

    mine = spec_to_row(spec)
    mu = pool[PEER_FEATURES].mean()
    sd = pool[PEER_FEATURES].std().replace(0, 1)
    nn = NearestNeighbors(n_neighbors=min(k, len(pool))).fit((pool[PEER_FEATURES] - mu) / sd)
    dist, idx = nn.kneighbors((mine[PEER_FEATURES] - mu) / sd)
    neigh = pool.iloc[idx[0]]

    def summary(frame: pd.DataFrame) -> dict:
        return {
            "n": int(len(frame)),
            "goal_median": float(np.exp(frame["goal_log"].median())),
            "goal_mean": float(np.exp(frame["goal_log"].mean())),
            "duration_median": float(frame["duration_days"].median()),
            "n_reward_tiers_median": float(frame["n_reward_tiers"].median()),
            "reward_min_median": float(frame["reward_min"].median()),
            "reward_max_median": float(frame["reward_max"].median()),
        }

    base_rate = float(ref[ref["subcategory"] == spec.subcategory][ds.TARGET].mean()) if level == "subcategory" else float(ref[ref["category"] == spec.category][ds.TARGET].mean())
    return {
        "peer_level": level,
        "successful_peers_all": summary(pool),
        "successful_peers_nearest": summary(neigh),
        "niche_success_rate": base_rate,
        "yours": {
            "goal": float(np.exp(mine.at[0, "goal_log"])),
            "duration_days": float(mine.at[0, "duration_days"]),
            "n_reward_tiers": int(mine.at[0, "n_reward_tiers"]),
            "reward_min": float(mine.at[0, "reward_min"]),
            "reward_max": float(mine.at[0, "reward_max"]),
        },
        "neighbor_rows": neigh,
    }


def peer_sentences(spec: CampaignSpec, bench: dict) -> list[str]:
    p = bench["successful_peers_nearest"]; y = bench["yours"]
    out = [
        f"Successful {spec.subcategory} campaigns most similar to yours average a "
        f"${p['goal_median']:,.0f} goal over {p['duration_median']:.0f} days with "
        f"{p['n_reward_tiers_median']:.0f} reward tiers; yours is ${y['goal']:,.0f} "
        f"over {y['duration_days']:.0f} days with {y['n_reward_tiers']} tiers."
    ]
    if y["goal"] > 1.5 * p["goal_median"]:
        out.append(f"Your goal is {y['goal'] / p['goal_median']:.1f}x the successful-peer median.")
    if y["duration_days"] > p["duration_median"] + 10:
        out.append(
            f"Your campaign runs {y['duration_days'] - p['duration_median']:.0f} days longer "
            "than comparable successful campaigns.")
    if y["n_reward_tiers"] < p["n_reward_tiers_median"] - 1:
        out.append(
            f"Successful peers offer about {p['n_reward_tiers_median']:.0f} reward tiers; you offer "
            f"{y['n_reward_tiers']}.")
    return out


# ----------------------------------------------------------------- Task #4 ---
def _bounded(knob: str, value: float, spec: CampaignSpec) -> bool:
    cfg = ACTIONABLE_KNOBS[knob]
    if not (cfg["min"] <= value <= cfg["max"]):
        return False
    if knob == "goal" and value < getattr(spec, "goal") * (1 - cfg["max_relative_drop"]):
        return False
    if knob == "reward_min" and value >= spec.reward_max:
        return False
    if knob == "reward_max" and value <= spec.reward_min:
        return False
    return True


def what_if_curve(spec: CampaignSpec, knob: str, values=None) -> pd.DataFrame:
    """One-knob-at-a-time sensitivity curve."""
    if values is None:
        cfg = ACTIONABLE_KNOBS[knob]
        cur = getattr(spec, knob)
        if knob == "goal":
            values = np.unique(np.round(np.geomspace(max(cfg["min"], cur * 0.4), min(cfg["max"], cur * 2.5), 18)))
        elif knob in ("n_reward_tiers", "launch_month", "launch_dow"):
            values = np.arange(cfg["min"], cfg["max"] + 1)
        else:
            values = np.linspace(cfg["min"], cfg["max"], 25)
    rows = []
    for v in values:
        s = spec.copy_with(**{knob: float(v) if knob not in ("n_reward_tiers", "launch_month", "launch_dow") else int(v)})
        if knob == "n_reward_tiers":
            s.reward_prices = None
        rows.append({knob: v, "success_prob": predict_proba(s)})
    return pd.DataFrame(rows)


def _candidate_changes(spec: CampaignSpec, bench: dict | None = None) -> list[tuple[str, float, str]]:
    """Discrete, realistic single changes to search over."""
    cands: list[tuple[str, float, str]] = []
    g = spec.goal
    for frac in (0.9, 0.8, 0.7, 0.6, 0.5, 0.4):
        cands.append(("goal", round(g * frac, -2) or g * frac, f"lower the goal to ${g * frac:,.0f}"))
    for d in (15, 20, 25, 30, 35, 40, 45, 60):
        if abs(d - spec.duration_days) >= 2:
            cands.append(("duration_days", float(d), f"set the duration to {d} days"))
    for n in range(1, 16):
        if n != spec.n_reward_tiers:
            cands.append(("n_reward_tiers", n, f"offer {n} reward tiers"))
    for r in (1, 5, 10, 15, 20, 25, 50):
        if abs(r - spec.reward_min) >= 1:
            cands.append(("reward_min", float(r), f"price the cheapest reward at ${r:.0f}"))
    for r in (100, 250, 500, 1000, 2500, 5000):
        if abs(r - spec.reward_max) >= 10:
            cands.append(("reward_max", float(r), f"cap the top reward at ${r:,.0f}"))
    for m in range(1, 13):
        if m != spec.launch_month:
            cands.append(("launch_month", m, f"launch in month {m}"))
    for d in range(7):
        if d != spec.launch_dow:
            cands.append(("launch_dow", d, f"launch on weekday {d} (0=Mon)"))
    if bench:
        p = bench["successful_peers_nearest"]
        cands += [
            ("goal", max(p["goal_median"], spec.goal * 0.4), f"match the successful-peer goal of ${p['goal_median']:,.0f}"),
            ("duration_days", p["duration_median"], f"match the successful-peer duration of {p['duration_median']:.0f} days"),
            ("n_reward_tiers", int(p["n_reward_tiers_median"]), f"match the successful-peer {p['n_reward_tiers_median']:.0f} reward tiers"),
        ]
    return [(k, v, t) for k, v, t in cands if _bounded(k, v, spec)]


def _apply(spec: CampaignSpec, knob: str, value: float) -> CampaignSpec:
    kw = {knob: int(value) if knob in ("n_reward_tiers", "launch_month", "launch_dow") else float(value)}
    s = spec.copy_with(**kw)
    s.reward_prices = None  # the ladder is re-derived from the new knobs
    return s


def single_change_effects(spec: CampaignSpec, bench: dict | None = None) -> pd.DataFrame:
    base = predict_proba(spec)
    rows = []
    for knob, value, text in _candidate_changes(spec, bench):
        p = predict_proba(_apply(spec, knob, value))
        rows.append({"feature": knob, "new_value": value, "change": text,
                     "success_prob": p, "gain": p - base})
    return (pd.DataFrame(rows).sort_values("gain", ascending=False).reset_index(drop=True))


def counterfactual_search(spec: CampaignSpec, target: float, bench: dict | None = None,
                          max_changes: int = 3, beam: int = 4) -> dict:
    """Smallest set of realistic changes that lifts the campaign past `target`.

    A beam search over the discrete candidate grid - the same job DiCE does, but
    with the bounds from Task #2 enforced directly so no suggestion is unrealistic.
    """
    base = predict_proba(spec)
    frontier = [([], spec, base)]
    best = None
    for depth in range(max_changes):
        scored = []
        for changes, s, _ in frontier:
            used = {c["feature"] for c in changes}
            for knob, value, text in _candidate_changes(s, bench):
                if knob in used:
                    continue
                ns = _apply(s, knob, value)
                p = predict_proba(ns)
                scored.append((changes + [{"feature": knob, "new_value": value,
                                           "description": text}], ns, p))
        if not scored:
            break
        scored.sort(key=lambda t: -t[2])
        hit = [t for t in scored if t[2] >= target]
        if hit:
            changes, s, p = hit[0]
            best = {"n_changes": len(changes), "changes": changes,
                    "base_prob": base, "new_prob": p, "reached_target": True}
            break
        frontier = scored[:beam]
    if best is None and frontier:
        changes, s, p = max(frontier, key=lambda t: t[2])
        best = {"n_changes": len(changes), "changes": changes, "base_prob": base,
                "new_prob": p, "reached_target": False}
    return best or {"n_changes": 0, "changes": [], "base_prob": base,
                    "new_prob": base, "reached_target": base >= target}


# ----------------------------------------------------------------- Task #5 ---
def shap_reasons(spec: CampaignSpec, top: int = 4) -> list[str]:
    """Why this campaign looks risky, from SHAP on the final model."""
    import shap
    b = load_model()
    pre = b["pipeline"].named_steps["pre"]
    clf = b["pipeline"].named_steps["clf"]
    names = list(pre.get_feature_names_out())
    X = pd.DataFrame(pre.transform(spec_to_row(spec)[b["features"]]), columns=names)
    sv = shap.TreeExplainer(clf)(X)
    s = pd.Series(sv.values[0], index=names).sort_values()
    out = []
    for name, val in s.head(top).items():
        out.append(f"{name} pushes the prediction down (SHAP {val:+.3f})")
    return out


def recommend(spec: CampaignSpec, risk_cutoff: float, target: float | None = None,
              with_shap: bool = True) -> dict:
    base = predict_proba(spec)
    bench = peer_benchmark(spec)
    tier = risk_tier(base, risk_cutoff)
    target = target if target is not None else min(0.75, max(risk_cutoff + 0.15, 0.55))

    effects = single_change_effects(spec, bench)
    # one recommendation per knob, best value for that knob, ranked by gain
    ranked = (effects[effects["gain"] > 0.005]
              .sort_values("gain", ascending=False)
              .drop_duplicates("feature")
              .head(5))
    recs = [
        {
            "rank": i + 1,
            "feature": r.feature,
            "label": ACTIONABLE_KNOBS[r.feature]["label"],
            "action": r.change.capitalize(),
            "predicted_success_after": round(float(r.success_prob), 4),
            "gain_pp": round(float(r.gain) * 100, 1),
            "text": (f"{r.change.capitalize()} - predicted success rises from "
                     f"{base:.0%} to {r.success_prob:.0%} "
                     f"(+{r.gain * 100:.1f} percentage points)."),
        }
        for i, r in enumerate(ranked.itertuples())
    ]
    cf = counterfactual_search(spec, target, bench)
    return {
        "base_success_prob": base,
        "risk_tier": tier,
        "at_risk": base < risk_cutoff,
        "risk_cutoff": risk_cutoff,
        "target_prob": target,
        "peer_comparison": peer_sentences(spec, bench),
        "peer_stats": {k: v for k, v in bench.items() if k != "neighbor_rows"},
        "recommendations": recs,
        "counterfactual": cf,
        "why_risky": shap_reasons(spec) if with_shap else [],
    }


def plain_language_report(spec: CampaignSpec, rec: dict) -> str:
    lines = [
        f"Campaign: {spec.category} / {spec.subcategory} in {spec.state}",
        f"  ${spec.goal:,.0f} goal, {spec.duration_days:.0f} days, "
        f"{spec.n_reward_tiers} reward tiers (${spec.reward_min:,.0f}-${spec.reward_max:,.0f})",
        f"Predicted success: {rec['base_success_prob']:.1%}  ->  {rec['risk_tier']}"
        f" (at-risk below {rec['risk_cutoff']:.0%})",
        "",
        "How you compare with successful peers:",
    ]
    lines += [f"  - {s}" for s in rec["peer_comparison"]]
    lines += ["", "Ranked recommendations (biggest gain first):"]
    if rec["recommendations"]:
        lines += [f"  {r['rank']}. {r['text']}" for r in rec["recommendations"]]
    else:
        lines.append("  - No single change moves the prediction much; the campaign already looks healthy.")
    cf = rec["counterfactual"]
    lines += ["", f"Smallest combination found ({cf['n_changes']} change(s)), "
                  f"{cf['base_prob']:.0%} -> {cf['new_prob']:.0%}"
                  f"{'' if cf['reached_target'] else ' (target not reached)'}:"]
    lines += [f"  - {c['description'].capitalize()}" for c in cf["changes"]]
    if rec["why_risky"]:
        lines += ["", "Model drivers for this campaign (SHAP):"]
        lines += [f"  - {s}" for s in rec["why_risky"]]
    lines += ["", "Note: the model learns correlation, not causation. Following a recommendation",
              "raises the predicted probability; it does not guarantee a funded campaign."]
    return "\n".join(lines)
