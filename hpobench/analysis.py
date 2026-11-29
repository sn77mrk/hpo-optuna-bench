"""Statistics for comparing optimisers: curves, bootstrap intervals, Pareto fronts and hypervolume."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def best_so_far(values) -> np.ndarray:
    """Running minimum; NaN entries (pruned or failed trials) never improve the best. inf until the first valid value."""
    v = np.asarray(values, dtype=float)
    v = np.where(np.isnan(v), np.inf, v)
    return np.minimum.accumulate(v)


def curve_matrix(frames: list[pd.DataFrame], n_trials: int) -> np.ndarray:
    """(n_studies, n_trials) matrix of best-so-far values; studies with fewer trials are padded with their final best."""
    out = np.full((len(frames), n_trials), np.nan)
    for i, df in enumerate(frames):
        b = best_so_far(df["loss"].values)[:n_trials]
        out[i, :len(b)] = b
        out[i, len(b):] = b[-1]
    return out


def best_at_budget(df: pd.DataFrame, budget_steps: int) -> float:
    """Best validation loss among trials that finished within `budget_steps` cumulative training steps."""
    ok = df[df["cum_steps"] <= budget_steps]
    return float(ok["loss"].min()) if len(ok) and ok["loss"].notna().any() else float("nan")


def bootstrap_mean_ci(x, n_boot: int = 4000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def compare(a, b, n_boot: int = 4000, seed: int = 0) -> dict:
    """Unpaired comparison of two samples of final losses (lower is better): mean difference a - b, bootstrap CI, Mann-Whitney p."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    diffs = (rng.choice(a, (n_boot, len(a))).mean(axis=1) - rng.choice(b, (n_boot, len(b))).mean(axis=1))
    p = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue if len(a) > 1 and len(b) > 1 else float("nan")
    return {"diff": float(a.mean() - b.mean()), "lo": float(np.quantile(diffs, 0.025)), "hi": float(np.quantile(diffs, 0.975)), "p": float(p)}


def pareto_mask(points) -> np.ndarray:
    """True for points not dominated by any other (both objectives minimised). Duplicates are all kept."""
    p = np.asarray(points, dtype=float)
    n = len(p)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        dominated = np.all(p <= p[i], axis=1) & np.any(p < p[i], axis=1)
        if dominated.any():
            keep[i] = False
    return keep


def hypervolume_2d(points, ref) -> float:
    """Area dominated by the points and bounded by `ref` (both objectives minimised). Points outside `ref` are ignored."""
    p = np.asarray(points, dtype=float)
    p = p[np.all(p < np.asarray(ref), axis=1)]
    if len(p) == 0:
        return 0.0
    p = p[pareto_mask(p)]
    p = p[np.argsort(p[:, 0])]
    hv, prev_f2 = 0.0, ref[1]
    for f1, f2 in p:
        hv += (ref[0] - f1) * (prev_f2 - f2)
        prev_f2 = f2
    return float(hv)
