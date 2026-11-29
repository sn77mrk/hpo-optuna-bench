#!/usr/bin/env python3
"""Run the four experiments and write results/REPORT.md with figures.

    python scripts/run_benchmark.py            # 3 tasks x 6 seeds x 30 trials
    python scripts/run_benchmark.py --quick    # 2 tasks x 2 seeds x 10 trials (smoke test)
    python scripts/run_benchmark.py --jobs 4   # number of worker processes (default: all cores)

B1  samplers      random / Sobol quasi-random / TPE (independent) / multivariate TPE, same trial budget
B2  pruning       TPE without pruning vs median pruner vs Hyperband, same budget of training steps
B3  multi-objective  validation log loss vs model size: random / TPE / NSGA-II, hypervolume
B4  importances   which hyperparameters mattered (fANOVA) in one TPE study per task
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import optuna  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from hpobench.analysis import (best_at_budget, bootstrap_mean_ci, compare, curve_matrix, hypervolume_2d,  # noqa: E402
                               pareto_mask)
from hpobench.objective import ITERS_PER_STEP, MAX_STEPS, SPACE, evaluate_on_test  # noqa: E402
from hpobench.study import MO_SAMPLERS, SAMPLERS, run_study  # noqa: E402
from hpobench.tasks import TASK_NAMES, load_task  # noqa: E402


def one_study(kind, task_name, sampler, pruner, seed, n_trials, max_steps):
    """Worker: one study, plus the test score of its best configuration (single-objective only)."""
    import warnings
    warnings.filterwarnings("ignore")
    with threadpool_limits(limits=1):
        task = load_task(task_name)
        df, study = run_study(task.train_view(), sampler, n_trials, seed, pruner=pruner, max_steps=max_steps,
                              multi_objective=(kind == "mo"))
        meta = dict(kind=kind, task=task_name, sampler=sampler, pruner=pruner or "none", seed=seed)
        summary = dict(meta)
        if kind == "mo":
            summary["n_classes"] = len(task.train_view().classes)
        elif kind == "importance":
            summary["importance"] = optuna.importance.get_param_importances(study)
        else:
            summary.update(best_val=study.best_value, n_trials=len(df), n_pruned=int((df.state == "PRUNED").sum()),
                           steps_used=int(df.steps.sum()), **evaluate_on_test(task, study.best_params))
        for k, v in meta.items():
            df[k] = v
        return summary, df


def md_table(df: pd.DataFrame, fmt="{:.4f}") -> str:
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    rows = ["| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |"
            for r in df.itertuples(index=False)]
    return head + "\n".join(rows)


def ci_str(x) -> str:
    m, lo, hi = bootstrap_mean_ci(x)
    return f"{m:.4f} [{lo:.4f}, {hi:.4f}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int)
    ap.add_argument("--trials", type=int)
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--out", default=str(ROOT / "results"))
    a = ap.parse_args()
    tasks = TASK_NAMES[:2] if a.quick else TASK_NAMES
    n_seeds = a.seeds or (2 if a.quick else 6)
    T = a.trials or (10 if a.quick else 30)
    seeds = list(range(n_seeds))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    budget = T * MAX_STEPS
    t_start = time.perf_counter()

    jobs = []
    for tk in tasks:
        for s in seeds:
            for sm in SAMPLERS:                                           # B1
                jobs.append(("sampler", tk, sm, None, s, T, None))
            for pr in ("median", "hyperband"):                            # B2 (the no-pruning arm is B1's TPE)
                jobs.append(("pruning", tk, "tpe", pr, s, 8 * T, budget))
            for sm in MO_SAMPLERS:                                        # B3
                jobs.append(("mo", tk, sm, None, s, T, None))
        jobs.append(("importance", tk, "tpe", None, 0, max(T, 40), None))  # B4
    print(f"{len(jobs)} studies, {n_seeds} seeds, {T} trials each (a trial = up to {MAX_STEPS} steps of {ITERS_PER_STEP} boosting iterations)", flush=True)
    results = Parallel(n_jobs=a.jobs, verbose=5)(delayed(one_study)(*j) for j in jobs)
    summ = pd.DataFrame([r[0] for r in results])
    trials = pd.concat([r[1] for r in results], ignore_index=True)
    trials.to_csv(out / "all_trials.csv", index=False)

    sing = summ[summ.kind.isin(["sampler", "pruning"])].copy()
    b1 = sing[sing.kind == "sampler"]
    sections = []

    # ---------------- B1
    rows, curves_fig = [], {}
    for tk in tasks:
        for sm in SAMPLERS:
            g = b1[(b1.task == tk) & (b1.sampler == sm)]
            rows.append({"task": tk, "sampler": sm, "best validation log loss (mean [95% CI])": ci_str(g.best_val),
                         "test log loss": f"{g.test_logloss.mean():.4f}", "test accuracy": f"{g.test_accuracy.mean():.4f}",
                         "test - validation": f"{(g.test_logloss - g.best_val).mean():+.4f}"})
    comp_rows = []
    for tk in tasks:
        base = b1[(b1.task == tk) & (b1.sampler == "random")].best_val.values
        for sm in SAMPLERS[1:]:
            c = compare(b1[(b1.task == tk) & (b1.sampler == sm)].best_val.values, base)
            comp_rows.append({"task": tk, "comparison": f"{sm} - random", "mean difference": c["diff"],
                              "95% CI": f"[{c['lo']:.4f}, {c['hi']:.4f}]", "Mann-Whitney p": f"{c['p']:.3f}"})
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.6 * len(tasks), 3.8), squeeze=False)
    for ax, tk in zip(axes[0], tasks):
        for sm in SAMPLERS:
            frames = [trials[(trials.kind == "sampler") & (trials.task == tk) & (trials.sampler == sm) & (trials.seed == s)] for s in seeds]
            m = curve_matrix(frames, T)
            mean, se = m.mean(axis=0), m.std(axis=0, ddof=1) / np.sqrt(len(seeds)) if len(seeds) > 1 else np.zeros(T)
            x = np.arange(1, T + 1)
            ax.plot(x, mean, label=sm)
            ax.fill_between(x, mean - se, mean + se, alpha=0.15)
        ax.set_title(tk)
        ax.set_xlabel("trial")
        ax.set_ylabel("best validation log loss so far")
    axes[0][0].legend()
    fig.tight_layout()
    fig.savefig(out / "b1_samplers.png", dpi=130)
    plt.close(fig)
    sections.append(("B1. Samplers", f"Same budget of {T} trials, {n_seeds} independent studies per cell (different seeds). "
                     f"TPE and multivariate TPE start with the same 10 random trials that random search draws for that seed, so they can only differ from it after trial 10.\n\n"
                     f"{md_table(pd.DataFrame(rows))}\n\nDifference in final best validation loss against random search (negative = better than random). "
                     f"With {n_seeds} studies per cell the intervals are wide; read them before reading the means.\n\n"
                     f"{md_table(pd.DataFrame(comp_rows), '{:+.4f}')}\n\n![curves](b1_samplers.png)"))

    # ---------------- B2
    rows = []
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.6 * len(tasks), 3.8), squeeze=False)
    grid = list(range(MAX_STEPS, budget + 1, MAX_STEPS))
    for ax, tk in zip(axes[0], tasks):
        for pr in ("none", "median", "hyperband"):
            sel = (trials.kind == ("sampler" if pr == "none" else "pruning")) & (trials.task == tk) & (trials.sampler == "tpe") & (trials.pruner == pr)
            frames = [trials[sel & (trials.seed == s)] for s in seeds]
            vals = np.array([[best_at_budget(f, b) for b in grid] for f in frames])
            ax.plot(grid, np.nanmean(vals, axis=0), label=pr)
            fin = [best_at_budget(f, budget) for f in frames]
            half = [best_at_budget(f, budget // 2) for f in frames]
            g = summ[(summ.task == tk) & (summ.sampler == "tpe") & (summ.pruner == pr) & (summ.kind == ("sampler" if pr == "none" else "pruning"))]
            rows.append({"task": tk, "pruner": pr, "trials started": f"{g.n_trials.mean():.1f}",
                         "trials pruned": f"{g.n_pruned.mean():.1f}",
                         f"best loss at {budget // 2} steps": f"{np.nanmean(half):.4f}", f"best loss at {budget} steps": f"{np.nanmean(fin):.4f}"})
        ax.set_title(tk)
        ax.set_xlabel("training steps spent")
        ax.set_ylabel("best validation log loss")
    axes[0][0].legend()
    fig.tight_layout()
    fig.savefig(out / "b2_pruning.png", dpi=130)
    plt.close(fig)
    sections.append(("B2. Pruning", f"All arms use TPE and the same budget of {budget} training steps ({T} full trials without pruning). "
                     f"A step is {ITERS_PER_STEP} boosting iterations; a pruned trial costs only the steps it ran. Mean over {n_seeds} studies.\n\n"
                     f"{md_table(pd.DataFrame(rows))}\n\n![pruning](b2_pruning.png)"))

    # ---------------- B3
    mo = trials[trials.kind == "mo"]
    rows = []
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.6 * len(tasks), 3.8), squeeze=False)
    max_leaves = MAX_STEPS * ITERS_PER_STEP * SPACE["max_leaf_nodes"][1] * 3
    for ax, tk in zip(axes[0], tasks):
        n_cls = int(summ[(summ.kind == "mo") & (summ.task == tk)].n_classes.iloc[0])
        ref = (float(np.log(n_cls)), float(np.log10(max_leaves)))
        for sm in MO_SAMPLERS:
            hvs, sizes = [], []
            for s in seeds:
                d = mo[(mo.task == tk) & (mo.sampler == sm) & (mo.seed == s)].dropna(subset=["loss", "leaves"])
                pts = np.c_[d.loss.values, np.log10(d.leaves.values)]
                hvs.append(hypervolume_2d(pts, ref))
                sizes.append(int(pareto_mask(pts).sum()))
                if s == seeds[0]:
                    front = d[pareto_mask(pts)].sort_values("leaves")
                    ax.scatter(d.leaves, d.loss, s=10, alpha=0.35)
                    ax.step(front.leaves, front.loss, where="post", label=sm)
            rows.append({"task": tk, "sampler": sm, "hypervolume (mean [95% CI])": ci_str(hvs), "front size": f"{np.mean(sizes):.1f}"})
        ax.set_xscale("log")
        ax.set_title(tk)
        ax.set_xlabel("leaves upper bound (size)")
        ax.set_ylabel("validation log loss")
    axes[0][0].legend()
    fig.tight_layout()
    fig.savefig(out / "b3_pareto.png", dpi=130)
    plt.close(fig)
    sections.append(("B3. Multi-objective: accuracy against model size",
                     f"Objectives: validation log loss and an upper bound on the number of leaves (n_steps x {ITERS_PER_STEP} x max_leaf_nodes x trees per iteration); "
                     f"the number of boosting steps is tunable here. Hypervolume is measured in (log loss, log10 leaves) against the reference point "
                     f"(log loss of a uniform guess, log10 of the largest possible size); larger is better. Figure shows seed {seeds[0]}.\n\n"
                     f"{md_table(pd.DataFrame(rows))}\n\n![pareto](b3_pareto.png)"))

    # ---------------- B4
    imp = summ[summ.kind == "importance"]
    rows = []
    for _, r in imp.iterrows():
        top = sorted(r.importance.items(), key=lambda kv: -kv[1])
        rows.append({"task": r.task, **{f"#{i + 1}": f"{k} ({v:.2f})" for i, (k, v) in enumerate(top[:4])}})
    sections.append(("B4. Hyperparameter importance (fANOVA)",
                     f"One TPE study per task (seed 0, {max(T, 40)} trials). Importances are estimated from the trials of that study and are only as good as its coverage.\n\n{md_table(pd.DataFrame(rows))}"))

    elapsed = time.perf_counter() - t_start
    n_trials_total = int(len(trials))
    header = (f"# Benchmark report\n\nGenerated by `scripts/run_benchmark.py{' --quick' if a.quick else ''}`: {len(jobs)} studies, {n_trials_total:,} trials, "
              f"{elapsed / 60:.1f} minutes on this machine ({os.cpu_count()} cores).\n\n"
              f"Model: scikit-learn HistGradientBoostingClassifier, six hyperparameters, up to {MAX_STEPS * ITERS_PER_STEP} boosting iterations. "
              f"Tuning sees only the training split (an inner 75/25 split provides the validation loss); the test split is used once per study to score the best configuration refit on the full training split.\n")
    (out / "REPORT.md").write_text(header + "\n" + "\n\n".join(f"## {t}\n\n{b}" for t, b in sections) + "\n", encoding="utf-8")
    print(f"\nwritten {out / 'REPORT.md'} in {elapsed / 60:.1f} min")


if __name__ == "__main__":
    main()
