"""On a cheap analytic function (no model training) a model-based sampler should beat random search.
Seeds are fixed, so the outcome is deterministic for the pinned Optuna version."""
import numpy as np
import optuna

from hpobench.study import make_sampler

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _best(sampler: str, seed: int, n_trials: int = 60) -> float:
    def f(trial):
        x = np.array([trial.suggest_float(f"x{i}", -5, 5) for i in range(5)])
        return float(np.sum((x - np.array([1.0, -2.0, 0.5, 3.0, -1.0])) ** 2))
    s = optuna.create_study(sampler=make_sampler(sampler, seed))
    s.optimize(f, n_trials=n_trials)
    return s.best_value


def test_tpe_beats_random_on_a_five_dimensional_bowl():
    seeds = range(8)
    tpe = np.mean([_best("tpe", s) for s in seeds])
    rnd = np.mean([_best("random", s) for s in seeds])
    assert tpe < rnd


def test_qmc_is_no_worse_than_random_on_average():
    seeds = range(8)
    qmc = np.mean([_best("qmc", s) for s in seeds])
    rnd = np.mean([_best("random", s) for s in seeds])
    assert qmc < rnd * 1.15      # loose: low-discrepancy points cover the space about as well or better
