"""Run one Optuna study and return its trials as a table."""
from __future__ import annotations

import warnings

import numpy as np
import optuna
import pandas as pd

from .objective import MAX_STEPS, make_objective
from .tasks import TrainView

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
warnings.filterwarnings("ignore", message=".*Sobol.*")

SAMPLERS = ("random", "qmc", "tpe", "tpe_multivariate")
MO_SAMPLERS = ("random", "tpe", "nsga2")
PRUNERS = (None, "median", "hyperband")


def make_sampler(name: str, seed: int) -> optuna.samplers.BaseSampler:
    if name == "random":
        return optuna.samplers.RandomSampler(seed=seed)
    if name == "qmc":
        return optuna.samplers.QMCSampler(seed=seed, qmc_type="sobol", scramble=True)
    if name == "tpe":    # multivariate is stated explicitly: Optuna's default (None) already behaves as multivariate
        return optuna.samplers.TPESampler(seed=seed, n_startup_trials=10, multivariate=False)
    if name == "tpe_multivariate":
        return optuna.samplers.TPESampler(seed=seed, n_startup_trials=10, multivariate=True)
    if name == "nsga2":
        return optuna.samplers.NSGAIISampler(seed=seed, population_size=10)
    raise ValueError(f"unknown sampler {name!r}")


def make_pruner(name: str | None) -> optuna.pruners.BasePruner:
    if name is None:
        return optuna.pruners.NopPruner()
    if name == "median":
        return optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2)
    if name == "hyperband":
        return optuna.pruners.HyperbandPruner(min_resource=1, max_resource=MAX_STEPS, reduction_factor=3)
    raise ValueError(f"unknown pruner {name!r}")


class StepBudget:
    """Stops the study once the trials have used `max_steps` training steps in total."""

    def __init__(self, max_steps: int):
        self.max_steps, self.used = max_steps, 0

    def __call__(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        self.used += int(trial.user_attrs.get("steps", 0))
        if self.used >= self.max_steps:
            study.stop()


def trials_frame(study: optuna.Study, multi_objective: bool = False) -> pd.DataFrame:
    rows = []
    for t in study.trials:
        row = {"number": t.number, "state": t.state.name, "steps": int(t.user_attrs.get("steps", 0))}
        if multi_objective:
            row["loss"], row["leaves"] = (t.values if t.values is not None else (np.nan, np.nan))
        else:
            row["loss"] = t.value if t.state == optuna.trial.TrialState.COMPLETE else np.nan
        row.update(t.params)
        rows.append(row)
    df = pd.DataFrame(rows)
    df["cum_steps"] = df["steps"].cumsum()
    return df


def run_study(view: TrainView, sampler: str, n_trials: int, seed: int, pruner: str | None = None,
              max_steps: int | None = None, multi_objective: bool = False):
    """Returns (trials DataFrame, study). With `max_steps` the study stops once that many training steps are spent."""
    objective = make_objective(view, seed=seed, prune=pruner is not None, multi_objective=multi_objective)
    kwargs = dict(sampler=make_sampler(sampler, seed))
    if multi_objective:
        study = optuna.create_study(directions=["minimize", "minimize"], **kwargs)
    else:
        study = optuna.create_study(direction="minimize", pruner=make_pruner(pruner), **kwargs)
    callbacks = [StepBudget(max_steps)] if max_steps else None
    study.optimize(objective, n_trials=n_trials, callbacks=callbacks, gc_after_trial=False)
    return trials_frame(study, multi_objective), study
