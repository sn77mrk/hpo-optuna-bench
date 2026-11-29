"""Search space and objective. A trial trains a gradient-boosting model in ITERS_PER_STEP-iteration steps
(warm start) and reports the validation log loss after each step, which is what lets a pruner stop it early."""
from __future__ import annotations

import numpy as np
import optuna
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split

from .tasks import Task, TrainView

ITERS_PER_STEP = 20
MAX_STEPS = 8          # 160 boosting iterations is the full budget of one trial

SPACE = {
    "learning_rate": (1e-3, 0.5),
    "max_leaf_nodes": (4, 64),
    "max_depth": (2, 12),
    "min_samples_leaf": (5, 60),
    "l2_regularization": (1e-6, 10.0),
    "max_features": (0.3, 1.0),
}


def suggest_params(trial: optuna.Trial) -> dict:
    return {
        "learning_rate": trial.suggest_float("learning_rate", *SPACE["learning_rate"], log=True),
        "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", *SPACE["max_leaf_nodes"], log=True),
        "max_depth": trial.suggest_int("max_depth", *SPACE["max_depth"]),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", *SPACE["min_samples_leaf"]),
        "l2_regularization": trial.suggest_float("l2_regularization", *SPACE["l2_regularization"], log=True),
        "max_features": trial.suggest_float("max_features", *SPACE["max_features"]),
    }


def build_model(params: dict, max_iter: int, seed: int, warm_start: bool = False) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=params["learning_rate"], max_leaf_nodes=params["max_leaf_nodes"], max_depth=params["max_depth"],
        min_samples_leaf=params["min_samples_leaf"], l2_regularization=params["l2_regularization"],
        max_features=params["max_features"], max_iter=max_iter, early_stopping=False, warm_start=warm_start,
        random_state=seed,
    )


def leaves_upper_bound(params: dict, n_steps: int, n_classes: int) -> int:
    """Upper bound on the number of leaves in the fitted ensemble: a size/inference-cost proxy that is deterministic."""
    trees_per_iter = 1 if n_classes == 2 else n_classes
    return int(n_steps * ITERS_PER_STEP * params["max_leaf_nodes"] * trees_per_iter)


def make_objective(view: TrainView, seed: int = 0, prune: bool = True, multi_objective: bool = False):
    """Objective over the training data only (an inner stratified split for validation).

    Single objective: validation log loss after MAX_STEPS steps, reported at every step so a pruner can act.
    Multi objective: the number of steps is itself tunable; returns (validation log loss, leaves upper bound).
    Pruning is not defined for multi-objective studies in Optuna, so no intermediate values are reported there.
    """
    Xf, Xv, yf, yv = train_test_split(view.X, view.y, test_size=0.25, stratify=view.y, random_state=seed)
    classes = view.classes

    def objective(trial: optuna.Trial):
        params = suggest_params(trial)
        n_steps = trial.suggest_int("n_steps", 1, MAX_STEPS) if multi_objective else MAX_STEPS
        model = build_model(params, ITERS_PER_STEP, seed, warm_start=True)
        loss = float("nan")
        for step in range(1, n_steps + 1):
            model.fit(Xf, yf)
            loss = float(log_loss(yv, model.predict_proba(Xv), labels=classes))
            trial.set_user_attr("steps", step)
            if not multi_objective:
                trial.report(loss, step)
                if prune and trial.should_prune():
                    raise optuna.TrialPruned()
            model.set_params(max_iter=model.max_iter + ITERS_PER_STEP)
        if multi_objective:
            return loss, float(leaves_upper_bound(params, n_steps, len(classes)))
        return loss

    return objective


def evaluate_on_test(task: Task, params: dict, n_steps: int = MAX_STEPS, seed: int = 0) -> dict:
    """Refit on the full training set and score the untouched test set (never used during tuning)."""
    clean = {k: v for k, v in params.items() if k != "n_steps"}
    model = build_model(clean, ITERS_PER_STEP * n_steps, seed).fit(task.X_train, task.y_train)
    proba = model.predict_proba(task.X_test)
    return {"test_logloss": float(log_loss(task.y_test, proba, labels=model.classes_)),
            "test_accuracy": float(accuracy_score(task.y_test, model.classes_[proba.argmax(axis=1)]))}
