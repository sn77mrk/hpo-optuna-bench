import numpy as np
import optuna
import pytest

from hpobench.objective import (ITERS_PER_STEP, MAX_STEPS, SPACE, build_model, evaluate_on_test, leaves_upper_bound,
                                make_objective)
from hpobench.study import StepBudget, make_pruner, make_sampler, run_study
from hpobench.tasks import TASK_NAMES, TrainView, load_task


@pytest.fixture(scope="module")
def task():
    return load_task("breast_cancer")


def test_tasks_are_deterministic_stratified_and_disjoint():
    a, b = load_task("synthetic_mid"), load_task("synthetic_mid")
    assert np.array_equal(a.X_train, b.X_train) and np.array_equal(a.y_test, b.y_test)
    assert len(a.X_train) + len(a.X_test) == 2000
    for name in TASK_NAMES:
        t = load_task(name)
        assert set(np.unique(t.y_train)) == set(np.unique(t.y_test))


def test_objective_needs_only_the_train_view(task):
    """The tuner is built from a TrainView; there is no test data in its signature or closure."""
    view = task.train_view()
    assert isinstance(view, TrainView) and not hasattr(view, "X_test")
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    study.optimize(make_objective(view), n_trials=2)
    assert all(np.isfinite(t.value) for t in study.trials)


def test_suggested_params_stay_inside_the_search_space(task):
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=1))
    study.optimize(make_objective(task.train_view(), prune=False), n_trials=15)
    for t in study.trials:
        for k, (lo, hi) in SPACE.items():
            assert lo <= t.params[k] <= hi, (k, t.params[k])


def test_every_unpruned_trial_uses_the_full_budget_and_reports_each_step(task):
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=2))
    study.optimize(make_objective(task.train_view(), prune=False), n_trials=3)
    for t in study.trials:
        assert t.user_attrs["steps"] == MAX_STEPS and sorted(t.intermediate_values) == list(range(1, MAX_STEPS + 1))


def test_same_seed_gives_identical_studies(task):
    a, _ = run_study(task.train_view(), "tpe", 8, seed=3)
    b, _ = run_study(task.train_view(), "tpe", 8, seed=3)
    assert np.allclose(a["loss"].values, b["loss"].values, equal_nan=True)
    assert (a["learning_rate"].values == b["learning_rate"].values).all()


def test_different_seeds_give_different_studies(task):
    a, _ = run_study(task.train_view(), "random", 5, seed=1)
    b, _ = run_study(task.train_view(), "random", 5, seed=2)
    assert not np.allclose(a["learning_rate"].values, b["learning_rate"].values)


def test_median_pruner_stops_trials_early_and_saves_steps(task):
    pruned, _ = run_study(task.train_view(), "random", 14, seed=0, pruner="median")
    plain, _ = run_study(task.train_view(), "random", 14, seed=0, pruner=None)
    assert (pruned.state == "PRUNED").sum() > 0
    assert pruned[pruned.state == "PRUNED"].steps.max() < MAX_STEPS
    assert pruned.steps.sum() < plain.steps.sum()
    assert (plain.state == "COMPLETE").all()


def test_step_budget_stops_the_study(task):
    df, _ = run_study(task.train_view(), "random", 100, seed=0, max_steps=3 * MAX_STEPS)
    assert len(df) == 3 and df.steps.sum() == 3 * MAX_STEPS


def test_multi_objective_returns_loss_and_size_and_a_front(task):
    df, study = run_study(task.train_view(), "nsga2", 10, seed=0, multi_objective=True)
    assert {"loss", "leaves", "n_steps"} <= set(df.columns)
    n_cls = len(task.train_view().classes)
    for _, r in df.iterrows():
        p = {k: r[k] for k in SPACE}
        assert r.leaves == leaves_upper_bound(p, int(r.n_steps), n_cls)
    from hpobench.analysis import pareto_mask
    ours = set(df.loc[pareto_mask(df[["loss", "leaves"]].values), "number"])
    optuna_front = {t.number for t in study.best_trials}
    assert ours == optuna_front


def test_test_evaluation_is_a_refit_and_in_range(task):
    params = {"learning_rate": 0.1, "max_leaf_nodes": 16, "max_depth": 6, "min_samples_leaf": 10,
              "l2_regularization": 1e-3, "max_features": 0.8}
    r = evaluate_on_test(task, params)
    assert 0 < r["test_logloss"] < 1 and 0.85 < r["test_accuracy"] <= 1.0


def test_build_model_budget_matches_steps():
    m = build_model({"learning_rate": 0.1, "max_leaf_nodes": 8, "max_depth": 3, "min_samples_leaf": 5,
                     "l2_regularization": 0.0, "max_features": 1.0}, ITERS_PER_STEP, 0, warm_start=True)
    assert m.max_iter == ITERS_PER_STEP and m.warm_start


def test_unknown_names_raise():
    with pytest.raises(ValueError):
        make_sampler("nope", 0)
    with pytest.raises(ValueError):
        make_pruner("nope")


def test_tpe_and_multivariate_tpe_are_really_different_samplers(task):
    """Guards against a version default silently making the two arms identical."""
    a, _ = run_study(task.train_view(), "tpe", 14, seed=0)
    b, _ = run_study(task.train_view(), "tpe_multivariate", 14, seed=0)
    assert np.allclose(a["learning_rate"].values[:10], b["learning_rate"].values[:10])       # same random startup
    assert not np.allclose(a["learning_rate"].values[10:], b["learning_rate"].values[10:])   # model-based part differs
