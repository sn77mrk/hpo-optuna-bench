import numpy as np
import pandas as pd
import pytest

from hpobench.analysis import (best_at_budget, best_so_far, bootstrap_mean_ci, compare, curve_matrix, hypervolume_2d,
                               pareto_mask)


def test_best_so_far_ignores_nan_and_is_monotone():
    b = best_so_far([np.nan, 0.5, np.nan, 0.7, 0.2, 0.3])
    assert np.isinf(b[0])
    assert list(b[1:]) == [0.5, 0.5, 0.5, 0.2, 0.2]
    assert np.all(np.diff(b[1:]) <= 0)


def test_curve_matrix_pads_short_studies_with_final_best():
    a = pd.DataFrame({"loss": [0.9, 0.5, 0.6]})
    b = pd.DataFrame({"loss": [0.8, 0.4, 0.7, 0.1]})
    m = curve_matrix([a, b], 5)
    assert list(m[0]) == [0.9, 0.5, 0.5, 0.5, 0.5]
    assert list(m[1]) == [0.8, 0.4, 0.4, 0.1, 0.1]


def test_best_at_budget_only_counts_trials_inside_budget():
    df = pd.DataFrame({"loss": [0.9, np.nan, 0.4, 0.2], "cum_steps": [8, 10, 18, 26]})
    assert best_at_budget(df, 8) == 0.9
    assert best_at_budget(df, 18) == 0.4
    assert best_at_budget(df, 100) == 0.2
    assert np.isnan(best_at_budget(df, 4))


def test_bootstrap_interval_contains_the_mean_and_shrinks_with_n():
    rng = np.random.default_rng(0)
    small, big = rng.normal(1, 1, 10), rng.normal(1, 1, 400)
    m, lo, hi = bootstrap_mean_ci(small)
    assert lo < m < hi
    m2, lo2, hi2 = bootstrap_mean_ci(big)
    assert (hi2 - lo2) < (hi - lo)


def test_compare_detects_a_clear_difference_and_not_a_null_one():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0.3, 0.02, 12), rng.normal(0.4, 0.02, 12)
    r = compare(a, b)
    assert r["diff"] < 0 and r["hi"] < 0 and r["p"] < 0.01
    c, d = rng.normal(0.3, 0.05, 12), rng.normal(0.3, 0.05, 12)
    r2 = compare(c, d)
    assert r2["lo"] < 0 < r2["hi"]


def test_pareto_mask_hand_example():
    pts = [(1, 5), (2, 3), (3, 4), (4, 1), (2, 3)]
    assert list(pareto_mask(pts)) == [True, True, False, True, True]     # (3,4) is dominated by (2,3); duplicates kept


def test_hypervolume_hand_computed():
    # points (1,3) and (2,1), reference (4,4): union of boxes = 3*1 + 2*2 = 7
    assert hypervolume_2d([(1, 3), (2, 1)], (4, 4)) == pytest.approx(3 * 1 + 2 * 2)
    assert hypervolume_2d([(1, 3), (2, 1), (3, 3.5)], (4, 4)) == pytest.approx(7.0)    # dominated point adds nothing
    assert hypervolume_2d([(5, 5)], (4, 4)) == 0.0
    assert hypervolume_2d([(1, 1)], (3, 5)) == pytest.approx(2 * 4)


def test_hypervolume_grows_when_a_point_is_added_on_the_front():
    base = [(1, 3), (3, 1)]
    assert hypervolume_2d(base + [(2, 2)], (4, 4)) > hypervolume_2d(base, (4, 4))
