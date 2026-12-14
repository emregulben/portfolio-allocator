import numpy as np
import pytest

from experts.partial_adjustment import partial_adjustment_weights
from scripts.final_evaluation import compute_portfolio_metrics
from scripts.select_partial_adjustment_kappa import kappa_matching_turnover, scores_by_kappa


def _paths(n_paths=3, n_days=120, seed=0):
    rng = np.random.default_rng(seed)
    targets, returns = [], []
    for _ in range(n_paths):
        raw = rng.uniform(0.0, 1.0, size=(n_days, 3))
        stocks = 0.2 * raw / raw.sum(axis=1, keepdims=True)
        targets.append(np.column_stack([stocks, 1.0 - stocks.sum(axis=1)]))
        returns.append(np.column_stack([rng.normal(0.0005, 0.01, size=(n_days, 3)), np.zeros(n_days)]))
    return targets, returns


def test_scores_are_means_over_paths():
    targets, returns = _paths()
    scores = scores_by_kappa(targets, returns, kappas=[0.2, 1.0], cost_c=0.0005)
    metrics = [
        compute_portfolio_metrics(partial_adjustment_weights(t, r, kappa=0.2), r, cost_c=0.0005)
        for t, r in zip(targets, returns)
    ]
    assert set(scores) == {0.2, 1.0}
    assert scores[0.2]["net_sharpe"] == pytest.approx(np.mean([m["net_sharpe"] for m in metrics]))
    assert scores[0.2]["mean_turnover"] == pytest.approx(np.mean([m["mean_turnover"] for m in metrics]))


def test_kappa_matching_turnover_takes_the_closest_turnover():
    turnover = {0.05: 0.020, 0.1: 0.035, 0.2: 0.051}
    assert kappa_matching_turnover(turnover, target_turnover=0.040) == 0.1


def test_kappa_matching_turnover_prefers_the_smaller_kappa_on_a_tie():
    assert kappa_matching_turnover({0.1: 0.03, 0.2: 0.05}, target_turnover=0.04) == 0.1


def test_kappa_matching_turnover_rejects_empty_input():
    with pytest.raises(ValueError, match="no kappa"):
        kappa_matching_turnover({}, target_turnover=0.04)
