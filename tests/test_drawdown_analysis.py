import numpy as np
import pytest

from scripts.analyze_drawdown_sources import check_matches_saved, effective_number_of_stocks, exposure_metrics


def _market(n_days=300, seed=0):
    rng = np.random.default_rng(seed)
    index = rng.normal(0.0004, 0.01, size=n_days)
    # Asset 0 equals the index, asset 1 is independent noise, last column is cash.
    returns = np.column_stack([index, rng.normal(0.0, 0.01, size=n_days), np.zeros(n_days)])
    jump_days = np.zeros(n_days, dtype=bool)
    jump_days[100:150] = True
    return returns, index, jump_days


def test_beta_is_one_when_fully_in_the_index_and_half_when_half_in_cash():
    returns, index, jump_days = _market()
    full = np.tile([1.0, 0.0, 0.0], (len(index), 1))
    half = np.tile([0.5, 0.0, 0.5], (len(index), 1))
    assert exposure_metrics(full, returns, index, jump_days, cost_c=0.0)["beta"] == pytest.approx(1.0)
    assert exposure_metrics(half, returns, index, jump_days, cost_c=0.0)["beta"] == pytest.approx(0.5)


def test_beta_is_split_by_jump_and_calm_days():
    returns, index, jump_days = _market()
    w = np.tile([1.0, 0.0, 0.0], (len(index), 1))
    w[jump_days] = [0.25, 0.0, 0.75]
    m = exposure_metrics(w, returns, index, jump_days, cost_c=0.0)
    assert m["beta_jump"] == pytest.approx(0.25)
    assert m["beta_calm"] == pytest.approx(1.0)


def test_cash_is_reported_overall_and_by_regime():
    returns, index, jump_days = _market()
    w = np.tile([0.4, 0.4, 0.2], (len(index), 1))
    w[jump_days] = [0.2, 0.2, 0.6]
    m = exposure_metrics(w, returns, index, jump_days, cost_c=0.0)
    assert m["cash_jump"] == pytest.approx(0.6)
    assert m["cash_calm"] == pytest.approx(0.2)
    assert m["mean_cash"] == pytest.approx(w[:, -1].mean())


def test_realized_volatility_is_annualized_std_of_net_returns():
    returns, index, jump_days = _market()
    w = np.tile([0.5, 0.5, 0.0], (len(index), 1))
    m = exposure_metrics(w, returns, index, jump_days, cost_c=0.0)
    # A constant target is rebalanced daily, so recompute the net returns with the same cost accounting.
    from scripts.final_evaluation import compute_portfolio_metrics
    assert m["net_return"] == pytest.approx(compute_portfolio_metrics(w, returns, cost_c=0.0)["net_return"])
    gross = (w * returns).sum(axis=1)
    assert m["realized_vol"] == pytest.approx(np.std(gross) * np.sqrt(252.0))


def test_effective_number_of_stocks():
    four_equal = np.array([[0.2, 0.2, 0.2, 0.2, 0.2]])  # four stocks and 20% cash
    one_stock = np.array([[0.0, 0.0, 0.0, 0.5, 0.5]])
    all_cash = np.array([[0.0, 0.0, 0.0, 0.0, 1.0]])
    assert effective_number_of_stocks(four_equal) == pytest.approx(4.0)
    assert effective_number_of_stocks(one_stock) == pytest.approx(1.0)
    # Days fully in cash hold no stocks and are left out of the average.
    assert effective_number_of_stocks(np.vstack([four_equal, all_cash])) == pytest.approx(4.0)


def test_check_matches_saved_accepts_equal_and_rejects_different_values():
    check_matches_saved([0.91, 0.88], [0.91, 0.88])
    with pytest.raises(ValueError, match="do not reproduce"):
        check_matches_saved([0.91, 0.88], [0.91, 0.87])
