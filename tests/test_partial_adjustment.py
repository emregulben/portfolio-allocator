import numpy as np
import pytest

from experts.partial_adjustment import drift_weights, partial_adjustment_weights


def _two_assets_and_cash():
    # Columns: stock A, stock B, cash (last column).
    targets = np.array([
        [0.20, 0.20, 0.60],
        [0.10, 0.20, 0.70],
        [0.00, 0.20, 0.80],
    ])
    returns = np.array([
        [0.02, -0.01, 0.0],
        [-0.03, 0.01, 0.0],
        [0.01, 0.00, 0.0],
    ])
    return targets, returns


def test_drift_weights_follows_price_moves():
    w = np.array([0.5, 0.5, 0.0])
    r = np.array([0.10, -0.10, 0.0])
    # Values become 0.55 and 0.45 of a total of 1.0.
    np.testing.assert_allclose(drift_weights(w, r), [0.55, 0.45, 0.0])


def test_kappa_one_reproduces_the_target():
    targets, returns = _two_assets_and_cash()
    np.testing.assert_allclose(partial_adjustment_weights(targets, returns, kappa=1.0), targets)


def test_first_day_starts_from_cash():
    targets, returns = _two_assets_and_cash()
    w = partial_adjustment_weights(targets, returns, kappa=0.25)
    cash = np.array([0.0, 0.0, 1.0])
    np.testing.assert_allclose(w[0], cash + 0.25 * (targets[0] - cash))


def test_closes_kappa_of_the_gap_to_the_drifted_holdings():
    targets, returns = _two_assets_and_cash()
    kappa = 0.25
    w = partial_adjustment_weights(targets, returns, kappa=kappa)
    held = drift_weights(w[0], returns[0])
    np.testing.assert_allclose(w[1], held + kappa * (targets[1] - held))


def test_weights_stay_feasible_and_cap_moves_excess_to_cash():
    # Day 0 buys 10% of stock A, which then quadruples: the drifted holding is about 31%,
    # and half a step towards the 20% target would still be about 25%, above the cap.
    targets = np.array([[0.20, 0.0, 0.80], [0.20, 0.0, 0.80]])
    returns = np.array([[3.00, 0.0, 0.0], [0.0, 0.0, 0.0]])
    w = partial_adjustment_weights(targets, returns, kappa=0.5, max_weight=0.20)
    assert w[1, 0] == pytest.approx(0.20)
    np.testing.assert_allclose(w.sum(axis=1), 1.0)
    assert np.all(w >= 0.0)
    assert np.all(w[:, :-1] <= 0.20 + 1e-12)


def test_smaller_kappa_trades_less():
    rng = np.random.default_rng(0)
    raw = rng.uniform(0.0, 1.0, size=(200, 4))
    targets = np.column_stack([0.2 * raw[:, :3] / raw[:, :3].sum(axis=1, keepdims=True), np.zeros(200)])
    targets[:, -1] = 1.0 - targets[:, :-1].sum(axis=1)
    returns = np.column_stack([rng.normal(0.0, 0.01, size=(200, 3)), np.zeros(200)])

    def turnover(w):
        held = np.array([drift_weights(w[t - 1], returns[t - 1]) for t in range(1, len(w))])
        return np.abs(w[1:] - held).sum(axis=1).mean()

    slow = partial_adjustment_weights(targets, returns, kappa=0.1)
    fast = partial_adjustment_weights(targets, returns, kappa=0.5)
    assert turnover(slow) < turnover(fast)


@pytest.mark.parametrize("kappa", [0.0, -0.1, 1.5])
def test_kappa_outside_zero_one_is_rejected(kappa):
    targets, returns = _two_assets_and_cash()
    with pytest.raises(ValueError, match="kappa"):
        partial_adjustment_weights(targets, returns, kappa=kappa)


def test_shape_mismatch_is_rejected():
    targets, returns = _two_assets_and_cash()
    with pytest.raises(ValueError, match="shape"):
        partial_adjustment_weights(targets, returns[:2], kappa=0.5)
