"""Partial-adjustment benchmark: trade only part of the way to the Markowitz target each day."""
import numpy as np


def drift_weights(weights: np.ndarray, returns: np.ndarray) -> np.ndarray:
    """Holdings after one period of price moves, before the next rebalance.

    Uses the same formula as the evaluation's turnover accounting, so the
    benchmark trades against exactly the holdings it is charged for.
    """
    gross_return = float(np.dot(weights, returns))
    return weights * (1.0 + returns) / max(1.0 + gross_return, 1e-8)


def _cap_stocks(weights: np.ndarray, max_weight: float) -> np.ndarray:
    """Clips stock weights at max_weight and moves the excess to cash (last column)."""
    capped = weights.copy()
    excess = np.clip(capped[:-1] - max_weight, 0.0, None)
    capped[:-1] -= excess
    capped[-1] += excess.sum()
    return capped


def partial_adjustment_weights(
    target_weights: np.ndarray,
    returns: np.ndarray,
    kappa: float,
    max_weight: float = 0.20,
) -> np.ndarray:
    """Moves the drifted holdings a fixed fraction kappa towards the target each day.

    w_t = h_t + kappa * (target_t - h_t), where h_t are the holdings after the
    previous day's price moves. The portfolio starts from cash, like the
    conditioned policies, so the first day closes kappa of the gap from cash.
    Stock weights above max_weight are clipped and the excess goes to cash,
    matching the feasibility rule of the policies.

    Args:
        target_weights: Target portfolios of shape (T, n_assets), cash in the last column.
        returns: Realized returns of shape (T, n_assets); row t is earned by the weights of day t.
        kappa: Fraction of the gap closed per day, in (0, 1]. kappa = 1 trades fully to the target.
        max_weight: Cap per stock.

    Returns:
        Portfolio weights of shape (T, n_assets).
    """
    target_weights = np.asarray(target_weights, dtype=float)
    returns = np.asarray(returns, dtype=float)
    if not 0.0 < kappa <= 1.0:
        raise ValueError(f"kappa must be in (0, 1], got {kappa}")
    if target_weights.shape != returns.shape or target_weights.ndim != 2:
        raise ValueError(
            f"target_weights and returns must have the same 2D shape, got {target_weights.shape} and {returns.shape}"
        )

    n_days, n_assets = target_weights.shape
    weights = np.empty((n_days, n_assets))
    held = np.zeros(n_assets)
    held[-1] = 1.0
    for t in range(n_days):
        weights[t] = _cap_stocks(held + kappa * (target_weights[t] - held), max_weight)
        held = drift_weights(weights[t], returns[t])
    return weights
