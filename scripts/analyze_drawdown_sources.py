"""Where do the smaller drawdowns come from? Exposure measures of the evaluated strategies.

For each strategy and evaluation path, this computes the mean cash weight (overall,
on jump-episode days and on calm days), the realized volatility, the market beta
(overall, on jump-episode days and on calm days) and the effective number of
stocks held. It separates three possible sources of a smaller drawdown: lower
overall market exposure, broader diversification, and lower exposure during
stress periods only.

The daily portfolios are recomputed with the same simulator draws, models and
latents as scripts/final_evaluation.py. Before any measure is reported, the
recomputed portfolios must reproduce the saved per-path net Sharpe ratios of
final_evaluation_results.json, so the analysis describes exactly the evaluated
strategies.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experts.partial_adjustment import partial_adjustment_weights
from scripts.final_evaluation import (
    compute_paired_stats,
    compute_portfolio_metrics,
    load_evaluation_environment,
    load_mlp_baselines,
    rollout_conditioned_batch,
)
from scripts.rl_diagnostics import simulate_states_with_jump_flags

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STRATEGIES = ["il_conditioned_det", "mlp_conditioned", "partial_adjustment", "markowitz_tc", "markowitz"]
REFERENCE = "il_conditioned_det"
MEASURES = [
    "mean_cash", "cash_jump", "cash_calm", "realized_vol",
    "beta", "beta_jump", "beta_calm", "effective_stocks", "max_drawdown", "net_return",
]


def effective_number_of_stocks(weights):
    """Mean over days of 1 / sum(s_i^2), with s the stock weights rescaled to sum to one.

    It equals k when k stocks are held in equal shares. Days fully in cash are left out.
    """
    stocks = np.asarray(weights, dtype=float)[:, :-1]
    invested = stocks.sum(axis=1)
    held = invested > 1e-12
    if not np.any(held):
        return 0.0
    shares = stocks[held] / invested[held, None]
    return float(np.mean(1.0 / np.sum(shares ** 2, axis=1)))


def _beta(portfolio_returns, index_returns):
    """Slope of the portfolio's daily returns on the index's daily returns."""
    var = np.var(index_returns)
    if var < 1e-18:
        return float("nan")
    return float(np.mean((portfolio_returns - portfolio_returns.mean()) * (index_returns - index_returns.mean())) / var)


def exposure_metrics(weights, returns, index_returns, jump_days, cost_c):
    """Exposure measures of one strategy on one path.

    Args:
        weights: Daily portfolio weights (T, n_assets), cash in the last column.
        returns: Daily asset returns (T, n_assets) earned by the weights of the same day.
        index_returns: Daily index returns (T,).
        jump_days: Boolean mask (T,) of days inside a jump episode.
        cost_c: Proportional transaction cost.

    Returns:
        dict with the entries of MEASURES. Volatility and beta use gross returns,
        so they describe exposure, not trading costs.
    """
    weights = np.asarray(weights, dtype=float)
    returns = np.asarray(returns, dtype=float)
    index_returns = np.asarray(index_returns, dtype=float)
    jump_days = np.asarray(jump_days, dtype=bool)
    gross = np.sum(weights * returns, axis=1)
    calm = ~jump_days
    perf = compute_portfolio_metrics(weights, returns, cost_c=cost_c)
    return {
        "mean_cash": float(weights[:, -1].mean()),
        "cash_jump": float(weights[jump_days, -1].mean()) if jump_days.any() else float("nan"),
        "cash_calm": float(weights[calm, -1].mean()) if calm.any() else float("nan"),
        "realized_vol": float(np.std(gross) * np.sqrt(252.0)),
        "beta": _beta(gross, index_returns),
        "beta_jump": _beta(gross[jump_days], index_returns[jump_days]) if jump_days.sum() > 1 else float("nan"),
        "beta_calm": _beta(gross[calm], index_returns[calm]) if calm.sum() > 1 else float("nan"),
        "effective_stocks": effective_number_of_stocks(weights),
        "max_drawdown": perf["max_drawdown"],
        "net_return": perf["net_return"],
    }


def check_matches_saved(recomputed, saved, tolerance=1e-9):
    """Stops the analysis if the recomputed per-path values differ from the saved evaluation."""
    recomputed, saved = np.asarray(recomputed, dtype=float), np.asarray(saved, dtype=float)
    if recomputed.shape != saved.shape or np.max(np.abs(recomputed - saved)) > tolerance:
        raise ValueError("recomputed portfolios do not reproduce the saved evaluation results")


def _paths_with_jump_flags(config, hmm, sim_model, num_seeds, start_seed):
    """Simulator B paths with the same draws as final_evaluation.py, plus index returns and jump days."""
    window = config["expert"]["rolling_window"]
    daily_rf = config["expert"]["annual_risk_free_rate"] / 252.0
    paths = []
    for i in range(num_seeds):
        seed = start_seed + i
        np.random.seed(seed)
        states, jump_flags = simulate_states_with_jump_flags(
            hmm, config["hmm"]["simulation"]["n_steps"], hmm.epsilon, hmm.lambd)
        index = hmm.decode_states(states)
        stocks = sim_model.simulate(index, random_seed=seed)
        with_cash = stocks.copy()
        with_cash["Cash"] = daily_rf
        stock_arr = stocks.to_numpy()
        paths.append({
            "stocks": stocks,
            "returns": with_cash.to_numpy()[window:],
            "windows": np.array([stock_arr[t - window:t] for t in range(window, len(stock_arr))]),
            "index": np.asarray(index)[window:],
            "jump_days": np.asarray(jump_flags)[window:],
        })
    return paths


def main(num_seeds=100, start_seed=9000, output_path=None):
    with open(os.path.join(ROOT_DIR, "final_evaluation_results.json")) as f:
        saved = json.load(f)
    if saved["num_seeds"] != num_seeds or saved["start_seed"] != start_seed:
        raise ValueError("final_evaluation_results.json was produced for other seeds")

    config, hmm, sim_model, expert, expert_tc, _, _, il_cond, _, device = load_evaluation_environment("cpu")
    _, mlp_cond = load_mlp_baselines(config["il"], len(config["data"]["stock_tickers"]), device, ROOT_DIR)
    cost_c = config["expert"]["transaction_cost"]
    kappa = config["expert"]["partial_adjustment_kappa"]
    max_weight = config["expert"]["max_weight"]

    paths = _paths_with_jump_flags(config, hmm, sim_model, num_seeds, start_seed)
    batch_states = torch.tensor(np.array([p["windows"] for p in paths]), dtype=torch.float32)
    batch_returns = torch.tensor(np.array([p["returns"] for p in paths]), dtype=torch.float32)

    weights = {
        "il_conditioned_det": rollout_conditioned_batch(il_cond, batch_states, batch_returns, device, sampler="ddim"),
        "mlp_conditioned": rollout_conditioned_batch(mlp_cond, batch_states, batch_returns, device),
        "markowitz": [], "markowitz_tc": [], "partial_adjustment": [],
    }
    for p in paths:
        target = expert.generate_labels(p["stocks"], cost_aware=False).to_numpy()
        weights["markowitz"].append(target)
        weights["markowitz_tc"].append(expert_tc.generate_labels(p["stocks"], cost_aware=True).to_numpy())
        weights["partial_adjustment"].append(partial_adjustment_weights(target, p["returns"], kappa, max_weight))

    per_seed = {name: [] for name in STRATEGIES}
    for name in STRATEGIES:
        for w, p in zip(weights[name], paths):
            per_seed[name].append(exposure_metrics(w, p["returns"], p["index"], p["jump_days"], cost_c))
        recomputed = [compute_portfolio_metrics(w, p["returns"], cost_c=cost_c)["net_sharpe"]
                      for w, p in zip(weights[name], paths)]
        check_matches_saved(recomputed, [r["net_sharpe"] for r in saved["per_seed"][name]])

    summary = {name: {m: float(np.nanmean([r[m] for r in per_seed[name]])) for m in MEASURES} for name in STRATEGIES}
    paired = {
        f"{REFERENCE} - {other}": {
            m: compute_paired_stats([r[m] for r in per_seed[REFERENCE]], [r[m] for r in per_seed[other]])
            for m in MEASURES
        }
        for other in STRATEGIES if other != REFERENCE
    }

    print(f"{'measure':<17}" + "".join(f"{name:>22}" for name in STRATEGIES))
    for m in MEASURES:
        print(f"{m:<17}" + "".join(f"{summary[name][m]:>22.4f}" for name in STRATEGIES))
    for comp, stats_by_measure in paired.items():
        print(f"\n{comp}")
        for m, s in stats_by_measure.items():
            print(f"  {m:<17} {s['mean_diff']:+.4f}  [{s['ci_95'][0]:+.4f}, {s['ci_95'][1]:+.4f}]  p={s['p_value']:.4f}")

    output_path = output_path or os.path.join(ROOT_DIR, "drawdown_analysis_results.json")
    with open(output_path, "w") as f:
        json.dump({
            "num_seeds": num_seeds,
            "start_seed": start_seed,
            "summary": summary,
            "per_seed": per_seed,
            "paired_vs_reference": {
                comp: {m: {"mean_diff": s["mean_diff"], "ci_95_lower": s["ci_95"][0],
                           "ci_95_upper": s["ci_95"][1], "p_value": s["p_value"]}
                       for m, s in stats_by_measure.items()}
                for comp, stats_by_measure in paired.items()
            },
        }, f, indent=2)
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--num-seeds", type=int, default=100)
    args = parser.parse_args()
    main(num_seeds=args.num_seeds)
