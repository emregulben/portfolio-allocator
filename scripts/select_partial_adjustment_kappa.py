"""Chooses the adjustment speed kappa of the partial-adjustment benchmark.

Selecting kappa by net Sharpe ratio is not useful here: on the validation
markets the Sharpe ratio keeps rising as kappa goes to zero, partly because a
very slow benchmark stays in cash for a long time after the cash start. So
kappa is chosen to match the daily turnover of the conditioned imitation
policy. The comparison then asks whether the learned policy allocates better
than plain smoothing at the same amount of trading.

kappa is chosen on the Simulator A validation markets (seeds 5 to 9, no jump
episodes), the same markets used to select the imitation models, so the
100 evaluation paths stay untouched. The chosen value goes into config.yaml
(expert.partial_adjustment_kappa).
"""
import argparse
import os
import sys

import numpy as np
import torch
import yaml

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.diffusion import build_il_model
from experts.markowitz import MarkowitzExpert
from experts.partial_adjustment import partial_adjustment_weights
from scripts.final_evaluation import compute_portfolio_metrics, rollout_conditioned_batch
from scripts.run_conditioned_il_training import setup_simulation_environment

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VALIDATION_SEEDS = range(5, 10)
DEFAULT_KAPPAS = tuple(round(k, 2) for k in np.arange(0.01, 0.51, 0.01)) + (1.0,)


def scores_by_kappa(targets_per_path, returns_per_path, kappas, cost_c):
    """Mean net Sharpe ratio and mean daily turnover over the paths, for each kappa."""
    scores = {}
    for kappa in kappas:
        metrics = [
            compute_portfolio_metrics(partial_adjustment_weights(targets, returns, kappa=kappa), returns, cost_c=cost_c)
            for targets, returns in zip(targets_per_path, returns_per_path)
        ]
        scores[kappa] = {
            "net_sharpe": float(np.mean([m["net_sharpe"] for m in metrics])),
            "mean_turnover": float(np.mean([m["mean_turnover"] for m in metrics])),
        }
    return scores


def kappa_matching_turnover(turnover_by_kappa, target_turnover):
    """The kappa whose turnover is closest to target_turnover; on a tie, the smaller kappa."""
    if not turnover_by_kappa:
        raise ValueError("no kappa to choose from")
    gaps = {kappa: abs(turnover - target_turnover) for kappa, turnover in turnover_by_kappa.items()}
    smallest_gap = min(gaps.values())
    return min(kappa for kappa, gap in gaps.items() if gap == smallest_gap)


def simulate_validation_paths(config):
    """Markowitz targets, realized returns (with cash) and 60-day return windows on the validation markets."""
    hmm, sim_model = setup_simulation_environment(config)
    window = config["expert"]["rolling_window"]
    daily_rf = config["expert"]["annual_risk_free_rate"] / 252.0
    expert = MarkowitzExpert(
        risk_aversion=config["expert"]["risk_aversion"],
        rolling_window=window,
        max_weight=config["expert"]["max_weight"],
        annual_risk_free_rate=config["expert"]["annual_risk_free_rate"],
    )

    targets_per_path, returns_per_path, windows_per_path = [], [], []
    for seed in VALIDATION_SEEDS:
        np.random.seed(seed)
        states = hmm.simulate_states(config["hmm"]["simulation"]["n_steps"], epsilon=hmm.epsilon, lambd=hmm.lambd)
        stocks = sim_model.simulate(hmm.decode_states(states), random_seed=seed)
        with_cash = stocks.copy()
        with_cash["Cash"] = daily_rf
        stock_arr = stocks.to_numpy()
        targets_per_path.append(expert.generate_labels(stocks).to_numpy())
        returns_per_path.append(with_cash.to_numpy()[window:])
        windows_per_path.append(np.array([stock_arr[t - window:t] for t in range(window, len(stock_arr))]))
    return targets_per_path, returns_per_path, windows_per_path


def conditioned_il_turnover(config, returns_per_path, windows_per_path, cost_c):
    """Mean daily turnover of the saved conditioned imitation policy on the given paths."""
    device = torch.device("cpu")
    n_assets = len(config["data"]["stock_tickers"])
    model = build_il_model(config["il"], n_assets, conditioned=True)
    model.load_state_dict(torch.load(os.path.join(ROOT_DIR, "il_conditioned.pth"), map_location=device, weights_only=True))
    model.to(device).eval()

    batch_states = torch.tensor(np.array(windows_per_path), dtype=torch.float32)
    batch_returns = torch.tensor(np.array(returns_per_path), dtype=torch.float32)
    weights = rollout_conditioned_batch(model, batch_states, batch_returns, device, sampler="ddim")
    return float(np.mean([
        compute_portfolio_metrics(w, r, cost_c=cost_c)["mean_turnover"]
        for w, r in zip(weights, returns_per_path)
    ]))


def main(kappas=DEFAULT_KAPPAS):
    with open(os.path.join(ROOT_DIR, "config.yaml"), "r") as f:
        config = yaml.safe_load(f)
    cost_c = config["expert"]["transaction_cost"]

    targets_per_path, returns_per_path, windows_per_path = simulate_validation_paths(config)
    scores = scores_by_kappa(targets_per_path, returns_per_path, kappas, cost_c)
    il_turnover = conditioned_il_turnover(config, returns_per_path, windows_per_path, cost_c)

    print("Simulator A validation markets, seeds 5-9")
    print(f"{'kappa':>6} | {'net Sharpe':>10} | {'turnover':>9}")
    for kappa, s in scores.items():
        print(f"{kappa:>6} | {s['net_sharpe']:>10.4f} | {s['mean_turnover']:>9.4%}")
    print(f"conditioned IL turnover: {il_turnover:.4%}")
    chosen = kappa_matching_turnover({k: s["mean_turnover"] for k, s in scores.items()}, il_turnover)
    print(f"chosen kappa (turnover match): {chosen}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kappas", type=float, nargs="+", default=list(DEFAULT_KAPPAS),
                        help="candidate adjustment speeds in (0, 1]")
    main(tuple(parser.parse_args().kappas))
