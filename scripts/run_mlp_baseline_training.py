"""Trains the conventional MLP baselines (unconditioned and conditioned).

Everything except the model matches the diffusion imitation policies: the same
Simulator A training markets (seeds 0 to 4) and validation markets (seeds 5 to 9),
the same expert labels, the same training settings from the il section of
config.yaml, and model selection by validation MAE to the expert.
"""
import argparse
import os
import sys

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.mlp_policy import build_mlp_policy
from agents.trainer import PortDiffTrainer
from scripts.final_il_evaluation import generate_combined_dataset
from scripts.run_conditioned_il_training import generate_conditioned_dataset, setup_simulation_environment
from simulator.logger import setup_logger

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def checkpoint_name(conditioned: bool) -> str:
    """File name of the trained MLP baseline, next to the diffusion checkpoints."""
    return "mlp_conditioned.pth" if conditioned else "mlp_unconditioned.pth"


def train_mlp_baseline(conditioned: bool, device_name: str = "cpu") -> float:
    """Trains one MLP baseline, saves it, and returns its MAE on the five test markets."""
    logger = setup_logger("MLP_Baseline_Training")
    with open(os.path.join(ROOT_DIR, "config.yaml"), "r") as f:
        config = yaml.safe_load(f)

    hmm, sim_model = setup_simulation_environment(config)
    make_dataset = generate_conditioned_dataset if conditioned else generate_combined_dataset
    train_dataset = make_dataset(config, hmm, sim_model, n_seeds=5, seed_offset=0)
    val_dataset = make_dataset(config, hmm, sim_model, n_seeds=5, seed_offset=5)

    il_cfg = config["il"]
    n_assets = len(config["data"]["stock_tickers"])
    torch.manual_seed(il_cfg["seed"])
    model = build_mlp_policy(il_cfg, n_assets, conditioned=conditioned)

    trainer = PortDiffTrainer(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        learning_rate=il_cfg["learning_rate"],
        batch_size=il_cfg["batch_size"],
        device=device_name,
    )
    label = "conditioned" if conditioned else "unconditioned"
    logger.info(f"Training {label} MLP baseline for {il_cfg['epochs']} epochs...")
    trained = trainer.train(epochs=il_cfg["epochs"])
    trained.eval()

    output_path = os.path.join(ROOT_DIR, checkpoint_name(conditioned))
    torch.save(trained.state_dict(), output_path)
    logger.info(f"Saved {label} MLP baseline to {output_path}")

    test_dataset = make_dataset(config, hmm, sim_model, n_seeds=5, seed_offset=9999)
    maes = []
    with torch.no_grad():
        for batch in DataLoader(test_dataset, batch_size=64, shuffle=False):
            batch = [b.to(trainer.device) for b in batch]
            if conditioned:
                state, prev_weights, target = batch
                weights = trained.sample(state, prev_weights=prev_weights)
            else:
                state, target = batch
                weights = trained.sample(state)
            maes.append(torch.nn.functional.l1_loss(weights, target).item())
    test_mae = float(np.mean(maes))
    logger.info(f"{label} MLP baseline test MAE (seeds 9999-10003): {test_mae:.4f}")
    return test_mae


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu",
                        help="CPU is the default: it is reproducible, and MPS fails after macOS 27.2.")
    args = parser.parse_args()
    for conditioned in (False, True):
        train_mlp_baseline(conditioned, device_name=args.device)
