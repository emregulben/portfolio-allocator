"""Conventional MLP baseline for the diffusion policy.

The MLP sees the same inputs as the diffusion policy (60-day mean and
covariance, plus the current holdings when conditioned), has the same width
and depth, and maps its output through the same feasibility rule. It differs
only in how it produces the portfolio: one forward pass trained with a squared
error to the expert's weights, instead of iterative denoising.

It offers the same interface as PortDiff (forward returns the training loss,
sample returns feasible weights), so the existing trainer and evaluation code
run it unchanged.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from agents.diffusion import map_to_feasible_portfolio, mean_cov_features


class MeanCovMLPPolicy(nn.Module):
    """Predicts the portfolio weights in one step from the rolling mean and covariance."""

    def __init__(
        self,
        n_assets: int,
        action_dim: int,
        hidden_dim: int = 1024,
        condition_on_prev_weights: bool = False,
        max_weight: float = 0.20,
    ):
        super().__init__()
        self.condition_on_prev_weights = condition_on_prev_weights
        self.max_weight = max_weight

        features_dim = n_assets + n_assets * n_assets
        self.feature_norm = nn.BatchNorm1d(features_dim, eps=1e-10)
        in_dim = features_dim + (action_dim if condition_on_prev_weights else 0)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, action_dim),
        )

    def raw_weights(self, state: torch.Tensor, prev_weights: torch.Tensor | None = None) -> torch.Tensor:
        """Network output before the feasibility rule."""
        features = mean_cov_features(state)
        # Batch normalization needs more than one sample in training mode.
        if features.shape[0] > 1 or not self.training:
            features = self.feature_norm(features)
        if self.condition_on_prev_weights:
            if prev_weights is None:
                raise ValueError("the conditioned policy needs prev_weights (the current holdings)")
            features = torch.cat([features, prev_weights], dim=-1)
        return self.net(features)

    def forward(
        self, state: torch.Tensor, action_clean: torch.Tensor, prev_weights: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Training loss: mean squared error between the raw output and the expert's weights."""
        return F.mse_loss(self.raw_weights(state, prev_weights), action_clean)

    @torch.no_grad()
    def sample(
        self,
        state: torch.Tensor,
        prev_weights: torch.Tensor | None = None,
        sampler: str = "ddim",
        initial_noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Feasible portfolio weights. sampler and initial_noise are accepted for interface
        compatibility with PortDiff and ignored: the MLP is deterministic."""
        return map_to_feasible_portfolio(self.raw_weights(state, prev_weights), max_weight=self.max_weight)


def build_mlp_policy(il_cfg: dict, n_assets: int, conditioned: bool = False) -> MeanCovMLPPolicy:
    """Builds the MLP baseline with the width of the diffusion policy (il.hidden_dim in config.yaml)."""
    return MeanCovMLPPolicy(
        n_assets=n_assets,
        action_dim=n_assets + 1,
        hidden_dim=il_cfg["hidden_dim"],
        condition_on_prev_weights=conditioned,
    )
