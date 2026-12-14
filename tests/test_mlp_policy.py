import numpy as np
import pandas as pd
import pytest
import torch

from agents.dataset import ConditionedPortfolioDataset, PortfolioDataset
from agents.mlp_policy import MeanCovMLPPolicy, build_mlp_policy
from agents.trainer import PortDiffTrainer

N_ASSETS = 3
ACTION_DIM = N_ASSETS + 1
WINDOW = 10


def _states(batch=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return 0.01 * torch.randn(batch, WINDOW, N_ASSETS, generator=g)


def _holdings(batch=8):
    w = torch.zeros(batch, ACTION_DIM)
    w[:, -1] = 1.0
    return w


@pytest.mark.parametrize("conditioned", [False, True])
def test_sample_returns_feasible_portfolios(conditioned):
    torch.manual_seed(0)
    policy = MeanCovMLPPolicy(N_ASSETS, ACTION_DIM, hidden_dim=32, condition_on_prev_weights=conditioned).eval()
    w = policy.sample(_states(), prev_weights=_holdings() if conditioned else None)
    assert w.shape == (8, ACTION_DIM)
    torch.testing.assert_close(w.sum(dim=1), torch.ones(8))
    assert torch.all(w >= 0.0)
    assert torch.all(w[:, :-1] <= 0.20 + 1e-6)


def test_loss_is_squared_error_of_raw_output_to_expert_weights():
    torch.manual_seed(0)
    policy = MeanCovMLPPolicy(N_ASSETS, ACTION_DIM, hidden_dim=32).eval()
    state = _states()
    target = torch.full((8, ACTION_DIM), 1.0 / ACTION_DIM)
    raw = policy.raw_weights(state)
    assert policy(state, target).item() == pytest.approx(torch.mean((raw - target) ** 2).item())


def test_sampling_is_deterministic():
    torch.manual_seed(0)
    policy = MeanCovMLPPolicy(N_ASSETS, ACTION_DIM, hidden_dim=32).eval()
    state = _states()
    torch.testing.assert_close(policy.sample(state), policy.sample(state))


def test_conditioned_policy_needs_holdings():
    policy = MeanCovMLPPolicy(N_ASSETS, ACTION_DIM, hidden_dim=32, condition_on_prev_weights=True).eval()
    with pytest.raises(ValueError, match="prev_weights"):
        policy.sample(_states())


def test_conditioned_output_depends_on_holdings():
    torch.manual_seed(0)
    policy = MeanCovMLPPolicy(N_ASSETS, ACTION_DIM, hidden_dim=32, condition_on_prev_weights=True).eval()
    state = _states()
    other = torch.zeros(8, ACTION_DIM)
    other[:, 0] = 1.0
    assert not torch.allclose(policy.raw_weights(state, _holdings()), policy.raw_weights(state, other))


def test_build_uses_config_width():
    policy = build_mlp_policy({"hidden_dim": 64}, n_assets=N_ASSETS, conditioned=True)
    assert policy.condition_on_prev_weights
    assert any(isinstance(m, torch.nn.Linear) and m.out_features == 64 for m in policy.modules())


def _toy_datasets(conditioned):
    rng = np.random.default_rng(0)
    n = 120
    returns = pd.DataFrame(rng.normal(0.0, 0.01, size=(n + WINDOW, N_ASSETS)))
    weights = pd.DataFrame(np.tile([0.2, 0.1, 0.0, 0.7], (n, 1)))
    cls = ConditionedPortfolioDataset if conditioned else PortfolioDataset
    return cls(returns, weights, window_size=WINDOW), cls(returns, weights, window_size=WINDOW)


@pytest.mark.parametrize("conditioned", [False, True])
def test_existing_trainer_learns_a_constant_expert(conditioned):
    torch.manual_seed(0)
    train, val = _toy_datasets(conditioned)
    policy = MeanCovMLPPolicy(N_ASSETS, ACTION_DIM, hidden_dim=32, condition_on_prev_weights=conditioned)
    trainer = PortDiffTrainer(policy, train, val, learning_rate=1e-2, batch_size=16, device="cpu")
    _, mae_before = trainer.validate_epoch()
    trainer.train(epochs=20)
    _, mae_after = trainer.validate_epoch()
    assert mae_after < mae_before
    assert mae_after < 0.03


def test_features_are_normalized_like_the_diffusion_denoiser():
    """The MLP must normalize the mean/cov features with batch normalization, as the denoiser does."""
    torch.manual_seed(0)
    policy = MeanCovMLPPolicy(N_ASSETS, ACTION_DIM, hidden_dim=32).eval()
    assert isinstance(policy.feature_norm, torch.nn.BatchNorm1d)
    assert policy.feature_norm.num_features == N_ASSETS + N_ASSETS * N_ASSETS
    state = _states()
    before = policy.raw_weights(state)
    with torch.no_grad():
        policy.feature_norm.running_mean.fill_(5.0)
    assert not torch.allclose(before, policy.raw_weights(state))
