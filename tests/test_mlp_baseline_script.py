from scripts.run_mlp_baseline_training import checkpoint_name


def test_checkpoint_names_follow_the_diffusion_files():
    assert checkpoint_name(conditioned=False) == "mlp_unconditioned.pth"
    assert checkpoint_name(conditioned=True) == "mlp_conditioned.pth"
