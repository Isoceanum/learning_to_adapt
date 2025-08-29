import numpy as np
import torch

from learning_to_adapt.dynamics.mlp_dynamics import MLPDynamicsModel
from learning_to_adapt.utils.utils import set_seed


class Space:
    def __init__(self, shape):
        self.shape = shape


class DummyEnv:
    def __init__(self, obs_dim, act_dim):
        self.observation_space = Space((obs_dim,))
        self.action_space = Space((act_dim,))


def _make_synth_dataset(n=256, obs_dim=6, act_dim=3):
    rng = np.random.RandomState(0)
    obs = rng.randn(n, obs_dim).astype(np.float32)
    W = rng.randn(act_dim, obs_dim).astype(np.float32) * 0.1
    act = rng.uniform(-1, 1, size=(n, act_dim)).astype(np.float32)
    delta = np.tanh(act @ W)
    obs_next = obs + delta
    return obs, act, obs_next


def test_forward_and_train_decreases_loss():
    set_seed(42)
    obs_dim, act_dim = 6, 3
    env = DummyEnv(obs_dim, act_dim)
    model = MLPDynamicsModel(
        name='dyn', env=env, hidden_sizes=(32, 32), hidden_nonlinearity='relu',
        batch_size=64, learning_rate=1e-3, valid_split_ratio=0.2
    )

    obs, act, obs_next = _make_synth_dataset(n=256, obs_dim=obs_dim, act_dim=act_dim)

    # Compute initial loss before training
    model.compute_normalization(obs, act, obs_next)
    n_obs, n_act, n_delta = model._normalize_data(obs, act, obs_next)
    with torch.no_grad():
        inp = torch.from_numpy(np.concatenate([n_obs, n_act], axis=1))
        pred = model.model(inp)
        init_loss = torch.mean((torch.from_numpy(n_delta) - pred) ** 2).item()

    model.fit(obs, act, obs_next, epochs=20, verbose=False)

    # Compute loss after training
    n_obs, n_act, n_delta = model._normalize_data(obs, act, obs_next)
    with torch.no_grad():
        inp = torch.from_numpy(np.concatenate([n_obs, n_act], axis=1))
        pred = model.model(inp)
        final_loss = torch.mean((torch.from_numpy(n_delta) - pred) ** 2).item()

    assert final_loss <= init_loss


def test_predict_shapes():
    obs_dim, act_dim = 4, 2
    env = DummyEnv(obs_dim, act_dim)
    model = MLPDynamicsModel(
        name='dyn', env=env, hidden_sizes=(16,), hidden_nonlinearity='relu',
        batch_size=8
    )

    obs, act, obs_next = _make_synth_dataset(n=32, obs_dim=obs_dim, act_dim=act_dim)
    model.fit(obs, act, obs_next, epochs=3, verbose=False)
    preds = model.predict(obs[:5], act[:5])
    assert preds.shape == (5, obs_dim)

