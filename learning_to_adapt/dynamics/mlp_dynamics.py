from collections import OrderedDict
import numpy as np
import time
import torch
import torch.nn as nn
import torch.optim as optim

from learning_to_adapt.utils.serializable import Serializable
from learning_to_adapt.logger import logger


class MLPDynamicsModel(Serializable):
    """
    Class for MLP continuous dynamics model (PyTorch implementation)
    """

    _activations = {
        None: None,
        "relu": nn.ReLU,
        "tanh": nn.Tanh,
        "sigmoid": nn.Sigmoid,
        "softmax": lambda: nn.Softmax(dim=-1),
        "swish": lambda: nn.SiLU(),
    }

    def __init__(self,
                 name,
                 env,
                 hidden_sizes=(512, 512),
                 hidden_nonlinearity='relu',
                 output_nonlinearity=None,
                 batch_size=500,
                 learning_rate=0.001,
                 normalize_input=True,
                 optimizer=optim.Adam,
                 valid_split_ratio=0.2,
                 rolling_average_persitency=0.99,
                 ):
        Serializable.quick_init(self, locals())

        torch.set_default_dtype(torch.float32)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.normalization = None
        self.normalize_input = normalize_input

        self.valid_split_ratio = valid_split_ratio
        self.rolling_average_persitency = rolling_average_persitency

        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.name = name
        self._dataset_train = None
        self._dataset_test = None

        # determine dimensionality of state and action space
        self.obs_space_dims = env.observation_space.shape[0]
        self.action_space_dims = env.action_space.shape[0]

        # Build model
        hidden_act_ctor = self._activations[hidden_nonlinearity]
        output_act_ctor = self._activations[output_nonlinearity]
        layers = []
        input_dim = self.obs_space_dims + self.action_space_dims
        last_dim = input_dim
        for hs in hidden_sizes:
            layers.append(nn.Linear(last_dim, hs))
            self._init_linear(layers[-1])
            if hidden_act_ctor is not None:
                layers.append(hidden_act_ctor() if callable(hidden_act_ctor) else hidden_act_ctor)
            last_dim = hs
        out_layer = nn.Linear(last_dim, self.obs_space_dims)
        self._init_linear(out_layer)
        if output_act_ctor is None:
            layers.append(out_layer)
        else:
            layers.append(out_layer)
            layers.append(output_act_ctor() if callable(output_act_ctor) else output_act_ctor)
        self.model = nn.Sequential(*layers).to(self.device)

        # Optimizer
        self.optimizer = optimizer(self.model.parameters(), lr=self.learning_rate)

        self._networks = [self.model]

    def _init_linear(self, linear):
        nn.init.xavier_uniform_(linear.weight)
        if linear.bias is not None:
            nn.init.zeros_(linear.bias)

    def fit(self, obs, act, obs_next, epochs=1000, compute_normalization=True,
            valid_split_ratio=None, rolling_average_persitency=None, verbose=False, log_tabular=False):


        assert obs.ndim == 2 and obs.shape[1] == self.obs_space_dims
        assert obs_next.ndim == 2 and obs_next.shape[1] == self.obs_space_dims
        assert act.ndim == 2 and act.shape[1] == self.action_space_dims

        if valid_split_ratio is None: valid_split_ratio = self.valid_split_ratio
        if rolling_average_persitency is None: rolling_average_persitency = self.rolling_average_persitency

        assert 1 > valid_split_ratio >= 0

        if (self.normalization is None or compute_normalization) and self.normalize_input:
            self.compute_normalization(obs, act, obs_next)

        if self.normalize_input:
            # normalize data
            obs, act, delta = self._normalize_data(obs, act, obs_next)
            assert obs.ndim == act.ndim == obs_next.ndim == 2
        else:
            delta = obs_next - obs

        # split into valid and test set
        obs_train, act_train, delta_train, obs_test, act_test, delta_test = train_test_split(obs, act, delta,
                                                                                             test_split_ratio=valid_split_ratio)
        if self._dataset_test is None:
            self._dataset_test = dict(obs=obs_test, act=act_test, delta=delta_test)
            self._dataset_train = dict(obs=obs_train, act=act_train, delta=delta_train)
        else:
            self._dataset_test['obs'] = np.concatenate([self._dataset_test['obs'], obs_test])
            self._dataset_test['act'] = np.concatenate([self._dataset_test['act'], act_test])
            self._dataset_test['delta'] = np.concatenate([self._dataset_test['delta'], delta_test])

            self._dataset_train['obs'] = np.concatenate([self._dataset_train['obs'], obs_train])
            self._dataset_train['act'] = np.concatenate([self._dataset_train['act'], act_train])
            self._dataset_train['delta'] = np.concatenate([self._dataset_train['delta'], delta_train])

        valid_loss_rolling_average = None
        epoch_times = []

        """ ------- Looping over training epochs ------- """
        for epoch in range(epochs):
            # preparations for recording training stats
            batch_losses = []
            t0 = time.time()

            # Build DataLoader each epoch to preserve shuffling semantics
            train_obs = self._dataset_train['obs']
            train_act = self._dataset_train['act']
            train_delta = self._dataset_train['delta']
            dataset_size = train_obs.shape[0]
            indices = np.arange(dataset_size)
            np.random.shuffle(indices)
            # Iterate over batches
            for start in range(0, dataset_size, self.batch_size):
                end = min(start + self.batch_size, dataset_size)
                batch_idx = indices[start:end]
                obs_batch = torch.from_numpy(train_obs[batch_idx]).to(self.device)
                act_batch = torch.from_numpy(train_act[batch_idx]).to(self.device)
                delta_batch = torch.from_numpy(train_delta[batch_idx]).to(self.device)

                nn_input = torch.cat([obs_batch, act_batch], dim=1)
                pred = self.model(nn_input)
                loss = torch.mean((delta_batch - pred) ** 2)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                batch_losses.append(loss.detach().cpu().item())

            # Validation on full test set
            obs_test = torch.from_numpy(self._dataset_test['obs']).to(self.device)
            act_test = torch.from_numpy(self._dataset_test['act']).to(self.device)
            delta_test = torch.from_numpy(self._dataset_test['delta']).to(self.device)
            with torch.no_grad():
                nn_input = torch.cat([obs_test, act_test], dim=1)
                pred = self.model(nn_input)
                valid_loss = torch.mean((delta_test - pred) ** 2).detach().cpu().item()

            if valid_loss_rolling_average is None:
                valid_loss_rolling_average = 1.5 * valid_loss
                valid_loss_rolling_average_prev = 2 * valid_loss
                if valid_loss < 0:
                    valid_loss_rolling_average = valid_loss / 1.5
                    valid_loss_rolling_average_prev = valid_loss / 2

            valid_loss_rolling_average = rolling_average_persitency * valid_loss_rolling_average + \
                                          (1.0 - rolling_average_persitency) * valid_loss

            if verbose:
                logger.log(
                    "Training DynamicsModel - finished epoch %i --train loss: %.4f  valid loss: %.4f  valid_loss_mov_avg: %.4f  epoch time: %.2f"
                    % (epoch, np.mean(batch_losses), valid_loss, valid_loss_rolling_average, time.time() - t0)
                )

            if valid_loss_rolling_average_prev < valid_loss_rolling_average or epoch == epochs - 1:
                logger.log('Stopping Training of Model since its valid_loss_rolling_average decreased')
                break
            valid_loss_rolling_average_prev = valid_loss_rolling_average

        """ ------- Tabular Logging ------- """
        if log_tabular:
            logger.logkv('AvgModelEpochTime', np.mean(epoch_times))
            logger.logkv('Epochs', epoch)

    def predict(self, obs, act):
        assert obs.shape[0] == act.shape[0]
        assert obs.ndim == 2 and obs.shape[1] == self.obs_space_dims
        assert act.ndim == 2 and act.shape[1] == self.action_space_dims

        obs_original = obs

        if self.normalize_input:
            obs, act = self._normalize_data(obs, act)
            with torch.no_grad():
                nn_input = torch.from_numpy(np.concatenate([obs, act], axis=1)).to(self.device)
                delta = self.model(nn_input).cpu().numpy()
            delta = denormalize(delta, self.normalization['delta'][0], self.normalization['delta'][1])
        else:
            with torch.no_grad():
                nn_input = torch.from_numpy(np.concatenate([obs, act], axis=1)).to(self.device)
                delta = self.model(nn_input).cpu().numpy()

        assert delta.ndim == 2

        pred_obs = obs_original + delta

        return pred_obs

    # TF data input fn removed in PyTorch version

    def _normalize_data(self, obs, act, obs_next=None):
        obs_normalized = normalize(obs, self.normalization['obs'][0], self.normalization['obs'][1])
        actions_normalized = normalize(act, self.normalization['act'][0], self.normalization['act'][1])

        if obs_next is not None:
            delta = obs_next - obs
            deltas_normalized = normalize(delta, self.normalization['delta'][0], self.normalization['delta'][1])
            return obs_normalized, actions_normalized, deltas_normalized
        else:
            return obs_normalized, actions_normalized

    def compute_normalization(self, obs, act, obs_next):
        assert obs.shape[0] == obs_next.shape[0] == act.shape[0]
        delta = obs_next - obs
        assert delta.ndim == 2 and delta.shape[0] == obs_next.shape[0]

        # store means and std in dict
        self.normalization = OrderedDict()
        self.normalization['obs'] = (np.mean(obs, axis=0), np.std(obs, axis=0))
        self.normalization['delta'] = (np.mean(delta, axis=0), np.std(delta, axis=0))
        self.normalization['act'] = (np.mean(act, axis=0), np.std(act, axis=0))


def normalize(data_array, mean, std):
    return (data_array - mean) / (std + 1e-10)


def denormalize(data_array, mean, std):
    return data_array * (std + 1e-10) + mean


def train_test_split(obs, act, delta, test_split_ratio=0.2):
    assert obs.shape[0] == act.shape[0] == delta.shape[0]
    dataset_size = obs.shape[0]
    indices = np.arange(dataset_size)
    np.random.shuffle(indices)
    split_idx = int(dataset_size * (1-test_split_ratio))

    idx_train = indices[:split_idx]
    idx_test = indices[split_idx:]
    assert len(idx_train) + len(idx_test) == dataset_size

    return obs[idx_train, :], act[idx_train, :], delta[idx_train, :], \
           obs[idx_test, :], act[idx_test, :], delta[idx_test, :]
