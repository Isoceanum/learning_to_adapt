TF→Torch Parity Notes

- Core framework: Replaced TensorFlow 1.x graph/session code with PyTorch 2.x eager modules.

- Initializers:
  - TensorFlow `tf.contrib.layers.xavier_initializer()` → PyTorch `nn.init.xavier_uniform_` for all `nn.Linear` weights; biases initialized to zeros.

- Activations:
  - Mapping preserved via names: `relu`, `tanh`, `sigmoid`, `softmax` (dim=-1), `swish` (PyTorch `nn.SiLU`).

- Optimizer:
  - TF `AdamOptimizer(learning_rate)` → PyTorch `optim.Adam(params, lr=learning_rate)` with default betas/eps matching TF defaults.

- Training loop:
  - TF `sess.run(train_op)` per batch → PyTorch loop: forward → MSE loss → `loss.backward()` → `optimizer.step()` → `optimizer.zero_grad()`.
  - Validation and early stopping use identical moving-average logic and stopping criterion as TF code.

- Data pipeline:
  - TF `tf.data` batching/shuffling replaced with NumPy index shuffling each epoch and manual batching to preserve simple semantics.

- Numerics:
  - Use `float32` throughout. Explicit device handling via `torch.device('cuda' if available else 'cpu')` and `torch.no_grad()` for inference.

- Determinism:
  - `utils.utils.set_seed` now seeds Python, NumPy, and Torch; sets cuDNN deterministic flags.

- Checkpointing/logging:
  - Existing logger kept (stdout/log/csv). TensorBoard writer (TF) is unused by default scripts; no behavior change needed.

- Interfaces unchanged:
  - `MLPDynamicsModel.fit/predict` signatures and run scripts’ CLI and defaults are preserved.

