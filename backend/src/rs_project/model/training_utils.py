"""Small training helpers shared by recommender models."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import nn


def default_device() -> str:
    """
    Purpose: Choose CUDA when available and CPU otherwise.
    Inputs: None.
    Outputs: `str` value produced by the workflow.
    """
    return "cuda" if torch.cuda.is_available() else "cpu"


def to_long(value, device) -> torch.Tensor:
    """
    Purpose: Convert values to a long tensor on the requested device.
    Inputs: `value`, `device`.
    Outputs: `torch.Tensor` value produced by the workflow.
    """
    return torch.as_tensor(value, dtype=torch.long, device=device)


def to_float(value, device) -> torch.Tensor:
    """
    Purpose: Convert values to a flattened float tensor on the requested device.
    Inputs: `value`, `device`.
    Outputs: `torch.Tensor` value produced by the workflow.
    """
    return torch.as_tensor(value, dtype=torch.float32, device=device).reshape(-1)


def to_bool(value, device) -> torch.Tensor:
    """
    Purpose: Convert values to a boolean mask tensor on the requested device.
    Inputs: `value`, `device`.
    Outputs: `torch.Tensor` value produced by the workflow.
    """
    value = torch.as_tensor(value, dtype=torch.bool, device=device)
    return value.unsqueeze(0) if value.dim() == 1 else value


def embedding_ids(value, device) -> torch.Tensor:
    """
    Purpose: Normalize embedding lookup identifiers as a one-dimensional long tensor.
    Inputs: `value`, `device`.
    Outputs: `torch.Tensor` value produced by the workflow.
    """
    return to_long(value, device).reshape(-1)


@contextmanager
def evaluating(module: nn.Module) -> Iterator[None]:
    """
    Purpose: Temporarily switch a module to eval mode and restore its prior mode.
    Inputs: `module: nn.Module`.
    Outputs: `Iterator[None]` value produced by the workflow.
    """
    was_training = module.training
    module.eval()
    try:
        yield
    finally:
        module.train(was_training)


def mlp(input_dim: int, hidden_dims, output_dim: int, dropout: float) -> nn.Sequential:
    """
    Purpose: Build a feed-forward neural network from hidden-layer dimensions.
    Inputs: `input_dim: int`, `hidden_dims`, `output_dim: int`, `dropout: float`.
    Outputs: `nn.Sequential` value produced by the workflow.
    """
    layers: list[nn.Module] = []
    prev_dim = input_dim
    for hidden_dim in hidden_dims:
        layers += [nn.Linear(prev_dim, hidden_dim), nn.ReLU()]
        if dropout:
            layers.append(nn.Dropout(dropout))
        prev_dim = hidden_dim
    layers.append(nn.Linear(prev_dim, output_dim))
    return nn.Sequential(*layers)


def reset_training_state(module) -> None:
    """
    Purpose: Initialize standard training-history fields on a model.
    Inputs: `module`.
    Outputs: None; performs the described mutation, orchestration, or side effect.
    """
    module.history = []
    module.validation_history = []
    module.best_epoch = None
    module.best_validation_loss = None
    module.stopped_epoch = None


def train_epoch(module, batches, batch_loss, optimizer) -> float:
    """
    Purpose: Run one optimizer epoch and record mean training loss.
    Inputs: `module`, `batches`, `batch_loss`, `optimizer`.
    Outputs: `float` value produced by the workflow.
    """
    module.train()
    total_loss = 0.0
    total_rows = 0
    for batch in batches:
        loss, rows = batch_loss(batch)
        if loss is None or rows == 0:
            continue
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * rows
        total_rows += rows
    mean_loss = total_loss / max(total_rows, 1)
    module.history.append(mean_loss)
    return mean_loss


def mean_batch_loss(module, batches, batch_loss) -> float:
    """
    Purpose: Evaluate mean loss over batches without gradient updates.
    Inputs: `module`, `batches`, `batch_loss`.
    Outputs: `float` value produced by the workflow.
    """
    with evaluating(module), torch.no_grad():
        total_loss = 0.0
        total_rows = 0
        for batch in batches:
            loss, rows = batch_loss(batch)
            if loss is None or rows == 0:
                continue
            total_loss += loss.item() * rows
            total_rows += rows
    return total_loss / max(total_rows, 1)


def run_training(
    module,
    epochs: int,
    train_batches,
    batch_loss,
    optimizer,
    early_stopper,
    val_batches=None,
    verbose: bool = True,
):
    """
    Purpose: Coordinate epochs, validation, early stopping, and best-state restoration.
    Inputs: `module`, `epochs: int`, `train_batches`, `batch_loss`, `optimizer`, `early_stopper`, `val_batches`, `verbose: bool`.
    Outputs: The computed value used by the caller.
    """
    for epoch in range(1, epochs + 1):
        mean_loss = train_epoch(module, train_batches(), batch_loss, optimizer)
        if finish_epoch(
            module,
            epoch,
            mean_loss,
            mean_batch_loss(module, val_batches(), batch_loss) if val_batches else None,
            early_stopper,
            verbose,
        ):
            break
    early_stopper.restore()
    return module


def finish_epoch(
    module, epoch: int, mean_loss: float, val_loss, early_stopper, verbose: bool
) -> bool:
    """
    Purpose: Record validation state, print progress, and decide whether to stop.
    Inputs: `module`, `epoch: int`, `mean_loss: float`, `val_loss`, `early_stopper`, `verbose: bool`.
    Outputs: `bool` value produced by the workflow.
    """
    should_stop = False
    if val_loss is not None:
        module.validation_history.append(val_loss)
        should_stop = early_stopper.step(epoch, val_loss)
        module.best_epoch = early_stopper.best_epoch
        module.best_validation_loss = early_stopper.best_loss

    if verbose:
        message = f"epoch={epoch} loss={mean_loss:.6f}"
        if val_loss is not None:
            message += f" val_loss={val_loss:.6f}"
        print(message)

    if should_stop:
        module.stopped_epoch = epoch
        if verbose:
            print(
                f"early_stopping=epoch_{epoch} best_epoch={early_stopper.best_epoch} "
                f"best_val_loss={early_stopper.best_loss:.6f}"
            )
    return should_stop


class EarlyStopper:

    """
    Purpose: Track validation loss and optional best-weight restoration.
    Inputs: Constructor arguments documented on `__init__`, or subclass implementations.
    Outputs: Instances of `EarlyStopper` for use in shared PyTorch training utilities.
    """
    def __init__(
        self,
        module: nn.Module,
        patience: int | None = None,
        min_delta: float = 0.0,
        restore_best: bool = True,
    ) -> None:
        """
        Purpose: Initialize `EarlyStopper` with its configuration and cached state.
        Inputs: Instance state plus `module: nn.Module`, `patience: int | None`, `min_delta: float`, `restore_best: bool`.
        Outputs: None; initializes instance attributes or test fixture state.
        """
        self.module = module
        self.patience = patience if patience is not None and patience > 0 else None
        self.min_delta = min_delta
        self.restore_best = restore_best
        self.best_loss = float("inf")
        self.best_epoch: int | None = None
        self.best_state: dict[str, torch.Tensor] | None = None
        self.bad_epochs = 0

    def step(self, epoch: int, validation_loss: float) -> bool:
        """
        Purpose: Update early-stopping state from a validation loss.
        Inputs: Instance state plus `epoch: int`, `validation_loss: float`.
        Outputs: `bool` value produced by the workflow.
        """
        if validation_loss < self.best_loss - self.min_delta:
            self.best_loss = validation_loss
            self.best_epoch = epoch
            self.best_state = {
                name: value.detach().cpu().clone()
                for name, value in self.module.state_dict().items()
            }
            self.bad_epochs = 0
            return False

        self.bad_epochs += 1
        return self.patience is not None and self.bad_epochs >= self.patience

    def restore(self) -> None:
        """
        Purpose: Restore the best recorded model weights when configured.
        Inputs: Instance or class state only; no external call arguments.
        Outputs: None; performs the described mutation, orchestration, or side effect.
        """
        if self.restore_best and self.best_state is not None:
            self.module.load_state_dict(self.best_state)
