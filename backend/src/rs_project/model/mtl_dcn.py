"""Multi-task Deep & Cross Network recommender."""

from functools import partial

import torch
from torch import nn

from .base import Recommender
from .training_utils import (
    EarlyStopper,
    default_device,
    embedding_ids,
    evaluating,
    mlp,
    reset_training_state,
    run_training,
    to_float,
    to_long,
)


class MTLDCNRecommender(nn.Module, Recommender):

    """
    Purpose: Implement a multi-task deep-and-cross recommender.
    Inputs: Constructor arguments documented on `__init__`, or subclass implementations.
    Outputs: Instances of `MTLDCNRecommender` for use in multi-task DCN recommendation modeling.
    """
    def __init__(
        self,
        categorical_cardinalities,
        dense_dim=0,
        embedding_dim=16,
        task_names=("ctr", "avd", "like_probability"),
        cross_layers=2,
        deep_dims=(128, 64),
        head_dims=(64,),
        dropout=0.1,
    ):
        """
        Purpose: Initialize `MTLDCNRecommender` with its configuration and cached state.
        Inputs: Instance state plus `categorical_cardinalities`, `dense_dim`, `embedding_dim`, `task_names`, `cross_layers`, `deep_dims`, `head_dims`, `dropout`.
        Outputs: None; initializes instance attributes or test fixture state.
        """
        super().__init__()
        self.categorical_cardinalities = dict(categorical_cardinalities)
        self.dense_dim = dense_dim
        self.task_names = tuple(task_names)

        self.embeddings = nn.ModuleDict(
            {
                name: nn.Embedding(cardinality, embedding_dim)
                for name, cardinality in self.categorical_cardinalities.items()
            }
        )

        input_dim = len(self.embeddings) * embedding_dim + dense_dim
        self.cross = CrossNetwork(input_dim, cross_layers)
        self.deep = (
            mlp(input_dim, deep_dims[:-1], deep_dims[-1], dropout) if deep_dims else nn.Identity()
        )

        shared_dim = input_dim + (deep_dims[-1] if deep_dims else input_dim)
        self.heads = nn.ModuleDict(
            {task: mlp(shared_dim, head_dims, 1, dropout) for task in self.task_names}
        )
        reset_training_state(self)

    def forward(self, features):
        """
        Purpose: Compute the neural-network forward pass for the provided tensors.
        Inputs: Instance state plus `features`.
        Outputs: The computed value used by the caller.
        """
        x = self._features(features)
        shared = torch.cat([self.cross(x), self.deep(x)], dim=-1)
        return {task: head(shared).squeeze(-1) for task, head in self.heads.items()}

    def fit(
        self,
        train_data,
        epochs=10,
        lr=5e-3,
        weight_decay=1e-4,
        loss_fns=None,
        task_weights=None,
        device=None,
        validation_data=None,
        early_stopping_patience=None,
        early_stopping_min_delta=0.0,
        restore_best_model=True,
        verbose=True,
    ):
        """
        Purpose: Train, adapt, or validate the model against the provided data interface.
        Inputs: Instance state plus `train_data`, `epochs`, `lr`, `weight_decay`, `loss_fns`, `task_weights`, `device`, `validation_data`, `early_stopping_patience`, `early_stopping_min_delta`, `restore_best_model`, `verbose`.
        Outputs: The fitted model instance, or None for interface stubs that subclasses implement.
        """
        self.to(device or default_device())
        optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)
        loss_fns = loss_fns or {}
        task_weights = task_weights or {}
        reset_training_state(self)
        early_stopper = EarlyStopper(
            self,
            patience=early_stopping_patience,
            min_delta=early_stopping_min_delta,
            restore_best=restore_best_model,
        )

        batch_loss = partial(self._batch_loss, loss_fns=loss_fns, task_weights=task_weights)
        return run_training(
            self,
            epochs,
            lambda: train_data,
            batch_loss,
            optimizer,
            early_stopper,
            (lambda: validation_data) if validation_data is not None else None,
            verbose,
        )

    def _batch_loss(self, batch, loss_fns, task_weights):
        """
        Purpose: Compute training loss and row count for one batch.
        Inputs: Instance state plus `batch`, `loss_fns`, `task_weights`.
        Outputs: The computed value used by the caller.
        """
        outputs = self(batch)
        loss = None
        rows = int(batch["user_id"].shape[0])

        for task, predictions in outputs.items():
            target = _target(batch, task, self.device)
            if target is None:
                continue
            task_key = task.lower()
            loss_fn = loss_fns.get(task) or (
                _BCE_LOSS if task_key in _BINARY_TASKS else _MSE_LOSS
            )
            loss_input = (
                _prediction_output(task, predictions)
                if task_key in _BOUNDED_REGRESSION_TASKS
                else predictions
            )
            task_loss = loss_fn(loss_input, target)
            weighted_loss = task_weights.get(task, 1.0) * task_loss
            loss = weighted_loss if loss is None else loss + weighted_loss

        if loss is None:
            raise KeyError(f"No targets found for tasks: {self.task_names}")
        return loss, rows

    @torch.no_grad()
    def predict(self, user_ids, item_ids=None, features=None, device=None):
        """
        Purpose: Produce recommendation scores or task predictions from model inputs.
        Inputs: Instance state plus `user_ids`, `item_ids`, `features`, `device`.
        Outputs: Prediction tensors, score matrices, or task-output dictionaries for the supplied inputs.
        """
        self.to(device or self.device)
        with evaluating(self):
            if isinstance(user_ids, dict) and item_ids is None:
                batch = user_ids
            elif item_ids is None and "item_id" in self.categorical_cardinalities:
                users = to_long(user_ids, self.device).reshape(-1)
                all_items = torch.arange(
                    self.categorical_cardinalities["item_id"], device=self.device
                )
                batch = _catalog_batch(
                    features,
                    user_count=len(users),
                    item_count=len(all_items),
                    dense_dim=self.dense_dim,
                )
                batch["user_id"] = users.repeat_interleave(len(all_items))
                batch["item_id"] = all_items.repeat(len(users))
                return {
                    task: _prediction_output(task, values)
                    .reshape(len(users), len(all_items))
                    .cpu()
                    for task, values in self(batch).items()
                }
            else:
                batch = dict(features or {})
                batch["user_id"] = user_ids
                batch["item_id"] = item_ids

            return {
                task: _prediction_output(task, values).cpu()
                for task, values in self(batch).items()
            }

    def _features(self, batch):
        """
        Purpose: Prepare categorical and dense tensors for DCN inference or training.
        Inputs: Instance state plus `batch`.
        Outputs: The computed value used by the caller.
        """
        pieces = []

        for name, embedding in self.embeddings.items():
            if name not in batch:
                raise KeyError(f"Missing categorical feature: {name}")
            pieces.append(embedding(embedding_ids(batch[name], self.device)))

        if self.dense_dim:
            dense = batch.get("dense", batch.get("dense_features"))
            if dense is None:
                raise KeyError("Missing dense features.")
            pieces.append(to_float(dense, self.device).reshape(-1, self.dense_dim))

        return torch.cat(pieces, dim=-1)

    @property
    def device(self):
        """
        Purpose: Return the PyTorch device that owns the model parameters.
        Inputs: Instance or class state only; no external call arguments.
        Outputs: The computed value used by the caller.
        """
        return next(self.parameters()).device


class CrossNetwork(nn.Module):
    """
    Purpose: Implement the cross feature interaction block used by DCN.
    Inputs: Constructor arguments documented on `__init__`, or subclass implementations.
    Outputs: Instances of `CrossNetwork` for use in multi-task DCN recommendation modeling.
    """
    def __init__(self, input_dim, layers):
        """
        Purpose: Initialize `CrossNetwork` with its configuration and cached state.
        Inputs: Instance state plus `input_dim`, `layers`.
        Outputs: None; initializes instance attributes or test fixture state.
        """
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(input_dim, 1, bias=False) for _ in range(layers))
        self.biases = nn.ParameterList(nn.Parameter(torch.zeros(input_dim)) for _ in range(layers))

    def forward(self, x0):
        """
        Purpose: Compute the neural-network forward pass for the provided tensors.
        Inputs: Instance state plus `x0`.
        Outputs: The computed value used by the caller.
        """
        x = x0
        for layer, bias in zip(self.layers, self.biases, strict=True):
            x = x0 * layer(x) + bias + x
        return x


MTLDCN = MTLDCNRecommender


_BCE_LOSS = nn.BCEWithLogitsLoss()
_MSE_LOSS = nn.MSELoss()

_BINARY_TASKS = {"ctr", "click", "clicked", "like", "liked", "like_probability"}
_BOUNDED_REGRESSION_TASKS = {"avd", "watch_fraction", "watch_time_fraction"}
_SIGMOID_OUTPUT_TASKS = _BINARY_TASKS | _BOUNDED_REGRESSION_TASKS


def _prediction_output(task: str, values: torch.Tensor) -> torch.Tensor:
    """
    Purpose: Apply task heads and output activations to shared DCN features.
    Inputs: `task: str`, `values: torch.Tensor`.
    Outputs: `torch.Tensor` value produced by the workflow.
    """
    return torch.sigmoid(values) if task.lower() in _SIGMOID_OUTPUT_TASKS else values


def _target(batch, task, device):
    """
    Purpose: Move one target field from a batch onto the model device.
    Inputs: `batch`, `task`, `device`.
    Outputs: The computed value used by the caller.
    """
    if task in batch:
        return to_float(batch[task], device)
    return None


def _catalog_batch(features, user_count, item_count, dense_dim):
    """
    Purpose: Expand user inputs against the full catalog feature set.
    Inputs: `features`, `user_count`, `item_count`, `dense_dim`.
    Outputs: The computed value used by the caller.
    """
    return {
        name: _expand_catalog_value(
            value,
            user_count=user_count,
            item_count=item_count,
            dense_dim=dense_dim if name in {"dense", "dense_features"} else None,
        )
        for name, value in dict(features or {}).items()
    }


def _expand_catalog_value(value, user_count, item_count, dense_dim=None):
    """
    Purpose: Broadcast one catalog feature across all requested users.
    Inputs: `value`, `user_count`, `item_count`, `dense_dim`.
    Outputs: The computed value used by the caller.
    """
    try:
        tensor = torch.as_tensor(value)
    except (TypeError, ValueError):
        return value

    total = user_count * item_count
    if tensor.dim() == 0:
        return tensor.repeat(total)
    if dense_dim is not None and tensor.dim() == 1 and tensor.numel() == dense_dim:
        return tensor.reshape(1, dense_dim).expand(total, dense_dim)

    rows = tensor.size(0)
    if rows == total:
        return tensor
    if rows == user_count:
        return tensor.repeat_interleave(item_count, dim=0)
    if rows == item_count:
        repeats = [user_count] + [1] * (tensor.dim() - 1)
        return tensor.repeat(*repeats)
    if rows == 1:
        return tensor.expand(total, *tensor.shape[1:])
    return value
