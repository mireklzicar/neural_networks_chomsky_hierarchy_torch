# Copyright 2024 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Training loop for length generalization experiments."""

import dataclasses
import functools
import random
from typing import Any, Callable, Mapping, Optional

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import tqdm

from nnch.experiments import curriculum as curriculum_lib
from nnch.experiments import range_evaluation
from nnch.tasks import task as task_lib


_LossMetrics = Optional[Mapping[str, torch.Tensor]]
_LossFn = Callable[[torch.Tensor, torch.Tensor], tuple[float, _LossMetrics]]
_AccuracyFn = Callable[[torch.Tensor, torch.Tensor], float]
_ModelApplyFn = Callable[..., torch.Tensor]
_MAX_RNGS_RESERVE = 50000


@dataclasses.dataclass
class ClassicTrainingParams:
  """Parameters needed to train classical architectures."""
  seed: int  # Used to sample during forward pass (e.g. from final logits).
  model_init_seed: int  # Used to initialize model parameters.
  training_steps: int
  log_frequency: int

  task: task_lib.GeneralizationTask
  length_curriculum: curriculum_lib.Curriculum
  batch_size: int

  model: nn.Module
  loss_fn: Callable[[torch.Tensor, torch.Tensor], tuple[float, _LossMetrics]]
  learning_rate: float
  test_model: Optional[nn.Module] = None
  max_grad_norm: float = 1.
  is_autoregressive: bool = False

  compute_full_range_test: bool = False
  range_test_total_batch_size: int = 512
  range_test_sub_batch_size: int = 64
  max_range_test_length: int = 100

  accuracy_fn: Optional[Callable[[torch.Tensor, torch.Tensor],
                                 torch.Tensor]] = None


def _apply_loss_and_metrics_fn(
    model: nn.Module,
    batch: task_lib.Batch,
    loss_fn: _LossFn,
    accuracy_fn: _AccuracyFn,
    is_autoregressive: bool = False,
) -> tuple[float, tuple[_LossMetrics, float]]:
  """Computes the model output and applies the loss function.

  Depending on whether a model is autoregressive or not, it will have a
  different number of input parameters (i.e., autoregressive models also require
  the targets as an input).

  Args:
    model: The PyTorch model.
    batch: The data (consists of both inputs and outputs).
    loss_fn: A function that computes the loss for a batch of logits and labels.
    accuracy_fn: A function that computes the accuracy for a batch of logits and
      labels.
    is_autoregressive: Whether the model is autoregressive or not.

  Returns:
    The loss of the model for the batch of data, extra loss metrics and the
    accuracy, if accuracy_fn is not None.
  """
  # Get input length from the batch
  input_length = batch["input"].shape[1]
  
  if is_autoregressive:
    # For autoregressive models, we need to implement specific logic
    # This is a simplified version - may need more work for full compatibility
    if hasattr(model, 'forward') and 'input_length' in model.forward.__code__.co_varnames:
      outputs = model(batch["input"], input_length)
    else:
      outputs = model(batch["input"])
  else:
    # Check if model expects input_length parameter
    if hasattr(model, 'forward') and 'input_length' in model.forward.__code__.co_varnames:
      outputs = model(batch["input"], input_length)
    else:
      outputs = model(batch["input"])

  loss, loss_metrics = loss_fn(outputs, batch["output"])
  if accuracy_fn is not None:
    accuracy = accuracy_fn(outputs, batch["output"])
  else:
    accuracy = None
  return loss, (loss_metrics, accuracy)


def _update_parameters(
    model: nn.Module,
    batch: task_lib.Batch,
    loss_fn: _LossFn,
    accuracy_fn: _AccuracyFn,
    optimizer: optim.Optimizer,
    max_grad_norm: float = 1.0,
    is_autoregressive: bool = False,
) -> tuple[float, _LossMetrics, float]:
  """Applies a single SGD update step to the model parameters.

  Args:
    model: The PyTorch model.
    batch: The data (consists of both inputs and outputs).
    loss_fn: A function that computes the loss for a batch of logits and labels.
    accuracy_fn: A function that computes the accuracy for a batch of logits and
      labels.
    optimizer: PyTorch optimizer.
    max_grad_norm: Maximum gradient norm for clipping.
    is_autoregressive: Whether the model is autoregressive or not.

  Returns:
    The loss, loss metrics and accuracy.
  """
  model.train()
  optimizer.zero_grad()
  
  loss, (metrics, accuracy) = _apply_loss_and_metrics_fn(
      model, batch, loss_fn, accuracy_fn, is_autoregressive)
  
  loss.backward()
  
  # Gradient clipping
  torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
  
  optimizer.step()
  
  return float(loss), metrics, accuracy


class TrainingWorker:
  """Training worker."""

  def __init__(self,
               training_params: ClassicTrainingParams,
               use_tqdm: bool = False):
    """Initializes the worker.

    Args:
      training_params: The training parameters.
      use_tqdm: Whether to add a progress bar to stdout.
    """
    self._training_params = training_params
    self._use_tqdm = use_tqdm

  def run(
      self,
  ) -> tuple[
      list[Mapping[str, Any]], Optional[list[Mapping[str, Any]]], nn.Module
  ]:
    """Trains the model with the provided config.

    Returns:
      Results (various training and validation metrics), trained model.
    """
    training_params = self._training_params

    # Set random seeds
    random.seed(training_params.seed)
    np.random.seed(training_params.seed)
    torch.manual_seed(training_params.seed)
    
    # Create NumPy random generator for sampling batches
    rng = np.random.default_rng(training_params.seed)

    results = []
    model = training_params.model
    task = training_params.task
    length_curriculum = training_params.length_curriculum

    # Create PyTorch optimizer
    optimizer = optim.Adam(model.parameters(), lr=training_params.learning_rate)

    # Initialize model with dummy batch
    dummy_batch = task.sample_batch(
        rng, length=10, batch_size=training_params.batch_size)
    
    # Move model to appropriate device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    # Convert NumPy arrays to PyTorch tensors and move to device
    for key, value in dummy_batch.items():
      if isinstance(value, np.ndarray):
        value = np.ascontiguousarray(value)
        tensor = torch.from_numpy(value).float()
        dummy_batch[key] = tensor
      else:
        dummy_batch[key] = value
      dummy_batch[key] = dummy_batch[key].to(device)

    steps = range(training_params.training_steps + 1)
    if self._use_tqdm:
      steps = tqdm.tqdm(steps)
    for step in steps:
      # Sample sequence length from curriculum
      length = length_curriculum.sample_sequence_length(step)
      
      # Sample training batch
      train_batch = task.sample_batch(
          rng, length=length, batch_size=training_params.batch_size)
      
      # Convert NumPy arrays to PyTorch tensors and move to device
      for key, value in train_batch.items():
        if isinstance(value, np.ndarray):
          value = np.ascontiguousarray(value)
          tensor = torch.from_numpy(value).float()
          train_batch[key] = tensor
        else:
          train_batch[key] = value
        train_batch[key] = train_batch[key].to(device)
      
      # Update parameters
      train_loss, train_metrics, train_accuracy = _update_parameters(
          model=model,
          batch=train_batch,
          loss_fn=training_params.loss_fn,
          accuracy_fn=training_params.accuracy_fn,
          optimizer=optimizer,
          max_grad_norm=training_params.max_grad_norm,
          is_autoregressive=training_params.is_autoregressive)

      log_freq = training_params.log_frequency
      if (log_freq > 0) and (step % log_freq == 0):
        log_data = {
            "step": step,
            "train_loss": float(train_loss),
        }
        if training_params.accuracy_fn is not None:
          log_data["train_accuracy"] = float(train_accuracy) if train_accuracy is not None else 0.0
        if train_metrics:
          for key, value in train_metrics.items():
            log_data[".".join(["train_metrics", key])] = float(value) if torch.is_tensor(value) else value
        results.append(log_data)

    eval_results = None
    if training_params.compute_full_range_test:
      eval_params = range_evaluation.EvaluationParams(
          model=training_params.test_model or model,
          accuracy_fn=training_params.accuracy_fn,
          sample_batch=task.sample_batch,
          max_test_length=training_params.max_range_test_length,
          total_batch_size=training_params.range_test_total_batch_size,
          sub_batch_size=training_params.range_test_sub_batch_size,
          is_autoregressive=training_params.is_autoregressive,
      )
      eval_results = range_evaluation.range_evaluation(
          eval_params, use_tqdm=False)

    return results, eval_results, model
