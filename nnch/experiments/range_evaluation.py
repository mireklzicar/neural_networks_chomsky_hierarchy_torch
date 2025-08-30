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

"""Evaluation of a network on sequences of different lengths."""

import dataclasses
import random
from typing import Any, Callable, Mapping

from absl import logging
import torch
import torch.nn as nn
import numpy as np
import tqdm


_Batch = Mapping[str, torch.Tensor]


@dataclasses.dataclass
class EvaluationParams:
  """The parameters used for range evaluation of networks."""
  model: nn.Module

  accuracy_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
  sample_batch: Callable[[np.random.Generator, int, int], _Batch]

  max_test_length: int
  total_batch_size: int
  sub_batch_size: int  # We use this to avoid memory overflow.

  is_autoregressive: bool = False


def range_evaluation(
    eval_params: EvaluationParams,
    use_tqdm: bool = False,
) -> list[Mapping[str, Any]]:
  """Evaluates the model on longer, never seen strings and log the results.

  Args:
    eval_params: The evaluation parameters, see above.
    use_tqdm: Whether to use a progress bar with tqdm.

  Returns:
    The list of dicts containing the accuracies.
  """
  model = eval_params.model
  model.eval()

  random.seed(1)
  np.random.seed(1)
  torch.manual_seed(1)
  
  rng = np.random.default_rng(1)

  device = next(model.parameters()).device

  results = []
  lengths = range(1, eval_params.max_test_length + 1)
  if use_tqdm:
    lengths = tqdm.tqdm(lengths)
  for length in lengths:
    sub_accuracies = []
    with torch.no_grad():
      for _ in range(eval_params.total_batch_size // eval_params.sub_batch_size):
        batch = eval_params.sample_batch(
            rng, eval_params.sub_batch_size, length)

        # Convert NumPy arrays to PyTorch tensors and move to device
        for key in batch:
          if isinstance(batch[key], np.ndarray):
            batch[key] = torch.from_numpy(batch[key]).float()
          batch[key] = batch[key].to(device)

        if eval_params.is_autoregressive:
          # For autoregressive models, implement sampling logic
          # This is a simplified version - may need more work for full compatibility
          outputs = model(batch['input'])
        else:
          outputs = model(batch['input'])

        sub_accuracies.append(
            float(torch.mean(eval_params.accuracy_fn(outputs, batch['output']))))
    log_data = {
        'length': length,
        'accuracy': np.mean(sub_accuracies),
    }
    logging.info(log_data)
    results.append(log_data)
  return results
