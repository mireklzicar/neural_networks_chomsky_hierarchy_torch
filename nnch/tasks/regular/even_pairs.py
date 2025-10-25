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

"""Compute whether the number of 01's and 10's is even."""

from typing import Optional, Union

import numpy as np
import torch
import torch.nn.functional as F

from nnch.tasks import task


class EvenPairs(task.GeneralizationTask):
  """A task with the goal of checking whether the number of 01s and 10s is even.

  The input is a binary string, composed of 0s and 1s. If the result is even,
  the class is 0, otherwise it's one.

  Examples:
    001110 -> 1 '10' and 1 '01' -> class 0
    0101001 -> 2 '10' and 3 '01' -> class 1
  """

  def sample_batch(
      self,
      rng: Optional[Union[torch.Generator, np.random.Generator, int]],
      batch_size: int,
      length: int,
  ) -> task.Batch:
    """Returns a batch of strings and the expected class."""
    # Normalize RNG to support both PyTorch and NumPy generators.
    if rng is None:
      torch_rng: Optional[torch.Generator] = None
      np_rng = np.random.default_rng()
    elif isinstance(rng, torch.Generator):
      torch_rng = rng
      np_rng = None
    elif isinstance(rng, (int, np.integer)):
      torch_rng = None
      np_rng = np.random.default_rng(int(rng))
    else:
      torch_rng = None
      np_rng = rng

    if torch_rng is not None:
      strings = torch.randint(
          low=0,
          high=2,
          size=(batch_size, length),
          generator=torch_rng,
          dtype=torch.long,
      )
    else:
      integers = np_rng.integers(0, 2, size=(batch_size, length), dtype=np.int64)
      strings = torch.from_numpy(integers).long()

    one_hot_strings = F.one_hot(strings, num_classes=2).float()
    unequal_pairs = torch.logical_xor(strings[:, :-1], strings[:, 1:])
    odd_unequal_pairs = torch.sum(unequal_pairs, dim=-1) % 2
    return {
        'input': one_hot_strings,
        'output': F.one_hot(odd_unequal_pairs, num_classes=self.output_size).float(),
    }

  @property
  def input_size(self) -> int:
    """Returns the input size for the models."""
    return 2

  @property
  def output_size(self) -> int:
    """Returns the output size for the models."""
    return 2
