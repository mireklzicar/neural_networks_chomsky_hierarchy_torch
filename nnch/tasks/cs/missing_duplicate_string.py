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

"""Predict the missing symbol in a duplicated string."""

from typing import Any

import numpy as np

from nnch.tasks import task


class MissingDuplicateString(task.GeneralizationTask):
  """A task with the goal of finding the missing symbol in a duplicated string.

  Given a binary string that is presented twice with exactly one element omitted
  (denoted by the placeholder token `2`), predict the value of that element.
  Thus, an agent trying to solve this task needs to recognize the underlying
  duplicated string to be able to produce the correct output.
  If the length is odd, the duplicated strings of length `length // 2` are
  padded with the empty token `3`.

  Examples
    01100210  ->  1   (the substring is 0110, so the missing value is 1)
    1011213   ->  0   (the subtring is 101, so the missing value is 0)
  """

  def sample_batch(
      self,
      rng: Any,
      batch_size: int,
      length: int,
  ) -> task.Batch:
    """Returns a batch of strings and the expected class."""
    # For `length == 1`, we cannot meaningfully define substrings of length
    # `length // 2`, so we arbitrarily set the inputs and outputs to `1`.
    if length == 1:
      return {
          'input': np.eye(self.input_size)[np.ones((batch_size, length), dtype=int)],
          'output': np.eye(self.output_size)[np.ones((batch_size,), dtype=int)],
      }

    # Normalize rng into a numpy Generator
    if rng is None:
      generator = np.random.default_rng()
    elif isinstance(rng, int):
      generator = np.random.default_rng(rng)
    else:
      generator = rng

    # sample half-strings
    strings = generator.integers(0, 2, size=(batch_size, length // 2), dtype=int)
    duplicated_strings = np.concatenate((strings, strings), axis=-1)

    # sample indices of the missing element
    indices = generator.integers(0, duplicated_strings.shape[1], size=(batch_size,))

    # extract outputs (the value at each index)
    output = np.array([dup[idx] for dup, idx in zip(duplicated_strings, indices)], dtype=int)

    # create masked strings with a '2' at the missing positions
    masked_strings = duplicated_strings.copy()
    for i, idx in enumerate(indices):
      masked_strings[i, idx] = 2

    # If `length` is odd, pad the strings with the empty token `3` at the end
    padding = np.full((batch_size, length % 2), fill_value=3, dtype=int)
    padded_strings = np.concatenate((masked_strings, padding), axis=-1)

    return {
        'input': np.eye(self.input_size)[padded_strings],
        'output': np.eye(self.output_size)[output]
    }

  @property
  def input_size(self) -> int:
    """Returns the input size for the models."""
    return 4

  @property
  def output_size(self) -> int:
    """Returns the output size for the models."""
    return 2
