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

"""Modular arithmetic without brackets.

Note this allows to generate samples using a jittable function, and is therefore
much faster than its 'brackets' counterpart, which requires to simulate the full
CF grammar, non-jittable.
"""

import functools
from typing import Optional, Sequence

import numpy as np

from nnch.tasks import task

# Public as this may be used to encode/decode strings of numbers/symbols.
OP_BY_CHARACTER = {'+': 0, '-': 1, '*': 2, '_': 3}


def _replace_subtractions(expression: np.ndarray, modulus: int) -> np.ndarray:
  """Replaces subtractions in an expression by additions with the inverse.

  e.g. the expression [1, -, 3] results in [1, +, -3].

  Args:
    expression: Encoded expression (a 1D array of integers) in which to replace
      subtractions.
    modulus: The modulus to use for the modular arithmetic.

  Returns:
    The expression with all subtractions replaced by additions with the inverse.
  """
  if expression.size < 2:
    return expression.copy()

  expr = expression.copy().astype(int)
  # operator positions are odd indices
  op_positions = np.arange(1, expr.shape[0], 2)
  for pos in op_positions:
    if expr[pos] == modulus + OP_BY_CHARACTER['-']:
      # replace operator with plus
      expr[pos] = modulus + OP_BY_CHARACTER['+']
      # invert the following residual (number) modulo modulus
      if pos + 1 < expr.shape[0]:
        expr[pos + 1] = (-int(expr[pos + 1])) % modulus
  return expr


def _perform_multiplications(expression: np.ndarray,
                             modulus: int) -> np.ndarray:
  """Performs all multiplications in an expression containing only + and *.

  This is done at fixed length and the result is zero-padded to achieve this.
  Since the result of performing multiplications is an expression containing
  only + operators, the operators are dropped from the output. For example, the
  expression [1, +, 3, *, 4] results in [1, 12, 0].

  Args:
    expression: Encoded expression in which to perform multiplications.
    modulus: The modulus to use for the modular arithmetic.

  Returns:
    An array with the results of the multiplications (potentially zero-padded).
  """
  # numbers are at even indices
  numbers = [int(x) for x in expression[::2]]
  # operators between numbers
  ops = [int(x) for x in expression[1::2]]
  results = []
  current_prod = 1
  for i, num in enumerate(numbers):
    current_prod = (current_prod * num) % modulus
    # if last number or the operator after current number is plus, flush product
    if i == len(numbers) - 1 or ops[i] == modulus + OP_BY_CHARACTER['+']:
      results.append(current_prod)
      current_prod = 1
  # Pad with zeros up to maximum possible number of terms
  maximum_term_number = len(numbers)
  padded = np.zeros((maximum_term_number,), dtype=int)
  padded[:len(results)] = np.array(results, dtype=int)
  return padded


def _replace_blanks(expression: np.ndarray, modulus: int) -> np.ndarray:
  """Replaces blank symbols in expression with either `+` or `0`.

  Depending on whether the blank symbol is at the position of an operator or a
  residual, the blank symbol is replaced with a `+` operator or a `0`.

  Args:
    expression: Encoded expression in which to replace blank symbols.
    modulus: The modulus to use for the modular arithmetic.

  Returns:
    An array with blank symbols replaced by either `+` or `0`.
  """
  expr = expression.copy().astype(int)
  mask = (expr == OP_BY_CHARACTER['_'] + modulus)
  # operator positions are odd indices
  for idx in range(expr.shape[0]):
    if not mask[idx]:
      continue
    if idx % 2 == 1:
      # operator position -> replace with plus
      expr[idx] = OP_BY_CHARACTER['+'] + modulus
    else:
      # residual position -> replace with zero
      expr[idx] = 0
  return expr


def _evaluate_expression(expression: np.ndarray, modulus: int) -> np.ndarray:
  """Returns the result of evaluating a modular arithmetic expression."""
  expression = _replace_blanks(expression, modulus)
  expression = _replace_subtractions(expression, modulus)
  additive_terms = _perform_multiplications(expression, modulus)
  return np.sum(additive_terms) % modulus


class ModularArithmetic(task.GeneralizationTask):
  """A task with the goal of reducing a simple arithmetic expression.

  The input is a string, composed of numbers (in {0, ..., modulus-1}), and
  operators (in {+, -, *}). The output is the reduced value of this expression,
  which is also in {0, ..., modulus-1}.

  Examples (modulo 5):
    1 + 2 * 3 = 2
    1 - 1 - 1 = 4
    0 * 1 + 4 * 3 - 2 = 0

  Note that the input strings are always of odd length.
  """

  def __init__(
    self,
    modulus: int = 5,
     operators: Optional[Sequence[str]] = None,
  ) -> None:
    """Initializes the modular arithmetic task.

    Args:
      modulus: The modulus used for the computation. We use 5 in the paper.
      operators: Operators to be used in the sequences. By default it's None,
        meaning all operators available are used.
    """
    self._modulus = modulus
    if operators is None:
      operators = ('+', '*', '-')
    # store operators as a concrete list of integer encodings
    self._operators = [OP_BY_CHARACTER[op] for op in operators]

  def sample_batch(
      self,
      rng: Optional[np.random.Generator],
      batch_size: int,
      length: int,
  ) -> task.Batch:
    """Returns a batch of modular arithmetic expressions and their labels.

    Args:
      rng: A numpy random Generator or seed or None.
      batch_size: The size of the batch returned.
      length: The length of the sequence. As this length must be odd for the
        modular arithmetic dataset, if it's not, we force it to be by
        subtracting one to the length passed.
    """
    # Subtracting one to the length if it's not odd already.
    if length % 2 != 1:
      length -= 1

    # Normalize rng into numpy Generator
    if rng is None:
      gen = np.random.default_rng()
    elif isinstance(rng, (int, np.integer)):
      gen = np.random.default_rng(int(rng))
    else:
      gen = rng

    # remainders are the numeric residues at even positions
    remainders = gen.integers(0, self._modulus, size=(batch_size, length // 2 + 1))
    ops = self._modulus + np.array(self._operators, dtype=int)

    operations = gen.choice(ops, size=(batch_size, length // 2))
    # Build expressions: interleave remainders and operations
    expressions = np.empty((batch_size, length), dtype=int)
    expressions[:, ::2] = remainders
    expressions[:, 1::2] = operations

    # Evaluate each expression
    evaluate = functools.partial(_evaluate_expression, modulus=self._modulus)
    labels = np.array([evaluate(expr) for expr in expressions])
    labels_one_hot = np.eye(self._modulus)[labels]
    one_hot_expressions = np.eye(self.input_size)[expressions]
    return {'input': one_hot_expressions, 'output': labels_one_hot}

  @property
  def input_size(self) -> int:
    """Returns the input size for the models."""
    return self._modulus + len(OP_BY_CHARACTER)

  @property
  def output_size(self) -> int:
    """Returns the output size for the models."""
    return self._modulus
