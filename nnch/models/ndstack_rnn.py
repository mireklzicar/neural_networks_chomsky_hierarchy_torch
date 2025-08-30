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

"""Non-deterministic Stack RNN core.

Following the paper from DuSell et al (2020):
https://arxiv.org/abs/2010.04674

The idea is to add a non-deterministic stack extension to a recurrent neural
network to be able to simulate a machine accepting non-deterministic
context-free languages. It can be seen as an extension to the Stack-RNN
developed by Joulin et al (2015). However, it is far more complex and hard to
understand.
The non-deterministic stack is completely differentiable.

A non-deterministic Pushdown Automata (NDPDA) uses 'multiple stacks at the same
time'. The problem is that the number of possible stacks grows exponentially
with time, which makes a naive practical implementation impossible. However,
Lang et al proved in 1969, based on ideas from Context-Frees parsers like the
CYK, that a NDPDA can be simulated only using O(n³) memory, and not O(2^n).
The main idea is to reuse the content of the different stacks in a dynamic
programming manner. A stack with n values is a stack with n-1 values + an extra
value, so we can build a graph of possible stacks, which would reuse most of
the data.

Concretely, the graph is made of nodes (t, q, x) where t is a number (the time),
q is a state from a fixed, user-defined set and x is a symbol or value, also
from a finite, user-defined set. Then one path in this graph is exactly one
stack, which can simply be reconstructed by reading the value for each node
in the path. Each state q can be used as a 'branching' mechanism: the more
states, the more branching there can be and therefore the more stacks can be
used. The number of possible stacks is (#states * #symbols)^t.

To interact with this graph, ie do a push or a pop action, one uses transitions
on these nodes. For push, it is a function of the form (q1, x1) -> (q2, x2),
where q2 is the new state to go in (ie whether to branch to a new stack, or keep
the same) and x2 is the value to push. For pop, it is a function of the form
(q1, x1) -> q2, which again allows the network to choose whether to create a new
stack or not. No value should be passed there however. The functions are
modelled by transition matrices of shape (Q, S, Q, S) where Q=#states and
S=#symbols.
Once the action matrices are passed, the graph is updated. The update is done
via an internal transition matrix called gamma. This matrix is simple for the
push action (one can only push on the top of the stack, ie nodes for which t =
current timestep). It is far more complex for the pop action, as popping a value
from the current stack can completely change the structure of the graph: the
new stack after popping might be equal to a very old stack seen at the beginning
of the episode, and we must change the links accordingly. Roughly, the update
operation for gamma has a time complexity of O(Q⁴ S³ n³).
Finally, one the graph is updated via gamma, we update the probabilities of the
top of stacks, which gives us a tensor called alpha. From alpha we deduce the
average top of the stack to be sent to the agent.

As there are 3 actions (pop/push/no_op), unrolling this over
long sequences and using big batch sizes consumes too much memory and the
accelerators fail.

Notations:
  Q: number of states of the ND stack (not the number of states of the
    RNN).
  S: number of symbols which can be pushed on the stack.
  T: Sequence length.
  B: Batch size.
"""

from typing import Any, Mapping, NamedTuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

_EPSILON = 0.001


class NDStack(NamedTuple):
  """The non-deterministic stack.

  Note that alpha and top_stack depend on gamma.
  """
  gamma: torch.Tensor  # Shape (B, T, T, Q, S, Q, S)
  alpha: torch.Tensor  # Shape (B, T, Q, S)
  top_stack: torch.Tensor  # Shape (B, S)


def _update_stack(ndstack: NDStack,
                  push_actions: torch.Tensor,
                  pop_actions: torch.Tensor,
                  replace_actions: torch.Tensor,
                  timestep: int,
                  read_states: bool = True) -> NDStack:
  """Returns an updated NDStack.

  Args:
    ndstack: See above. Contains the internals needed to simulate a
      non-deterministic stack.
    push_actions: A tensor of shape (B, Q, S, Q, S).
    pop_actions: A tensor of shape (B, Q, S, Q).
    replace_actions: A tensor of shape (B, Q, S, Q, S).
    timestep: The current timestep while processing the sequence.
    read_states: Whether to read the state of the NPDA as well.
  """
  stack_size = ndstack.gamma.shape[2]
  mask = torch.zeros((stack_size, stack_size))
  mask[timestep - 1, timestep] = 1
  new_push_gamma_t = torch.einsum('bqxry,tT->btTqxry', push_actions,
                                mask)[:, :, timestep]

  index_k = torch.arange(start=0, stop=stack_size).unsqueeze(0).repeat(stack_size, 1)
  index_i = index_k.T
  timestep_arr = torch.full((stack_size, stack_size), timestep)
  index_mask = torch.logical_and(index_k > index_i, index_k < timestep_arr - 1)
  
  index_mask = torch.einsum('tT,bqxry->btTqxry', index_mask.float(),
                          torch.ones_like(push_actions))
  new_pop_gamma_t = torch.einsum(
      'bikqxuy,bkuysz,bszr->biqxry',
      index_mask * ndstack.gamma,
      ndstack.gamma[:, :, timestep - 1],
      pop_actions,
  )

  new_replace_gamma_t = torch.einsum('biqxsz,bszry->biqxry',
                                   ndstack.gamma[:, :,
                                                 timestep - 1], replace_actions)

  new_gamma = ndstack.gamma.clone()
  new_gamma[:, :, timestep] = new_replace_gamma_t + new_pop_gamma_t + new_push_gamma_t

  alpha_t = torch.einsum('biqx,biqxry->bry', ndstack.alpha, new_gamma[:, :,
                                                                    timestep])
  new_alpha = ndstack.alpha.clone()
  new_alpha[:, timestep] = alpha_t


  if read_states:
    batch_size, states, symbols = alpha_t.shape
    obs = alpha_t.reshape((batch_size, states * symbols))
  else:
    obs = torch.sum(alpha_t, dim=1)

  obs = obs / (torch.sum(obs, dim=-1, keepdim=True) + _EPSILON)
  return NDStack(new_gamma, new_alpha, top_stack=obs)


# First element is the NDStack, second is the current timestep, third is the
# hidden internal state.
_NDStackRnnState = tuple[NDStack, torch.Tensor, torch.Tensor]


class NDStackRNNCore(nn.Module):
  """Core for the non-deterministic stack RNN."""

  def __init__(
      self,
      stack_symbols: int,
      stack_states: int,
      stack_size: int = 30,
      inner_core: str = 'vanilla',
      hidden_size: int = 128,
      input_size: int = 10,
      read_states: bool = False,
      name: Optional[str] = None,
      **inner_core_kwargs: Mapping[str, Any]
  ):
    """Initializes.

    Args:
      stack_symbols: The number of symbols which can be used in the stack.
      stack_states: The number of states of the non-deterministic stack.
        Corresponds to the number of branching in the graph, ie roughly n_stacks
        = stack_states ^ t.
      stack_size: The total size of the stacks. Be careful when increasing this
        value since the computation is in O(stack_size ^ 3).
      inner_core: The inner RNN core builder.
      read_states: Whether to read the states on the NPDA or only the top of the
        stack.
      name: See base class.
      **inner_core_kwargs: The arguments to be passed to the inner RNN core
        builder.
    """
    super().__init__()
    
    top_stack_size = stack_states * stack_symbols if read_states else stack_symbols
    rnn_input_size = input_size + top_stack_size

    if inner_core == 'lstm':
        self._rnn_core = nn.LSTM(rnn_input_size, hidden_size, batch_first=True)
    else:
        self._rnn_core = nn.RNN(rnn_input_size, hidden_size, batch_first=True)
    self._stack_symbols = stack_symbols
    self._stack_states = stack_states
    self._stack_size = stack_size
    self._read_states = read_states
    self._hidden_size = hidden_size

    n_push_actions = (self._stack_states * self._stack_symbols)**2
    n_pop_actions = self._stack_states**2 * self._stack_symbols
    n_replace_actions = (self._stack_states * self._stack_symbols)**2
    self._action_linear = nn.Linear(hidden_size, n_push_actions + n_pop_actions + n_replace_actions)


  def forward(
      self, inputs: torch.Tensor, prev_state: _NDStackRnnState
  ) -> tuple[torch.Tensor, _NDStackRnnState]:
    """Steps the non-deterministic stack RNN core.

    See base class docstring.

    Args:
      inputs: An input array of shape (batch_size, input_size). The time
        dimension is not included since it is an RNNCore, which is unrolled over
        the time dimension.
      prev_state: A _NDStackRnnState tuple, consisting of the previous nd-stack,
        the previous timestep and the previous state of the inner core.

    Returns:
      - output: An output array of shape (batch_size, output_size).
      - next_state: Same format as prev_state.
    """
    ndstack, timestep, old_core_state = prev_state

    # The network can always read the top of the stack.
    batch_size = ndstack.gamma.shape[0]
    inputs = torch.cat([inputs, ndstack.top_stack], dim=-1)
    
    inputs = inputs.unsqueeze(1)
    new_core_output, new_core_state = self._rnn_core(inputs, old_core_state)
    new_core_output = new_core_output.squeeze(1)


    n_push_actions = (self._stack_states * self._stack_symbols)**2
    n_pop_actions = self._stack_states**2 * self._stack_symbols
    n_replace_actions = (self._stack_states * self._stack_symbols)**2
    actions = self._action_linear(new_core_output)
    actions = F.softmax(actions, dim=-1)

    push_actions = actions[:, :n_push_actions].reshape(
        (batch_size, self._stack_states, self._stack_symbols,
         self._stack_states, self._stack_symbols))

    pop_actions = actions[:, n_push_actions:n_push_actions + n_pop_actions].reshape(
        (batch_size, self._stack_states, self._stack_symbols,
         self._stack_states))

    replace_actions = actions[:, -n_replace_actions:].reshape(
        (batch_size, self._stack_states, self._stack_symbols,
         self._stack_states, self._stack_symbols))

    new_ndstack = _update_stack(
        ndstack,
        push_actions,
        pop_actions,
        replace_actions,
        (timestep + 1)[0].item(),
        read_states=self._read_states)
    return new_core_output, (new_ndstack, timestep + 1, new_core_state)

  def initial_state(self, batch_size: Optional[int]) -> _NDStackRnnState:
    """Returns the initial state of the core, a hidden state and an empty stack."""
    # Get device from model parameters to ensure consistency
    device = next(self.parameters()).device
    
    if isinstance(self._rnn_core, nn.LSTM):
        h0 = torch.zeros(1, batch_size, self._hidden_size, device=device)
        c0 = torch.zeros(1, batch_size, self._hidden_size, device=device)
        core_state = (h0, c0)
    else:
        core_state = torch.zeros(1, batch_size, self._hidden_size, device=device)

    # Gamma, the transition matrix, is initialized to full zeros: there is no
    # connection in the graph at the beginning.
    gamma = torch.zeros(
        (batch_size, self._stack_size, self._stack_size, self._stack_states,
         self._stack_symbols, self._stack_states, self._stack_symbols), device=device)

    # Alpha is zero everywhere except for the first node, which is (0, q0, 0).
    alpha = torch.zeros(
        (batch_size, self._stack_size, self._stack_states, self._stack_symbols), device=device)
    alpha[:, 0, 0, 0] = 1

    if self._read_states:
      top_stack = torch.zeros(
          (batch_size, self._stack_states * self._stack_symbols), device=device)
    else:
      # The top of the stack is 0 as the first node contains the symbol 0.
      top_stack = torch.zeros((batch_size, self._stack_symbols), device=device)

    ndstack = NDStack(gamma, alpha, top_stack)
    return ndstack, torch.zeros((batch_size,), dtype=torch.int32, device=device), core_state
