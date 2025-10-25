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

"""Example script to train and evaluate a network."""

from absl import app
from absl import flags
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from nnch.experiments import constants
from nnch.experiments import curriculum as curriculum_lib
from nnch.experiments import training
from nnch.experiments import utils

_BATCH_SIZE = flags.DEFINE_integer(
    'batch_size',
    default=128,
    help='Training batch size.',
    lower_bound=1,
)
_SEQUENCE_LENGTH = flags.DEFINE_integer(
    'sequence_length',
    default=40,
    help='Maximum training sequence length.',
    lower_bound=1,
)
_TASK = flags.DEFINE_string(
    'task',
    default='even_pairs',
    help='Length generalization task (see `constants.py` for other tasks).',
)
_ARCHITECTURE = flags.DEFINE_string(
    'architecture',
    default='tape_rnn',
    help='Model architecture (see `constants.py` for other architectures).',
)
_TRAINING_STEPS = flags.DEFINE_integer(
    'training_steps',
    default=10_000,
    help='Number of training steps to run.',
    lower_bound=0,
)


_IS_AUTOREGRESSIVE = flags.DEFINE_boolean(
    'is_autoregressive',
    default=False,
    help='Whether to use autoregressive sampling or not.',
)
_COMPUTATION_STEPS_MULT = flags.DEFINE_integer(
    'computation_steps_mult',
    default=0,
    help=(
        'The amount of computation tokens to append to the input tape (defined'
        ' as a multiple of the input length)'
    ),
    lower_bound=0,
)
_COMPUTE_FULL_RANGE_TEST = flags.DEFINE_boolean(
    'compute_full_range_test',
    default=True,
    help='Whether to run the full range evaluation after training.',
)
# The architecture parameters depend on the architecture, so we cannot define
# them as via flags. See `constants.py` for the required values.
_ARCHITECTURE_PARAMS = {
    'hidden_size': 256,
    'memory_cell_size': 8,
    'memory_size': 40,
}


def main(unused_argv) -> None:
  # Create the task.
  curriculum = curriculum_lib.UniformCurriculum(
      values=list(range(1, _SEQUENCE_LENGTH.value + 1))
  )
  task = constants.TASK_BUILDERS[_TASK.value]()

  # Create the model.
  single_output = task.output_length(10) == 1
  
  # Create models based on architecture
  if _ARCHITECTURE.value == 'lstm':
    from nnch.models.rnn import make_rnn
    model_fn = make_rnn(
        output_size=task.output_size,
        rnn_core="lstm",
        return_all_outputs=not single_output,
        input_size=task.input_size,
        **_ARCHITECTURE_PARAMS,
    )
    model = model_fn.model
  elif _ARCHITECTURE.value == 'rnn':
    from nnch.models.rnn import make_rnn
    model_fn = make_rnn(
        output_size=task.output_size,
        rnn_core="vanilla",
        return_all_outputs=not single_output,
        input_size=task.input_size,
        **_ARCHITECTURE_PARAMS,
    )
    model = model_fn.model
  elif _ARCHITECTURE.value == 'tape_rnn':
    from nnch.models.rnn import make_rnn
    from nnch.models.tape_rnn import TapeInputLengthJumpCore
    model_fn = make_rnn(
        output_size=task.output_size,
        rnn_core=TapeInputLengthJumpCore(
            memory_cell_size=_ARCHITECTURE_PARAMS['memory_cell_size'],
            memory_size=_ARCHITECTURE_PARAMS['memory_size'],
            hidden_size=_ARCHITECTURE_PARAMS['hidden_size'],
            input_size=task.input_size,
        ),
        return_all_outputs=not single_output,
        input_size=task.input_size,
        **_ARCHITECTURE_PARAMS,
    )
    model = model_fn.model
  else:
    # For other architectures, fall back to basic LSTM with proper tuple handling
    class LSTMWrapper(nn.Module):
      def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.linear = nn.Linear(hidden_size, output_size)
        
      def forward(self, x, input_length=1):
        output, _ = self.lstm(x)  # Extract only the output, ignore hidden states
        output = F.relu(output)
        return self.linear(output)
    
    model = LSTMWrapper(input_size=task.input_size, hidden_size=256, output_size=task.output_size)

  def _align_output_and_target(
      output: torch.Tensor,
      target: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Aligns output and target tensors along the time dimension if needed."""
    if output.dim() == 3 and target.dim() == 3:
      min_len = min(output.size(1), target.size(1))
      if output.size(1) != min_len:
        output = output[:, :min_len, :]
      if target.size(1) != min_len:
        target = target[:, :min_len, :]
    elif output.dim() == 3 and target.dim() == 2 and output.size(1) == 1:
      output = output[:, 0, :]
    elif output.dim() == 2 and target.dim() == 3 and target.size(1) == 1:
      target = target[:, 0, :]
    return output, target

  # Create the loss and accuracy based on the pointwise ones.
  def loss_fn(output, target):
    output, target = _align_output_and_target(output, target)
    loss = torch.mean(torch.sum(task.pointwise_loss_fn(output, target), dim=-1))
    return loss, {}

  def accuracy_fn(output, target):
    output, target = _align_output_and_target(output, target)
    accuracy_values = task.accuracy_fn(output, target)

    target_np = target.detach().cpu().numpy()
    mask = task.accuracy_mask(target_np)
    if isinstance(mask, np.ndarray):
      mask_tensor = torch.from_numpy(mask)
    else:
      mask_tensor = mask
    mask_tensor = mask_tensor.to(device=output.device, dtype=accuracy_values.dtype)

    while mask_tensor.dim() < accuracy_values.dim():
      mask_tensor = mask_tensor.unsqueeze(-1)
    if mask_tensor.shape != accuracy_values.shape:
      mask_tensor = mask_tensor.expand_as(accuracy_values)

    denominator = torch.clamp(mask_tensor.sum(), min=1e-8)
    return torch.sum(mask_tensor * accuracy_values) / denominator

  # Create the final training parameters.
  training_params = training.ClassicTrainingParams(
      seed=0,
      model_init_seed=0,
      training_steps=_TRAINING_STEPS.value,
      log_frequency=100,
      length_curriculum=curriculum,
      batch_size=_BATCH_SIZE.value,
      task=task,
      model=model,
      loss_fn=loss_fn,
      learning_rate=1e-3,
      accuracy_fn=accuracy_fn,
      compute_full_range_test=_COMPUTE_FULL_RANGE_TEST.value,
      max_range_test_length=100,
      range_test_total_batch_size=512,
      range_test_sub_batch_size=64,
      is_autoregressive=_IS_AUTOREGRESSIVE.value,
  )

  training_worker = training.TrainingWorker(training_params, use_tqdm=True)
  _, eval_results, _ = training_worker.run()

  # Gather results and print final score.
  if eval_results:
    accuracies = [r['accuracy'] for r in eval_results]
    score = np.mean(accuracies[_SEQUENCE_LENGTH.value + 1 :])
    print(f'Network score: {score}')
  else:
    print('Training completed but no evaluation results available.')


if __name__ == '__main__':
  app.run(main)
