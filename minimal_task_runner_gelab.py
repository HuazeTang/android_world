# Copyright 2025 The android_world Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Runs a single task with GELab Agent (Debug Mode).

The minimal_task_runner_gelab.py module is used to run a single task using the
GELab Agent which supports debug logging of LLM interactions and screenshots.
"""

from collections.abc import Sequence
import os
import random
from typing import Type

from android_world.utils import env_utils
from android_world.utils import logging_db_utils
from android_world.utils import trajectory_db

env_utils.load_dotenv()
env_utils.suppress_grpc_console_logs()

from absl import app
from absl import flags
from absl import logging
from android_world import registry
from android_world.agents import infer
from android_world.agents import gelab_agent
from android_world.env import env_launcher
from android_world.task_evals import task_eval

logging.set_verbosity(logging.WARNING)


def _find_adb_directory() -> str:
  """Returns the directory where adb is located."""
  potential_paths = [
      os.path.expanduser('~/Library/Android/sdk/platform-tools/adb'),
      os.path.expanduser('~/Android/Sdk/platform-tools/adb'),
  ]
  for path in potential_paths:
    if os.path.isfile(path):
      return path
  raise EnvironmentError(
      'adb not found in the common Android SDK paths. Please install Android'
      " SDK and ensure adb is in one of the expected directories. If it's"
      ' already installed, point to the installed location.'
  )


_ADB_PATH = flags.DEFINE_string(
    'adb_path',
    _find_adb_directory(),
    'Path to adb. Set if not installed through SDK.',
)
_EMULATOR_SETUP = flags.DEFINE_boolean(
    'perform_emulator_setup',
    False,
    'Whether to perform emulator setup. This must be done once and only once'
    ' before running Android World. After an emulator is setup, this flag'
    ' should always be False.',
)
_DEVICE_CONSOLE_PORT = flags.DEFINE_integer(
    'console_port',
    5554,
    'The console port of the running Android device. This can usually be'
    ' retrieved by looking at the output of `adb devices`. In general, the'
    ' first connected device is port 5554, the second is 5556, and'
    ' so on.',
)

_TASK = flags.DEFINE_string(
    'task',
    None,
    'A specific task to run.',
)

_DEBUG = flags.DEFINE_boolean(
    'debug',
    True,
    'Whether to enable debug logging to sqlite db and screenshots.',
)


def _main() -> None:
  """Runs a single task."""
  env = env_launcher.load_and_setup_env(
      console_port=_DEVICE_CONSOLE_PORT.value,
      emulator_setup=_EMULATOR_SETUP.value,
      adb_path=_ADB_PATH.value,
  )
  env.reset(go_home=True)
  task_registry = registry.TaskRegistry()
  aw_registry = task_registry.get_registry(task_registry.ANDROID_WORLD_FAMILY)
  if _TASK.value:
    if _TASK.value not in aw_registry:
      raise ValueError('Task {} not found in registry.'.format(_TASK.value))
    task_type: Type[task_eval.TaskEval] = aw_registry[_TASK.value]
  else:
    task_type: Type[task_eval.TaskEval] = random.choice(
        list(aw_registry.values())
    )
  params = task_type.generate_random_params()
  task = task_type(params)
  task.initialize_task(env)
  
  # Initialize GELab Agent
  # Using GPT-4 Vision wrapper as the backend LLM
  llm_wrapper = infer.Gpt4Wrapper('gpt-4-turbo-2024-04-09')
  
  # Initialize agent with debug logging enabled
  db_path, images_dir = logging_db_utils.get_logging_paths('gelab_debug')
  agent = gelab_agent.GELabAgent(
      env=env,
      llm=llm_wrapper,
      debug=_DEBUG.value,
      db_path=db_path,
      images_dir=images_dir,
  )

  print(f'Starting task with GELab Agent (Debug={_DEBUG.value})')
  print('Goal: ' + str(task.goal))

  trajectory_logger = None
  run_id = None
  if _DEBUG.value:
    db_path, images_dir = logging_db_utils.get_logging_paths('gelab_debug')
    trajectory_logger = trajectory_db.TrajectoryLogger(db_path, images_dir)
    task_name = getattr(task_type, '__name__', _TASK.value or 'unknown')
    run_id = trajectory_logger.start_run(task_name=task_name, goal=str(task.goal))

  is_done = False
  # Allow slightly more steps for multimodal agent processing
  for step in range(int(task.complexity * 10)):
    print(f'--- Step {step + 1} ---')
    response = agent.step(task.goal)
    if trajectory_logger is not None and run_id is not None and response.data:
      args = trajectory_db.step_data_to_trajectory_args(response.data)
      trajectory_logger.log_step(
          run_id=run_id,
          step_index=step,
          obs_prompt=args['obs_prompt'],
          obs_ui_elements=args['obs_ui_elements'],
          obs_screenshots=args['obs_screenshots'],
          reason=args['reason'],
          action=args['action'],
      )
    if response.done:
      is_done = True
      break

  if trajectory_logger is not None and run_id is not None:
    trajectory_logger.end_run(run_id)

  agent_successful = is_done and task.is_successful(env) == 1
  print(
      f'{"Task Successful ✅" if agent_successful else "Task Failed ❌"};'
      f' {task.goal}'
  )

  if _DEBUG.value:
    db_path, images_dir = logging_db_utils.get_logging_paths('gelab_debug')
    print(f"\nTrajectory saved to: {os.path.abspath(db_path)}")
    print(f"Screenshots saved to: {os.path.abspath(images_dir)}")
    
  env.close()


def main(argv: Sequence[str]) -> None:
  del argv
  _main()


if __name__ == '__main__':
  app.run(main)
