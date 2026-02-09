"""Runs a single task with Best-of-N Agent (TTC)."""

import sys
import os

# Ensure local android_world is importable
sys.path.insert(0, os.getcwd())

from android_world.utils import env_utils
from android_world.utils import logging_db_utils

env_utils.load_dotenv()
env_utils.suppress_grpc_console_logs()

from collections.abc import Sequence
import random
from typing import Type

from absl import app
from absl import flags
from absl import logging
from android_world import registry
from android_world.agents import infer
# Import the new agent
from android_world.ttc_agents import best_of_n_agent
# Import Logging Wrapper for debug capability
from android_world.agents import gelab_agent
from android_world.env import env_launcher
from android_world.task_evals import task_eval

logging.set_verbosity(logging.WARNING)


def _find_adb_directory() -> str:
    potential_paths = [
        os.path.expanduser('~/Library/Android/sdk/platform-tools/adb'),
        os.path.expanduser('~/Android/Sdk/platform-tools/adb'),
    ]
    for path in potential_paths:
        if os.path.isfile(path):
            return path
    raise EnvironmentError('adb not found.')


_ADB_PATH = flags.DEFINE_string('adb_path', _find_adb_directory(), 'Path to adb.')
_EMULATOR_SETUP = flags.DEFINE_boolean('perform_emulator_setup', False, 'Setup emulator.')
_DEVICE_CONSOLE_PORT = flags.DEFINE_integer('console_port', 5554, 'Console port.')
_TASK = flags.DEFINE_string('task', 'ContactsAddContact', 'Task to run.')
_DEBUG = flags.DEFINE_boolean('debug', True, 'Enable debug logging.')
_N = flags.DEFINE_integer('n', 3, 'Number of samples for Best-of-N.')
_TEMP = flags.DEFINE_float('temp', 0.7, 'Generation temperature.')

# Local Gelab model at localhost:30006 (same as run_local_gelab.py)
_LOCAL_GELAB_MODEL = 'gelab-zero-4b-preview'
_LOCAL_GELAB_API_BASE = 'http://localhost:30006/v1'
_LOCAL_GELAB_API_KEY = 'EMPTY'


def _main() -> None:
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
        task_type: Type[task_eval.TaskEval] = random.choice(list(aw_registry.values()))

    params = task_type.generate_random_params()
    task = task_type(params)
    task.initialize_task(env)

    # Initialize LLM: local Gelab at localhost:30006
    os.environ['OPENAI_BASE_URL'] = _LOCAL_GELAB_API_BASE
    os.environ['OPENAI_API_KEY'] = _LOCAL_GELAB_API_KEY
    llm_wrapper = infer.Gpt4Wrapper(_LOCAL_GELAB_MODEL)

    # Wrap with Logging Wrapper if debug is on
    if _DEBUG.value:
        db_path, images_dir = logging_db_utils.get_logging_paths('ttc_best_of_n')
        llm_wrapper = gelab_agent.LoggingLLMWrapper(
            llm_wrapper,
            db_path=db_path,
            images_dir=images_dir,
        )

    # Initialize Best-of-N Agent
    agent = best_of_n_agent.BestOfNAgent(
        env=env,
        llm=llm_wrapper,
        n=_N.value,
        generation_temperature=_TEMP.value
    )

    print(f'Starting task with Best-of-N Agent (n={_N.value}, temp={_TEMP.value})')
    print('Goal: ' + str(task.goal))

    is_done = False
    for step in range(int(task.complexity * 10)):
        print(f'--- Step {step + 1} ---')
        response = agent.step(task.goal)
        if response.done:
            is_done = True
            break

    agent_successful = is_done and task.is_successful(env) == 1
    print(
        f'{"Task Successful ✅" if agent_successful else "Task Failed ❌"};'
        f' {task.goal}'
    )

    if _DEBUG.value:
        db_path, images_dir = logging_db_utils.get_logging_paths('ttc_best_of_n')
        print(f"\nLogs: {os.path.abspath(db_path)}")
        print(f"Images: {os.path.abspath(images_dir)}")

    env.close()


def main(argv: Sequence[str]) -> None:
    del argv
    _main()


if __name__ == '__main__':
    app.run(main)
