"""Runs a single task with Beam Search Agent (TTC)."""

import sys
import os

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
from android_world.ttc_agents import beam_search_agent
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

# Beam search params
_TOTAL_BEAMS = flags.DEFINE_integer('total_beams', 6, 'N: number of candidates per step.')
_BEAM_WIDTH = flags.DEFINE_integer('beam_width', 2, 'M: keep top N/M after prune.')
_MAX_STEPS = flags.DEFINE_integer('max_steps', 40, 'Max steps per episode.')
_TEMP = flags.DEFINE_float('temp', 0.7, 'Policy generation temperature.')
_VERIFIER_MODEL = flags.DEFINE_string(
    'verifier_model', 'qwen-vl-max',
    'Optional verifier model: use Qwen VL from .env (QWEN_API_KEY, QWEN_BASE_URL). '
    'E.g. qwen-vl-max.',
)

# Local Gelab at localhost:30006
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

    # Policy LLM: local Gelab
    os.environ['OPENAI_BASE_URL'] = _LOCAL_GELAB_API_BASE
    os.environ['OPENAI_API_KEY'] = _LOCAL_GELAB_API_KEY
    policy_llm = infer.Gpt4Wrapper(_LOCAL_GELAB_MODEL)

    if _DEBUG.value:
        db_path, images_dir = logging_db_utils.get_logging_paths('ttc_beam_search')
        policy_llm = gelab_agent.LoggingLLMWrapper(
            policy_llm,
            db_path=db_path,
            images_dir=images_dir,
        )

    verifier_llm = None
    if _VERIFIER_MODEL.value:
        # Use Qwen VL from .env (QWEN_API_KEY, QWEN_BASE_URL)
        saved_key = os.environ.get('OPENAI_API_KEY')
        saved_url = os.environ.get('OPENAI_BASE_URL')
        os.environ['OPENAI_API_KEY'] = os.environ.get('QWEN_API_KEY', '')
        os.environ['OPENAI_BASE_URL'] = os.environ.get(
            'QWEN_BASE_URL', 'https://api.openai.com/v1'
        ).rstrip('/')
        try:
            verifier_llm = infer.Gpt4Wrapper(_VERIFIER_MODEL.value)
            print(f'Verifier: {_VERIFIER_MODEL.value} (Qwen VL)')
        finally:
            if saved_key is not None:
                os.environ['OPENAI_API_KEY'] = saved_key
            if saved_url is not None:
                os.environ['OPENAI_BASE_URL'] = saved_url

    agent = beam_search_agent.BeamSearchAgent(
        env=env,
        llm=policy_llm,
        total_beams=_TOTAL_BEAMS.value,
        beam_width=_BEAM_WIDTH.value,
        max_steps=_MAX_STEPS.value,
        generation_temperature=_TEMP.value,
        max_ui_elements_in_prompt=25,
        max_history_steps=3,
        verifier_llm=verifier_llm,
    )

    print(
        f'Starting task with Beam Search (N={_TOTAL_BEAMS.value}, M={_BEAM_WIDTH.value}, '
        f'max_steps={_MAX_STEPS.value}, temp={_TEMP.value})'
    )
    print('Goal: ' + str(task.goal))

    is_done = False
    for step in range(_MAX_STEPS.value):
        print(f'--- Step {step + 1} ---')
        response = agent.step(task.goal)
        if response.done:
            is_done = True
            break

    agent_successful = is_done and task.is_successful(env) == 1
    print(
        f'{"Task Successful ✅" if agent_successful else "Task Failed ❌"}; '
        f'{task.goal}'
    )

    if _DEBUG.value:
        db_path, images_dir = logging_db_utils.get_logging_paths('ttc_beam_search')
        print(f"\nLogs: {os.path.abspath(db_path)}")
        print(f"Images: {os.path.abspath(images_dir)}")

    env.close()


def main(argv: Sequence[str]) -> None:
    del argv
    _main()


if __name__ == '__main__':
    app.run(main)
