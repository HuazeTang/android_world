"""Runs a single task with Lookahead Beam Search Agent (TTC).

Paper configs (use --config):
  - k1_sqrt: k=1, M=sqrt(N)   (default N=9 -> M=3)
  - k3_sqrt: k=3, M=sqrt(N)   (default N=9 -> M=3)
  - k3_M4:   k=3, M=4         (default N=12)

Cost: N × (k + 1) LLM samples per step.
"""

import os
import sys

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
from android_world.agents import gelab_agent
from android_world.env import env_launcher
from android_world.task_evals import task_eval
from android_world.ttc_agents import lookahead_agent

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

# Lookahead params (overridden by --config when set)
_CONFIG = flags.DEFINE_string(
    'config', None,
    'Preset: k1_sqrt (k=1,M=sqrt(N)), k3_sqrt (k=3,M=sqrt(N)), k3_M4 (k=3,M=4). '
    'If set, overrides total_beams, beam_width, lookahead_k.',
)
_TOTAL_BEAMS = flags.DEFINE_integer('total_beams', 9, 'N: number of candidates per step.')
_BEAM_WIDTH = flags.DEFINE_integer('beam_width', 3, 'M: keep top N/M after prune.')
_LOOKAHEAD_K = flags.DEFINE_integer('lookahead_k', 1, 'k: number of greedy lookahead steps.')
_MAX_STEPS = flags.DEFINE_integer('max_steps', 40, 'Max steps per episode.')
_TEMP = flags.DEFINE_float('temp', 0.7, 'Policy generation temperature.')
_VERIFIER_MODEL = flags.DEFINE_string(
    'verifier_model', 'qwen-vl-max',
    'Optional verifier model (e.g. qwen-vl-max from QWEN_API_KEY, QWEN_BASE_URL).',
)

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
    task_type = random.choice(list(aw_registry.values()))

  params = task_type.generate_random_params()
  task = task_type(params)
  task.initialize_task(env)

  os.environ['OPENAI_BASE_URL'] = os.environ.get(
      'GELAB_API_BASE', 'http://localhost:30006/v1'
  ).rstrip('/')
  os.environ['OPENAI_API_KEY'] = os.environ.get('GELAB_API_KEY', 'EMPTY')
  policy_llm = infer.Gpt4Wrapper(
      os.environ.get('GELAB_MODEL', 'gelab-zero-4b-preview')
  )

  if _DEBUG.value:
    db_path, images_dir = logging_db_utils.get_logging_paths('ttc_lookahead')
    policy_llm = gelab_agent.LoggingLLMWrapper(
        policy_llm,
        db_path=db_path,
        images_dir=images_dir,
    )

  verifier_llm = None
  if _VERIFIER_MODEL.value:
    saved_key = os.environ.get('OPENAI_API_KEY')
    saved_url = os.environ.get('OPENAI_BASE_URL')
    os.environ['OPENAI_API_KEY'] = os.environ.get('QWEN_API_KEY', '')
    os.environ['OPENAI_BASE_URL'] = os.environ.get(
        'QWEN_BASE_URL', 'https://api.openai.com/v1'
    ).rstrip('/')
    try:
      verifier_llm = infer.Gpt4Wrapper(_VERIFIER_MODEL.value)
      print(f'Verifier: {_VERIFIER_MODEL.value}')
    finally:
      if saved_key is not None:
        os.environ['OPENAI_API_KEY'] = saved_key
      if saved_url is not None:
        os.environ['OPENAI_BASE_URL'] = saved_url

  total_beams = _TOTAL_BEAMS.value
  beam_width = _BEAM_WIDTH.value
  lookahead_k = _LOOKAHEAD_K.value
  if _CONFIG.value:
    total_beams, beam_width, lookahead_k = lookahead_agent.suggested_config(
        _CONFIG.value, N=total_beams
    )
    print(f'Using config {_CONFIG.value}: N={total_beams}, M={beam_width}, k={lookahead_k}')

  agent = lookahead_agent.LookaheadBeamSearchAgent(
      env=env,
      llm=policy_llm,
      total_beams=total_beams,
      beam_width=beam_width,
      lookahead_k=lookahead_k,
      max_steps=_MAX_STEPS.value,
      generation_temperature=_TEMP.value,
      max_ui_elements_in_prompt=25,
      max_history_steps=3,
      verifier_llm=verifier_llm,
  )

  print(
      f'Starting task with Lookahead Beam Search (N={total_beams}, M={beam_width}, k={lookahead_k}, '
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
    db_path, images_dir = logging_db_utils.get_logging_paths('ttc_lookahead')
    print(f"\nLogs: {os.path.abspath(db_path)}")
    print(f"Images: {os.path.abspath(images_dir)}")

  env.close()


def main(argv: Sequence[str]) -> None:
  del argv
  _main()


if __name__ == '__main__':
  app.run(main)
