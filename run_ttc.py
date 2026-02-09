"""Run eval suite with TTC agents (Think-then-Act: Best-of-N, Beam Search, Lookahead).

Usage:
  python run_ttc.py --agent_name=ttc_best_of_n --suite_family=android_world
  python run_ttc.py --agent_name=ttc_beam_search --total_beams=6 --beam_width=2
  python run_ttc.py --agent_name=ttc_lookahead --total_beams=9 --lookahead_k=1
"""

from collections.abc import Sequence
import os

from android_world.utils import env_utils

env_utils.load_dotenv()
env_utils.suppress_grpc_console_logs()

from absl import app
from absl import flags
from absl import logging
from android_world import checkpointer as checkpointer_lib
from android_world import registry
from android_world import suite_utils
from android_world.agents import base_agent
from android_world.agents import infer
from android_world.env import env_launcher
from android_world.env import interface
from android_world.ttc_agents import beam_search_agent
from android_world.ttc_agents import best_of_n_agent
from android_world.ttc_agents import lookahead_agent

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


# Environment / device (same as run.py).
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
    'The console port of the running Android device.',
)

# Suite (same as run.py).
_SUITE_FAMILY = flags.DEFINE_enum(
    'suite_family',
    registry.TaskRegistry.ANDROID_WORLD_FAMILY,
    [
        registry.TaskRegistry.ANDROID_WORLD_FAMILY,
        registry.TaskRegistry.MINIWOB_FAMILY_SUBSET,
        registry.TaskRegistry.MINIWOB_FAMILY,
        registry.TaskRegistry.ANDROID_FAMILY,
        registry.TaskRegistry.INFORMATION_RETRIEVAL_FAMILY,
    ],
    'Suite family to run.',
)
_TASK_RANDOM_SEED = flags.DEFINE_integer(
    'task_random_seed', 30, 'Random seed for task randomness.'
)
_TASKS = flags.DEFINE_list(
    'tasks',
    None,
    'List of specific tasks to run. If None, run all tasks in the suite family.',
)
_N_TASK_COMBINATIONS = flags.DEFINE_integer(
    'n_task_combinations',
    1,
    'Number of task instances to run for each task template.',
)
_CHECKPOINT_DIR = flags.DEFINE_string(
    'checkpoint_dir',
    '',
    'Directory to save checkpoints and resume from.',
)
_OUTPUT_PATH = flags.DEFINE_string(
    'output_path',
    os.path.expanduser('~/android_world/runs'),
    'Path to save results to if not resuming from a checkpoint.',
)
_FIXED_TASK_SEED = flags.DEFINE_boolean(
    'fixed_task_seed',
    False,
    'Whether to use the same task seed when running multiple task combinations.',
)

# TTC agent selection.
_AGENT_NAME = flags.DEFINE_enum(
    'agent_name',
    'ttc_best_of_n',
    ['ttc_best_of_n', 'ttc_beam_search', 'ttc_lookahead'],
    'TTC agent: ttc_best_of_n, ttc_beam_search, ttc_lookahead.',
)

# Policy LLM (used by all TTC agents).
_POLICY_MODEL = flags.DEFINE_string(
    'policy_model',
    'gpt-4-turbo-2024-04-09',
    'Model name for policy LLM (OpenAI-compatible).',
)

# Best-of-N only.
_N = flags.DEFINE_integer(
    'n',
    3,
    'Number of action samples per step (Best-of-N only).',
)

# Beam Search / Lookahead.
_TOTAL_BEAMS = flags.DEFINE_integer(
    'total_beams',
    6,
    'Total number of beams per step (beam_search / lookahead).',
)
_BEAM_WIDTH = flags.DEFINE_integer(
    'beam_width',
    2,
    'Beam width: keep top total_beams/beam_width beams (beam_search / lookahead).',
)
_LOOKAHEAD_K = flags.DEFINE_integer(
    'lookahead_k',
    1,
    'Number of greedy lookahead steps (lookahead only).',
)

# Generation (all agents).
_TEMP = flags.DEFINE_float(
    'temp',
    0.7,
    'Generation temperature for policy.',
)

# Optional verifier (beam_search / lookahead). If set, uses separate model for scoring.
_VERIFIER_MODEL = flags.DEFINE_string(
    'verifier_model',
    '',
    'Optional verifier model (e.g. qwen-vl-max). Uses QWEN_API_KEY/QWEN_BASE_URL from .env. If empty, policy model is used as verifier.',
)

# MiniWoB.
_MINIWOB_TRANSITION_PAUSE = 0.2
_MINIWOB_ADDITIONAL_GUIDELINES = [
    (
        'This task is running in a mock app, you must stay in this app and'
        ' DO NOT use the `navigate_home` action.'
    ),
]


def _get_agent(
    env: interface.AsyncEnv,
    family: str | None = None,
) -> base_agent.EnvironmentInteractingAgent:
  """Build TTC agent from flags."""
  print('Initializing TTC agent...')
  policy_llm = infer.Gpt4Wrapper(_POLICY_MODEL.value)

  verifier_llm = None
  if _VERIFIER_MODEL.value:
    saved_key = os.environ.get('OPENAI_API_KEY')
    saved_base = os.environ.get('OPENAI_BASE_URL')
    os.environ['OPENAI_API_KEY'] = os.environ.get('QWEN_API_KEY', '')
    os.environ['OPENAI_BASE_URL'] = (
        os.environ.get('QWEN_BASE_URL', 'https://api.openai.com/v1').rstrip('/')
    )
    try:
      verifier_llm = infer.Gpt4Wrapper(_VERIFIER_MODEL.value)
      print(f'Verifier model: {_VERIFIER_MODEL.value}')
    finally:
      if saved_key is not None:
        os.environ['OPENAI_API_KEY'] = saved_key
      if saved_base is not None:
        os.environ['OPENAI_BASE_URL'] = saved_base

  agent = None
  if _AGENT_NAME.value == 'ttc_best_of_n':
    agent = best_of_n_agent.BestOfNAgent(
        env,
        policy_llm,
        name=_AGENT_NAME.value,
        n=_N.value,
        generation_temperature=_TEMP.value,
    )
  elif _AGENT_NAME.value == 'ttc_beam_search':
    agent = beam_search_agent.BeamSearchAgent(
        env,
        policy_llm,
        name=_AGENT_NAME.value,
        total_beams=_TOTAL_BEAMS.value,
        beam_width=_BEAM_WIDTH.value,
        generation_temperature=_TEMP.value,
        verifier_llm=verifier_llm,
    )
  elif _AGENT_NAME.value == 'ttc_lookahead':
    agent = lookahead_agent.LookaheadBeamSearchAgent(
        env,
        policy_llm,
        name=_AGENT_NAME.value,
        total_beams=_TOTAL_BEAMS.value,
        beam_width=_BEAM_WIDTH.value,
        lookahead_k=_LOOKAHEAD_K.value,
        generation_temperature=_TEMP.value,
        verifier_llm=verifier_llm,
    )

  if not agent:
    raise ValueError(f'Unknown agent: {_AGENT_NAME.value}')

  if (
      family
      and family.startswith('miniwob')
      and hasattr(agent, 'set_task_guidelines')
  ):
    agent.set_task_guidelines(_MINIWOB_ADDITIONAL_GUIDELINES)

  return agent


def _main() -> None:
  """Runs eval suite with TTC agent."""
  env = env_launcher.load_and_setup_env(
      console_port=_DEVICE_CONSOLE_PORT.value,
      emulator_setup=_EMULATOR_SETUP.value,
      adb_path=_ADB_PATH.value,
  )

  task_registry = registry.TaskRegistry()
  suite = suite_utils.create_suite(
      task_registry.get_registry(family=_SUITE_FAMILY.value),
      n_task_combinations=_N_TASK_COMBINATIONS.value,
      seed=_TASK_RANDOM_SEED.value,
      tasks=_TASKS.value,
      use_identical_params=_FIXED_TASK_SEED.value,
  )
  suite.suite_family = _SUITE_FAMILY.value

  agent = _get_agent(env, _SUITE_FAMILY.value)

  if _SUITE_FAMILY.value.startswith('miniwob'):
    agent.transition_pause = _MINIWOB_TRANSITION_PAUSE
  else:
    agent.transition_pause = None

  if _CHECKPOINT_DIR.value:
    checkpoint_dir = _CHECKPOINT_DIR.value
  else:
    checkpoint_dir = checkpointer_lib.create_run_directory(_OUTPUT_PATH.value)

  print(
      f'Starting eval with agent {_AGENT_NAME.value} and writing to'
      f' {checkpoint_dir}'
  )
  suite_utils.run(
      suite,
      agent,
      checkpointer=checkpointer_lib.IncrementalCheckpointer(checkpoint_dir),
      demo_mode=False,
  )
  print(
      f'Finished running {_AGENT_NAME.value} on {_SUITE_FAMILY.value}'
      f' family. Wrote to {checkpoint_dir}.'
  )
  env.close()


def main(argv: Sequence[str]) -> None:
  del argv
  _main()


if __name__ == '__main__':
  app.run(main)
