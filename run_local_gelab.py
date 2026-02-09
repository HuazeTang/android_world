import os
import time
from typing import Type
from collections.abc import Sequence

from absl import app
from absl import flags
from absl import logging

from android_world.utils import env_utils

env_utils.load_dotenv()
env_utils.suppress_grpc_console_logs()

from android_world import registry
from android_world.agents import infer
from android_world.agents import gelab_agent
from android_world.env import env_launcher
from android_world.task_evals import task_eval

# Configuration for the local model
_LOCAL_MODEL_NAME = 'gellab-zero-4b-preview'
_LOCAL_API_BASE = 'http://localhost:30006/v1'
_LOCAL_API_KEY = 'EMPTY'  # Local servers often don't require a real key

# Define flags
_ADB_PATH = flags.DEFINE_string('adb_path', 'adb', 'Path to adb.')
_EMULATOR_SETUP = flags.DEFINE_boolean('perform_emulator_setup', False, 'Whether to perform emulator setup.')
_DEVICE_CONSOLE_PORT = flags.DEFINE_integer('console_port', 5554, 'The console port of the running Android device.')
_TASK = flags.DEFINE_string('task', None, 'A specific task to run.')

logging.set_verbosity(logging.WARNING)


def _main() -> None:
  """Runs the agent with the local GELab model."""
  
  # Set environment variables for the LLM wrapper
  os.environ['OPENAI_BASE_URL'] = _LOCAL_API_BASE
  os.environ['OPENAI_API_KEY'] = _LOCAL_API_KEY
  
  # Initialize the state inspection log
  log_file = 'state_inspection.md'
  with open(log_file, 'w', encoding='utf-8') as f:
      f.write(f"# Agent State Inspection Log\n")
      f.write(f"Model: {_LOCAL_MODEL_NAME}\n")
      f.write(f"Endpoint: {_LOCAL_API_BASE}\n")
      f.write(f"Started at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

  print("Initializing environment...")
  try:
      env = env_launcher.load_and_setup_env(
          console_port=_DEVICE_CONSOLE_PORT.value,
          emulator_setup=_EMULATOR_SETUP.value,
          adb_path=_ADB_PATH.value,
      )
  except Exception as e:
      print(f"Failed to initialize environment: {e}")
      return

  env.reset(go_home=True)
  
  # Task selection logic
  task_registry = registry.TaskRegistry()
  aw_registry = {}
  for family in registry.get_families():
      try:
          aw_registry.update(task_registry.get_registry(family))
      except ValueError:
          pass

  if _TASK.value:
    if _TASK.value not in aw_registry:
      # Try to find by class name
      found = False
      for key, task_class in aw_registry.items():
          if task_class.__name__ == _TASK.value:
              print(f"Found task class '{_TASK.value}' registered as '{key}'.")
              _TASK.value = key
              found = True
              break
      if not found:
          print(f"Error: Task '{_TASK.value}' not found.")
          return
    task_type: Type[task_eval.TaskEval] = aw_registry[_TASK.value]
  else:
    # Default task if none specified
    task_type: Type[task_eval.TaskEval] = aw_registry.get('OpenAppTaskEval', random.choice(list(aw_registry.values())))
  
  print(f"Selected task: {task_type.__name__}")
  params = task_type.generate_random_params()
  task = task_type(params)
  task.initialize_task(env)

  print(f"Initializing Agent with local model '{_LOCAL_MODEL_NAME}'...")
  
  # Use Gpt4Wrapper which supports OpenAI-compatible endpoints
  llm_wrapper = infer.Gpt4Wrapper(model_name=_LOCAL_MODEL_NAME)
  
  # Use our custom GELabAgent which includes logging
  agent = gelab_agent.GELabAgent(env, llm_wrapper, name='LocalGELabAgent')

  print(f'Goal: {task.goal}')
  
  max_steps = 15
  print(f"Running agent for max {max_steps} steps...")
  
  is_done = False
  for step in range(max_steps):
    print(f"\n--- Step {step + 1} ---")
    try:
        response = agent.step(task.goal)
        if response.done:
          print("Agent indicated task completion.")
          is_done = True
          break
    except Exception as e:
        print(f"Error during agent step: {e}")
        import traceback
        traceback.print_exc()
        break
        
  agent_successful = is_done and task.is_successful(env) == 1
  print(f'\nResult: {"Task Successful ✅" if agent_successful else "Task Failed ❌"}')
  
  env.close()

def main(argv: Sequence[str]) -> None:
  del argv
  _main()

if __name__ == '__main__':
  import random
  app.run(main)
