"""TTC token budget 实验 + 标准 benchmark 跑分。

同一套任务、固定 task_seed 下扫不同 budget，得到可复现的 scaling 与平均成功率。

用法示例：
  # 标准 benchmark 跑分：Best-of-N n=5，全套 android_world，固定 seed，输出平均成功率
  python run_ttc_token_budget_sweep.py --agent best_of_n --tasks all --task_seed 42 --n_values 5 --n_task_combinations 1 --output_csv results_benchmark.csv

  # Scaling：同一批任务、同一实例，扫 N=1,3,5,7，便于画 scaling 曲线
  python run_ttc_token_budget_sweep.py --agent best_of_n --tasks ContactsAddContact,ClockStopWatchRunning --n_values 1,3,5,7 --task_seed 42 --output_csv results_scaling.csv

  # Beam / Lookahead 同理
  python run_ttc_token_budget_sweep.py --agent beam --tasks all --total_beams 6 --beam_width 2 --task_seed 42 --output_csv results_beam_benchmark.csv

CSV 列：task_name, instance_id, agent, budget_label, success, steps
运行结束会打印每个 budget_label 的 mean_success_rate（即可引用的 benchmark 分数）。
"""

import csv
import os
import sys

sys.path.insert(0, os.getcwd())

from android_world.utils import env_utils

env_utils.load_dotenv()
env_utils.suppress_grpc_console_logs()

import random
from collections.abc import Sequence
from typing import Any, Optional, Type

from absl import app
from absl import flags
from absl import logging
from android_world import constants
from android_world import registry
from android_world.agents import infer
from android_world.agents import gelab_agent
from android_world.env import env_launcher
from android_world.task_evals import task_eval
from android_world.utils import logging_db_utils

# TTC agents
from android_world.ttc_agents import beam_search_agent
from android_world.ttc_agents import best_of_n_agent
from android_world.ttc_agents import lookahead_agent

logging.set_verbosity(logging.WARNING)


def _find_adb_directory() -> str:
  paths = [
      os.path.expanduser('~/Library/Android/sdk/platform-tools/adb'),
      os.path.expanduser('~/Android/Sdk/platform-tools/adb'),
  ]
  for p in paths:
    if os.path.isfile(p):
      return p
  raise EnvironmentError('adb not found.')


_FLAGS = flags.FLAGS
flags.DEFINE_string('adb_path', _find_adb_directory(), 'Path to adb.')
flags.DEFINE_boolean('perform_emulator_setup', False, 'Setup emulator.')
flags.DEFINE_integer('console_port', 5554, 'Console port.')
flags.DEFINE_string(
    'tasks', 'ContactsAddContact',
    'Comma-separated task names, or "all" to run full suite_family (benchmark).',
)
flags.DEFINE_string(
    'exclude_tasks', '',
    'Comma-separated task names to skip (e.g. AudioRecorderRecordAudio,AudioRecorderRecordAudioWithFileName when app not installed).',
)
flags.DEFINE_string(
    'suite_family', 'android_world',
    'Suite when tasks=all: android_world | android | information_retrieval.',
)
flags.DEFINE_integer(
    'task_seed', 42,
    'Fixed seed for task param generation. Same seed => same instances, reproducible benchmark.',
)
flags.DEFINE_integer(
    'n_task_combinations', 1,
    'Number of instances per task template (each with deterministic seed).',
)
flags.DEFINE_string(
    'agent', 'best_of_n',
    'Agent: best_of_n | beam | lookahead',
)
# Best-of-N
flags.DEFINE_string(
    'n_values', '2,4,6,9',
    'Comma-separated N for best_of_n (samples per step).',
)
# Beam / Lookahead
flags.DEFINE_string(
    'total_beams', '4,6,9',
    'Comma-separated N for beam/lookahead.',
)
flags.DEFINE_string(
    'beam_width', '2',
    'Single beam_width (M) for beam/lookahead; N must be divisible by M.',
)
flags.DEFINE_string(
    'lookahead_k', '0,1,3',
    'Comma-separated k for lookahead (0 = no lookahead).',
)
flags.DEFINE_integer('max_steps', 40, 'Max steps per episode.')
flags.DEFINE_float('temp', 0.7, 'Generation temperature.')
flags.DEFINE_string('output_csv', 'ttc_budget_sweep.csv', 'Output CSV path.')
flags.DEFINE_boolean('debug', False, 'Enable LLM debug logging to DB.')
flags.DEFINE_string(
    'policy_model', '',
    'Policy LLM model name (e.g. gpt-4-turbo-2024-04-09). If set, use this model with current OPENAI_* env; else use GELAB_* from .env.',
)
flags.DEFINE_string(
    'verifier_model', '',
    'Verifier model for scoring (best_of_n / beam / lookahead). e.g. qwen-vl-max; empty = use policy model.',
)
flags.DEFINE_integer(
    'max_tokens', 1000,
    'Max completion tokens per LLM call. Reduce (e.g. 300) if model context is 16k and input is large.',
)


def _parse_ints(s: str) -> list[int]:
  return [int(x.strip()) for x in s.split(',') if x.strip()]


def _run_one(
    env,
    task_type: Type[task_eval.TaskEval],
    agent_kind: str,
    budget_label: str,
    n: Optional[int],
    total_beams: Optional[int],
    beam_width: Optional[int],
    lookahead_k: Optional[int],
    max_steps: int,
    temp: float,
    policy_llm,
    verifier_llm,
    params: Optional[dict[str, Any]] = None,
) -> tuple[bool, int]:
  """Run one (task instance, agent config). Returns (success, steps_used).

  If params is provided, use that task instance (reproducible across budgets).
  """
  env.reset(go_home=True)
  if params is None:
    params = task_type.generate_random_params()
  task_type.set_device_time(env)
  task = task_type(params)
  task.initialize_task(env)

  if agent_kind == 'best_of_n':
    if n is None:
      raise ValueError('best_of_n requires n')
    ag = best_of_n_agent.BestOfNAgent(
        env=env,
        llm=policy_llm,
        n=n,
        generation_temperature=temp,
        verifier_llm=verifier_llm,
    )
  elif agent_kind == 'beam':
    if total_beams is None or beam_width is None:
      raise ValueError('beam requires total_beams and beam_width')
    ag = beam_search_agent.BeamSearchAgent(
        env=env,
        llm=policy_llm,
        total_beams=total_beams,
        beam_width=beam_width,
        max_steps=max_steps,
        generation_temperature=temp,
        verifier_llm=verifier_llm,
    )
  elif agent_kind == 'lookahead':
    if total_beams is None or beam_width is None:
      raise ValueError('lookahead requires total_beams and beam_width')
    k = lookahead_k if lookahead_k is not None else 0
    ag = lookahead_agent.LookaheadBeamSearchAgent(
        env=env,
        llm=policy_llm,
        total_beams=total_beams,
        beam_width=beam_width,
        lookahead_k=k,
        max_steps=max_steps,
        generation_temperature=temp,
        verifier_llm=verifier_llm,
    )
  else:
    raise ValueError(f'Unknown agent: {agent_kind}')

  steps = 0
  for _ in range(max_steps):
    response = ag.step(task.goal)
    steps += 1
    if response.done:
      break
  success = steps <= max_steps and task.is_successful(env) == 1
  try:
    task.tear_down(env)
  except Exception:  # pylint: disable=broad-exception-caught
    pass
  return success, steps


def _main() -> None:
  env = env_launcher.load_and_setup_env(
      console_port=_FLAGS.console_port,
      emulator_setup=_FLAGS.perform_emulator_setup,
      adb_path=_FLAGS.adb_path,
  )
  env.reset(go_home=True)

  task_registry = registry.TaskRegistry()
  reg = task_registry.get_registry(family=_FLAGS.suite_family)

  if _FLAGS.policy_model:
    policy_llm = infer.Gpt4Wrapper(
        _FLAGS.policy_model, max_tokens=_FLAGS.max_tokens
    )
    print(f'Policy model: {_FLAGS.policy_model} (OPENAI_* from env)')
  else:
    os.environ['OPENAI_BASE_URL'] = os.environ.get(
        'GELAB_API_BASE', 'http://localhost:30006/v1'
    ).rstrip('/')
    os.environ['OPENAI_API_KEY'] = os.environ.get('GELAB_API_KEY', 'EMPTY')
    policy_llm = infer.Gpt4Wrapper(
        os.environ.get('GELAB_MODEL', 'gelab-zero-4b-preview'),
        max_tokens=_FLAGS.max_tokens,
    )
    print('Policy model: GELAB (from .env)')
  if _FLAGS.debug:
    db_path, images_dir = logging_db_utils.get_logging_paths('ttc_sweep')
    policy_llm = gelab_agent.LoggingLLMWrapper(
        policy_llm, db_path=db_path, images_dir=images_dir
    )

  verifier_llm = None
  if _FLAGS.verifier_model:
    saved_key = os.environ.get('OPENAI_API_KEY')
    saved_url = os.environ.get('OPENAI_BASE_URL')
    os.environ['OPENAI_API_KEY'] = os.environ.get('QWEN_API_KEY', '')
    os.environ['OPENAI_BASE_URL'] = os.environ.get(
        'QWEN_BASE_URL', 'https://api.openai.com/v1'
    ).rstrip('/')
    try:
      verifier_llm = infer.Gpt4Wrapper(
          _FLAGS.verifier_model, max_tokens=_FLAGS.max_tokens
      )
    finally:
      if saved_key is not None:
        os.environ['OPENAI_API_KEY'] = saved_key
      if saved_url is not None:
        os.environ['OPENAI_BASE_URL'] = saved_url

  # Resolve task list: "all" => full suite
  if _FLAGS.tasks.strip().lower() == 'all':
    reg = task_registry.get_registry(family=_FLAGS.suite_family)
    task_names = sorted(reg.keys())
    print(f'Running full suite: {_FLAGS.suite_family} ({len(task_names)} tasks)')
  else:
    task_names = [t.strip() for t in _FLAGS.tasks.split(',') if t.strip()]
  exclude_set = {
      t.strip() for t in _FLAGS.exclude_tasks.split(',') if t.strip()
  }
  if exclude_set:
    task_names = [n for n in task_names if n not in exclude_set]
    print(f'Excluded {len(exclude_set)} task(s): {sorted(exclude_set)}')
  aw_registry = task_registry.get_registry(task_registry.ANDROID_WORLD_FAMILY)
  if _FLAGS.suite_family != registry.TaskRegistry.ANDROID_WORLD_FAMILY:
    reg = task_registry.get_registry(family=_FLAGS.suite_family)
  else:
    reg = aw_registry
  for name in task_names:
    if name not in reg:
      raise ValueError(f'Task {name} not in registry (suite_family={_FLAGS.suite_family}).')

  agent_kind = _FLAGS.agent.strip().lower()
  beam_width_val = int(_FLAGS.beam_width.strip()) if _FLAGS.beam_width else 2
  n_vals = _parse_ints(_FLAGS.n_values)
  total_beams_vals = _parse_ints(_FLAGS.total_beams)
  lookahead_k_vals = _parse_ints(_FLAGS.lookahead_k)
  rows: list[dict] = []

  for task_name in task_names:
    task_type = reg[task_name]
    task_type.set_device_time(env)

    for instance_id in range(_FLAGS.n_task_combinations):
      # Deterministic params for this (task, instance) so all budgets see same instance
      seed = _FLAGS.task_seed + (hash(task_name) % 10000) + instance_id * 10000
      random.seed(seed)
      params = task_type.generate_random_params()
      params[constants.EpisodeConstants.SEED] = seed

      if agent_kind == 'best_of_n':
        for n in n_vals:
          budget_label = f'n={n}'
          success, steps = _run_one(
              env=env,
              task_type=task_type,
              agent_kind=agent_kind,
              budget_label=budget_label,
              n=n,
              total_beams=None,
              beam_width=None,
              lookahead_k=None,
              max_steps=_FLAGS.max_steps,
              temp=_FLAGS.temp,
              policy_llm=policy_llm,
              verifier_llm=verifier_llm,
              params=params,
          )
          rows.append({
              'task_name': task_name,
              'instance_id': instance_id,
              'agent': agent_kind,
              'budget_label': budget_label,
              'success': int(success),
              'steps': steps,
          })
          print(f'  {task_name} i{instance_id} {budget_label} -> success={success}, steps={steps}')

      elif agent_kind == 'beam':
        for total_beams in total_beams_vals:
          if total_beams % beam_width_val != 0:
            logging.warning(
                'Skipping total_beams=%d (not divisible by beam_width=%d)',
                total_beams, beam_width_val,
            )
            continue
          budget_label = f'N={total_beams}_M={beam_width_val}'
          success, steps = _run_one(
              env=env,
              task_type=task_type,
              agent_kind=agent_kind,
              budget_label=budget_label,
              n=None,
              total_beams=total_beams,
              beam_width=beam_width_val,
              lookahead_k=None,
              max_steps=_FLAGS.max_steps,
              temp=_FLAGS.temp,
              policy_llm=policy_llm,
              verifier_llm=verifier_llm,
              params=params,
          )
          rows.append({
              'task_name': task_name,
              'instance_id': instance_id,
              'agent': agent_kind,
              'budget_label': budget_label,
              'success': int(success),
              'steps': steps,
          })
          print(f'  {task_name} i{instance_id} {budget_label} -> success={success}, steps={steps}')

      elif agent_kind == 'lookahead':
        if len(total_beams_vals) != 1:
          logging.warning(
              'Lookahead: using first total_beams only: %s', total_beams_vals
          )
        N = total_beams_vals[0]
        if N % beam_width_val != 0:
          raise ValueError(
              f'total_beams {N} not divisible by beam_width {beam_width_val}'
          )
        for k in lookahead_k_vals:
          budget_label = f'N={N}_M={beam_width_val}_k={k}'
          success, steps = _run_one(
              env=env,
              task_type=task_type,
              agent_kind=agent_kind,
              budget_label=budget_label,
              n=None,
              total_beams=N,
              beam_width=beam_width_val,
              lookahead_k=k,
              max_steps=_FLAGS.max_steps,
              temp=_FLAGS.temp,
              policy_llm=policy_llm,
              verifier_llm=verifier_llm,
              params=params,
          )
          rows.append({
              'task_name': task_name,
              'instance_id': instance_id,
              'agent': agent_kind,
              'budget_label': budget_label,
              'success': int(success),
              'steps': steps,
          })
          print(f'  {task_name} i{instance_id} {budget_label} -> success={success}, steps={steps}')

  env.close()

  # Write CSV
  out = _FLAGS.output_csv
  fieldnames = ['task_name', 'instance_id', 'agent', 'budget_label', 'success', 'steps']
  with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    w.writerows(rows)
  print(f'\nWrote {len(rows)} rows to {os.path.abspath(out)}')

  # Benchmark summary: mean success rate per budget_label (大家认可的分数)
  by_budget = {}
  for r in rows:
    bl = r['budget_label']
    if bl not in by_budget:
      by_budget[bl] = []
    by_budget[bl].append(r['success'])
  print('\n========== Benchmark score (mean success rate) ==========')
  for budget_label in sorted(by_budget.keys(), key=lambda x: (len(x), x)):
    rates = by_budget[budget_label]
    mean_sr = sum(rates) / len(rates) if rates else 0.0
    print(f'  {budget_label}: {mean_sr:.2%}  ({sum(rates)}/{len(rates)})')
  print('==========================================================')


def main(argv: Sequence[str]) -> None:
  del argv
  _main()


if __name__ == '__main__':
  app.run(main)
