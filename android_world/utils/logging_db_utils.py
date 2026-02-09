"""公用：LLM 日志 DB 与图片目录路径。

写 DB 的逻辑在 android_world.agents.gelab_agent.LoggingLLMWrapper 里（公用）。
各 run 脚本只需调用 get_logging_paths(suffix) 得到 (db_path, images_dir)，
可配合 .env 的 AGENT_LOG_DB_DIR 统一指定存放目录。
"""

import os


def get_logging_paths(script_suffix: str) -> tuple[str, str]:
  """返回 (db_path, images_dir)，供 LoggingLLMWrapper 使用。

  - 若设置了环境变量 AGENT_LOG_DB_DIR，则 db 和图片都放在该目录下：
    db_path = {AGENT_LOG_DB_DIR}/{script_suffix}.db
    images_dir = {AGENT_LOG_DB_DIR}/{script_suffix}_images
  - 否则：db_path = {script_suffix}.db，images_dir = {script_suffix}_images（当前目录）

  Args:
    script_suffix: 脚本标识，如 'ttc_lookahead', 'ttc_beam_search', 'ttc_best_of_n',
                  'gelab_debug'。

  Returns:
    (db_path, images_dir)
  """
  base = os.environ.get('AGENT_LOG_DB_DIR', '').strip()
  if base:
    db_path = os.path.join(base, f'{script_suffix}.db')
    images_dir = os.path.join(base, f'{script_suffix}_images')
  else:
    db_path = f'{script_suffix}.db'
    images_dir = f'{script_suffix}_images'
  return db_path, images_dir
