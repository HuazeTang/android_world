"""Trajectory DB: store full trajectory as obs -> reason -> action -> obs -> ...

Schema:
  runs: id, task_name, goal, started_at, ended_at
  trajectory_steps: id, run_id, step_index,
                    obs_prompt, obs_ui_elements_json, obs_screenshot_paths_json,
                    reason, action_json,
                    created_at
Screenshots are saved under images_dir and paths stored in the step row.
"""

import dataclasses
import json
import os
import sqlite3
import time
from typing import Any, Optional

import numpy as np
from PIL import Image

def _serialize_ui_elements(ui_elements: list[Any]) -> str:
  """Serialize list of UIElement to JSON string."""
  if not ui_elements:
    return '[]'
  out = []
  for e in ui_elements:
    d = dataclasses.asdict(e) if dataclasses.is_dataclass(e) else {}
    # BoundingBox etc. become dicts via asdict
    out.append(d)
  return json.dumps(out, ensure_ascii=False)


def _serialize_action(action: Any) -> str:
  """Serialize action (JSONAction or dict or raw string) to JSON string."""
  if action is None:
    return 'null'
  if isinstance(action, str):
    return json.dumps({'raw': action})
  if dataclasses.is_dataclass(action):
    return json.dumps(dataclasses.asdict(action), ensure_ascii=False)
  if isinstance(action, dict):
    return json.dumps(action, ensure_ascii=False)
  return json.dumps({'raw': str(action)})


class TrajectoryLogger:
  """Logs agent trajectory: obs (prompt, UI elements, screenshots) -> reason -> action per step."""

  def __init__(self, db_path: str, images_dir: str):
    self.db_path = db_path
    self.images_dir = images_dir
    os.makedirs(self.images_dir, exist_ok=True)
    self._init_db()

  def _init_db(self) -> None:
    with sqlite3.connect(self.db_path) as conn:
      cur = conn.cursor()
      cur.execute('''
        CREATE TABLE IF NOT EXISTS runs (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          task_name TEXT,
          goal TEXT,
          started_at TEXT,
          ended_at TEXT
        )
      ''')
      cur.execute('''
        CREATE TABLE IF NOT EXISTS trajectory_steps (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          run_id INTEGER NOT NULL,
          step_index INTEGER NOT NULL,
          obs_prompt TEXT,
          obs_ui_elements_json TEXT,
          obs_screenshot_paths_json TEXT,
          reason TEXT,
          action_json TEXT,
          created_at TEXT,
          FOREIGN KEY(run_id) REFERENCES runs(id)
        )
      ''')
      conn.commit()

  def start_run(self, task_name: str = '', goal: str = '') -> int:
    """Start a new run. Returns run_id."""
    with sqlite3.connect(self.db_path) as conn:
      cur = conn.cursor()
      cur.execute(
        'INSERT INTO runs (task_name, goal, started_at) VALUES (?, ?, ?)',
        (task_name, goal, time.strftime('%Y-%m-%d %H:%M:%S')),
      )
      run_id = cur.lastrowid
      conn.commit()
    return run_id or 0

  def end_run(self, run_id: int) -> None:
    """Mark run as ended."""
    with sqlite3.connect(self.db_path) as conn:
      cur = conn.cursor()
      cur.execute(
        'UPDATE runs SET ended_at = ? WHERE id = ?',
        (time.strftime('%Y-%m-%d %H:%M:%S'), run_id),
      )
      conn.commit()

  def log_step(
      self,
      run_id: int,
      step_index: int,
      obs_prompt: str,
      obs_ui_elements: list[Any],
      obs_screenshots: list[np.ndarray],
      reason: str,
      action: Any,
  ) -> None:
    """Append one trajectory step: obs -> reason -> action.

    Args:
      run_id: From start_run().
      step_index: 0-based step index.
      obs_prompt: Full text prompt for this step (goal + history + UI text).
      obs_ui_elements: List of UIElement (or dict) for this observation.
      obs_screenshots: List of screenshots (numpy arrays) for this step.
      reason: Model reasoning text.
      action: Executed action (JSONAction, dict, or raw string).
    """
    paths = []
    for idx, img in enumerate(obs_screenshots):
      if not isinstance(img, np.ndarray):
        continue
      filename = f'run_{run_id}_step_{step_index}_img_{idx}.jpg'
      filepath = os.path.join(self.images_dir, filename)
      try:
        Image.fromarray(img).save(filepath, 'JPEG')
        paths.append(filename)
      except Exception as e:
        paths.append(f'error:{e}')
    paths_json = json.dumps(paths)

    ui_json = _serialize_ui_elements(obs_ui_elements)
    action_json = _serialize_action(action)

    with sqlite3.connect(self.db_path) as conn:
      cur = conn.cursor()
      cur.execute(
        '''INSERT INTO trajectory_steps (
             run_id, step_index,
             obs_prompt, obs_ui_elements_json, obs_screenshot_paths_json,
             reason, action_json, created_at
           ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)''',
        (
          run_id,
          step_index,
          obs_prompt,
          ui_json,
          paths_json,
          reason or '',
          action_json,
          time.strftime('%Y-%m-%d %H:%M:%S'),
        ),
      )
      conn.commit()


def step_data_to_trajectory_args(step_data: dict[str, Any]) -> dict[str, Any]:
  """Convert M3A step_data (from AgentInteractionResult.data) to kwargs for log_step.

  Returns dict with keys: obs_prompt, obs_ui_elements, obs_screenshots, reason, action.
  """
  obs_prompt = step_data.get('action_prompt') or ''
  obs_ui_elements = step_data.get('before_ui_elements') or []
  # Screenshots sent to the model: raw + with bbox
  obs_screenshots = []
  if step_data.get('raw_screenshot') is not None:
    obs_screenshots.append(step_data['raw_screenshot'])
  if step_data.get('before_screenshot_with_som') is not None:
    obs_screenshots.append(step_data['before_screenshot_with_som'])
  reason = step_data.get('action_reason') or ''
  action = step_data.get('action_output_json') or step_data.get('action_output')
  return {
    'obs_prompt': obs_prompt,
    'obs_ui_elements': obs_ui_elements,
    'obs_screenshots': obs_screenshots,
    'reason': reason,
    'action': action,
  }
