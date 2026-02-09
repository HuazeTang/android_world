"""Beam Search Agent (paper algorithm).

Input:
  - N: total_beams (total number of candidates per step)
  - M: beam_width (single-step expansion width; keep top N/M after prune)
  - PRM: process reward model (verifier scores candidate)
  - max_steps: maximum steps (e.g. 40)

Output: best trajectory (sequence of executed actions).

Algorithm:
  1. Initialize: candidates = PRM_sample_first_step(N)   # N first-step actions
  2. For step = 1 to max_steps:
      2.1 Score: for each candidate, score[candidate] = PRM.predict(candidate)
      2.2 Prune: top_candidates = top_k(candidates, k=N/M)
      2.3 Expand: new_candidates = []; for each c in top_candidates, for j=1..M:
              new_candidates.append(extend_one_step(c)); candidates = new_candidates
      2.4 Execute best (top_candidates[0]); if done, break
  3. Return best trajectory (best_of_n_weighted at end = executed path)

With a single env we cannot maintain N distinct trajectories. We approximate:
  - Each step: sample N candidates from current state, score with PRM, prune to top N/M,
    execute the best one. Next step we sample N new candidates from the new state (expand).
"""

import re
import time
from typing import Optional

from absl import logging
from android_world.agents import base_agent
from android_world.agents import infer
from android_world.agents import m3a
from android_world.agents import m3a_utils
from android_world.agents import agent_utils
from android_world.env import interface
from android_world.env import json_action

from android_world.agents.m3a import _generate_ui_elements_description_list
from android_world.agents.m3a import _action_selection_prompt
from android_world.agents.m3a import _summarize_prompt

VERIFIER_PROMPT_TEMPLATE = (
    'You are an expert Android operator verifier.\n'
    'Your goal is to evaluate if a proposed action is the best next step to achieve the user\'s goal.\n\n'
    'Goal: {goal}\n'
    'History of actions:\n{history}\n\n'
    'Current Screen State (see attached image and UI elements):\n{ui_elements}\n\n'
    'Proposed Action to Evaluate:\n{action}\n'
    'Reasoning provided for this action:\n{reason}\n\n'
    'Evaluate this action carefully.\n'
    '1. Is it valid and safe? (e.g. index exists, app is installed)\n'
    '2. Does it make progress towards the goal?\n'
    '3. Is it the most efficient step?\n\n'
    'Output a score from 0 to 10, where 10 is a perfect/necessary step and 0 is completely wrong or harmful.\n'
    'Also provide a brief justification.\n'
    'Format:\n'
    'Justification: ...\n'
    'Score: <number>'
)


class BeamSearchAgent(m3a.M3A):
  """Beam search: N total beams, M expansion width, PRM scores, prune to N/M, execute best."""

  def __init__(
      self,
      env: interface.AsyncEnv,
      llm: infer.MultimodalLlmWrapper,
      name: str = 'BeamSearchAgent',
      wait_after_action_seconds: float = 2.0,
      total_beams: int = 6,
      beam_width: int = 2,
      max_steps: int = 40,
      generation_temperature: float = 0.7,
      max_ui_elements_in_prompt: int = 30,
      max_history_steps: int = 5,
      verifier_llm: Optional[infer.MultimodalLlmWrapper] = None,
  ):
    super().__init__(env, llm, name, wait_after_action_seconds)
    self.total_beams = total_beams  # N
    self.beam_width = beam_width    # M; we keep top N/M
    self.max_steps = max_steps
    self.generation_temperature = generation_temperature
    self.max_ui_elements_in_prompt = max_ui_elements_in_prompt
    self.max_history_steps = max_history_steps
    self._verifier_llm = verifier_llm if verifier_llm is not None else llm
    if total_beams % beam_width != 0:
      raise ValueError('total_beams must be divisible by beam_width (N/M must be integer).')
    self._top_k = total_beams // beam_width  # N/M

  def _parse_verifier_score(self, text: str) -> float:
    try:
      match = re.search(r'Score:\s*([0-9.]+)', text, re.IGNORECASE)
      if match:
        return float(match.group(1))
      numbers = re.findall(r"[-+]?\d*\.\d+|\d+", text)
      if numbers:
        return float(numbers[-1])
      return 0.0
    except Exception:
      return 0.0

  def _prm_predict(self, candidate: dict, goal: str, history_str: list, before_ui_elements_list: str,
                   before_screenshot) -> float:
    """PRM: process reward model scores one candidate (action) given state and goal."""
    verifier_prompt = VERIFIER_PROMPT_TEMPLATE.format(
        goal=goal,
        history='\n'.join(history_str) if history_str else 'None',
        ui_elements=before_ui_elements_list,
        action=candidate['action_str'],
        reason=candidate.get('reason') or '',
    )
    try:
      v_out, _, _ = self._verifier_llm.predict_mm(verifier_prompt, [before_screenshot])
      return self._parse_verifier_score(v_out)
    except Exception as e:
      logging.error('PRM/Verifier failed: %s', e)
      return 0.0

  def _sample_first_step(self, N: int, action_prompt: str, raw_screenshot, before_screenshot,
                         goal: str, history_str: list, before_ui_elements_list: str
                         ) -> list[dict]:
    """PRM_sample_first_step(N): generate N first-step action candidates."""
    return self._sample_n_candidates(
        N, action_prompt, raw_screenshot, before_screenshot,
        goal, history_str, before_ui_elements_list,
    )

  def _sample_n_candidates(
      self, N: int, action_prompt: str, raw_screenshot, before_screenshot,
      goal: str, history_str: list, before_ui_elements_list: str,
  ) -> list[dict]:
    """Sample N action candidates from current state (for first step or extend)."""
    original_temp = getattr(self.llm, 'temperature', 0.0)
    if hasattr(self.llm, 'temperature'):
      self.llm.temperature = self.generation_temperature
    if hasattr(self.llm, 'wrapped') and hasattr(self.llm.wrapped, 'temperature'):
      self.llm.wrapped.temperature = self.generation_temperature

    candidates = []
    for i in range(N):
      logging.info('Sampling candidate %d/%d...', i + 1, N)
      try:
        action_output, is_safe, raw_response = self.llm.predict_mm(
            action_prompt,
            [raw_screenshot, before_screenshot],
        )
        if is_safe is False:
          candidates.append({
              'raw_output': 'Reason: Safety Triggered\nAction: {"action_type": "status", "goal_status": "infeasible"}',
              'reason': 'Safety Triggered',
              'action_str': '{"action_type": "status", "goal_status": "infeasible"}',
              'score': -1.0,
          })
          continue
        if not raw_response:
          logging.warning('Empty response from LLM')
          continue
        reason, action_str = m3a_utils.parse_reason_action_output(action_output)
        if (not reason) or (not action_str):
          candidates.append({
              'raw_output': action_output,
              'reason': None,
              'action_str': None,
              'score': -10.0,
          })
        else:
          candidates.append({
              'raw_output': action_output,
              'reason': reason,
              'action_str': action_str,
              'score': 0.0,
          })
      except Exception as e:
        logging.error('Error generating candidate %d: %s', i, e)

    if hasattr(self.llm, 'temperature'):
      self.llm.temperature = original_temp
    if hasattr(self.llm, 'wrapped') and hasattr(self.llm.wrapped, 'temperature'):
      self.llm.wrapped.temperature = original_temp

    return candidates

  def step(self, goal: str) -> base_agent.AgentInteractionResult:
    """One iteration: 2.1 Score, 2.2 Prune top N/M, 2.3 (expand = next step), 2.4 Execute best."""
    step_data = {
        'raw_screenshot': None,
        'before_screenshot_with_som': None,
        'before_ui_elements': [],
        'after_screenshot_with_som': None,
        'action_prompt': None,
        'candidates': [],
        'top_candidates': [],
        'selected_candidate_index': -1,
        'action_output': None,
        'action_output_json': None,
        'action_reason': None,
        'action_raw_response': None,
        'summary_prompt': None,
        'summary': None,
        'summary_raw_response': None,
    }
    current_step = len(self.history) + 1
    logging.info(
        '----------beam search step %s (N=%d, M=%d, top_k=%d)----------',
        str(current_step),
        self.total_beams,
        self.beam_width,
        self._top_k,
    )

    state = self.get_post_transition_state()
    logical_screen_size = self.env.logical_screen_size
    orientation = self.env.orientation
    physical_frame_boundary = self.env.physical_frame_boundary

    before_ui_elements = state.ui_elements
    step_data['before_ui_elements'] = before_ui_elements
    before_ui_elements_list = _generate_ui_elements_description_list(
        before_ui_elements, logical_screen_size
    )
    ui_lines = before_ui_elements_list.strip().split('\n')
    if len(ui_lines) > self.max_ui_elements_in_prompt:
      total_ui = len(ui_lines)
      ui_lines = ui_lines[: self.max_ui_elements_in_prompt]
      before_ui_elements_list = '\n'.join(ui_lines) + (
          f'\n... ({total_ui} total, showing first {self.max_ui_elements_in_prompt})'
      )

    step_data['raw_screenshot'] = state.pixels.copy()
    before_screenshot = state.pixels.copy()

    for index, ui_element in enumerate(before_ui_elements):
      if m3a_utils.validate_ui_element(ui_element, logical_screen_size):
        m3a_utils.add_ui_element_mark(
            before_screenshot,
            ui_element,
            index,
            logical_screen_size,
            physical_frame_boundary,
            orientation,
        )
    step_data['before_screenshot_with_som'] = before_screenshot.copy()

    history_str = [
        'Step ' + str(i + 1) + '- ' + step_info['summary']
        for i, step_info in enumerate(self.history)
    ]
    if len(history_str) > self.max_history_steps:
      history_str = history_str[-self.max_history_steps :]

    action_prompt = _action_selection_prompt(
        goal,
        history_str,
        before_ui_elements_list,
        self.additional_guidelines,
    )
    step_data['action_prompt'] = action_prompt

    # 1. Initialize / Expand: N candidates. If all parse failed, re-call policy once (no verifier).
    max_parse_failed_retries = 1
    for attempt in range(max_parse_failed_retries + 1):
      if current_step == 1:
        candidates = self._sample_first_step(
            self.total_beams,
            action_prompt,
            step_data['raw_screenshot'],
            before_screenshot,
            goal,
            history_str,
            before_ui_elements_list,
        )
      else:
        candidates = self._sample_n_candidates(
            self.total_beams,
            action_prompt,
            step_data['raw_screenshot'],
            before_screenshot,
            goal,
            history_str,
            before_ui_elements_list,
        )
      if any(c.get('action_str') for c in candidates):
        break
      if attempt < max_parse_failed_retries:
        logging.info(
            'All %d candidates parse failed; re-calling policy model (no verifier).',
            len(candidates),
        )

    # Dedupe by action_str for verifier (score once per unique action)
    # Parse-failed: no verifier, direct negative score
    for idx, cand in enumerate(candidates):
      if not cand.get('action_str'):
        candidates[idx]['score'] = -10.0
    unique_candidates = {}
    for idx, cand in enumerate(candidates):
      if cand.get('action_str'):
        if cand['action_str'] not in unique_candidates:
          unique_candidates[cand['action_str']] = []
        unique_candidates[cand['action_str']].append(idx)

    # 2.1 Score: PRM.predict(candidate) for each (only for parse-ok candidates)
    for action_str, indices in unique_candidates.items():
      cand = candidates[indices[0]]
      score = self._prm_predict(
          cand, goal, history_str, before_ui_elements_list, before_screenshot
      )
      for idx in indices:
        candidates[idx]['score'] = score

    # 2.2 Prune: top_candidates = top_k(candidates, k=N/M)
    sorted_indices = sorted(
        range(len(candidates)),
        key=lambda i: candidates[i]['score'],
        reverse=True,
    )
    top_candidates = [candidates[i] for i in sorted_indices[: self._top_k]]
    step_data['candidates'] = candidates
    step_data['top_candidates'] = top_candidates
    best_idx = sorted_indices[0]
    best_score = candidates[best_idx]['score']
    step_data['selected_candidate_index'] = best_idx

    print('--- Action prompt (sent to model) ---')
    print(step_data.get('action_prompt') or '(none)')
    print(f'--- Sampled N={self.total_beams} (with PRM scores) ---')
    for i, cand in enumerate(candidates):
      action_str = cand.get('action_str') or '(parse failed)'
      score = cand.get('score', 0.0)
      reason = cand.get('reason') or '(no reason)'
      reason_short = (reason[:100] + '...') if len(reason) > 100 else reason
      raw_out = cand.get('raw_output') or ''
      print(f'  [{i+1}/{self.total_beams}] score: {score} | action: {action_str}')
      print(f'       reason: {reason_short}')
      print(f'       raw_output: {raw_out}')
    if not candidates:
      print('  (no candidates generated)')
    print(f'--- Prune: top_k={self._top_k} (N/M) ---')
    for i, cand in enumerate(top_candidates):
      action_str = cand.get('action_str') or '(parse failed)'
      score = cand.get('score', 0.0)
      mark = ' <- selected' if i == 0 else ''
      print(f'  top[{i}] score: {score} | action: {action_str}{mark}')

    selected_candidate = candidates[best_idx] if candidates else None
    if not selected_candidate or not selected_candidate.get('action_str'):
      logging.warning('No valid candidates generated.')
      step_data['summary'] = 'No valid action candidates generated.'
      self.history.append(step_data)
      return base_agent.AgentInteractionResult(False, step_data)

    action_output = selected_candidate['raw_output']
    reason = selected_candidate['reason']
    action = selected_candidate['action_str']
    step_data['action_output'] = action_output
    step_data['action_reason'] = reason

    print('--- Selected action (best of top_k) ---')
    print(f'  action: {action}')
    print(f'  reason: {reason}')
    print(f'  score:  {best_score}')

    try:
      converted_action = json_action.JSONAction(
          **agent_utils.extract_json(action),
      )
      step_data['action_output_json'] = converted_action
    except Exception:
      logging.info('Failed to convert the output to a valid action.')
      step_data['summary'] = 'Failed to convert output to valid action.'
      self.history.append(step_data)
      return base_agent.AgentInteractionResult(False, step_data)

    action_index = converted_action.index
    num_ui_elements = len(before_ui_elements)
    if (
        converted_action.action_type
        in ['click', 'long_press', 'input_text', 'scroll']
        and action_index is not None
    ):
      if action_index >= num_ui_elements:
        step_data['summary'] = 'Index out of range.'
        self.history.append(step_data)
        return base_agent.AgentInteractionResult(False, step_data)
      m3a_utils.add_ui_element_mark(
          step_data['raw_screenshot'],
          before_ui_elements[action_index],
          action_index,
          logical_screen_size,
          physical_frame_boundary,
          orientation,
      )

    if converted_action.action_type == 'status':
      if converted_action.goal_status == 'infeasible':
        logging.info('Agent stopped since it thinks mission impossible.')
      step_data['summary'] = 'Agent thinks the request has been completed.'
      self.history.append(step_data)
      return base_agent.AgentInteractionResult(True, step_data)

    if converted_action.action_type == 'answer':
      logging.info('Agent answered with: %s', converted_action.text)

    try:
      self.env.execute_action(converted_action)
    except Exception as e:
      logging.info('Failed to execute action: %s', e)
      step_data['summary'] = f'Failed to execute action: {e}'
      return base_agent.AgentInteractionResult(False, step_data)

    time.sleep(self.wait_after_action_seconds)

    state = self.env.get_state(wait_to_stabilize=False)
    after_ui_elements = state.ui_elements
    after_ui_elements_list = _generate_ui_elements_description_list(
        after_ui_elements, self.env.logical_screen_size
    )
    after_screenshot = state.pixels.copy()
    for index, ui_element in enumerate(after_ui_elements):
      if m3a_utils.validate_ui_element(ui_element, self.env.logical_screen_size):
        m3a_utils.add_ui_element_mark(
            after_screenshot,
            ui_element,
            index,
            self.env.logical_screen_size,
            physical_frame_boundary,
            orientation,
        )
    m3a_utils.add_screenshot_label(step_data['before_screenshot_with_som'], 'before')
    m3a_utils.add_screenshot_label(after_screenshot, 'after')
    step_data['after_screenshot_with_som'] = after_screenshot.copy()

    summary_prompt = _summarize_prompt(
        action,
        reason,
        goal,
        before_ui_elements_list,
        after_ui_elements_list,
    )
    summary, is_safe, raw_response = self.llm.predict_mm(
        summary_prompt,
        [before_screenshot, after_screenshot],
    )
    if is_safe is False:
      summary = 'Summary triggered LLM safety classifier.'

    step_data['summary_prompt'] = summary_prompt
    step_data['summary'] = (
        f'Action selected: {action}. {summary}' if raw_response else 'Error in summarization.'
    )
    step_data['summary_raw_response'] = raw_response

    self.history.append(step_data)
    return base_agent.AgentInteractionResult(False, step_data)
