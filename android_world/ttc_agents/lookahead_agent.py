"""Lookahead Search Agent (Beam Search + k-step lookahead scoring).

Extends Beam Search by replacing the scoring function with lookahead_score:
  - For each candidate, simulate a path by appending k greedy (temperature=0) steps.
  - Score the path with PRM at the *end* of the simulated path.
  - Prune and execute as in Beam Search.

Cost: N × (k + 1) LLM samples (N initial candidates; each candidate gets k extra
greedy samples for the lookahead path). No env execution during lookahead
(approximation: we use the same screenshot for all k steps).

Paper-style configs:
  - k=1, M=sqrt(N)
  - k=3, M=sqrt(N)
  - k=3, M=4
"""

import math
import re
import time
from typing import Optional

from absl import logging
from android_world.agents import agent_utils
from android_world.agents import base_agent
from android_world.agents import m3a_utils
from android_world.agents.m3a import _action_selection_prompt
from android_world.agents.m3a import _generate_ui_elements_description_list
from android_world.agents.m3a import _summarize_prompt
from android_world.env import json_action

from android_world.ttc_agents.beam_search_agent import BeamSearchAgent


LOOKAHEAD_NEXT_STEP_PREFIX = (
    'You are continuing a planned sequence of actions. So far you have planned:\n'
    '{path_description}\n\n'
    'Using the SAME current screenshot and goal below, output the NEXT single action '
    'you would take after this plan. Output in the same format: Reason: ...\\nAction: {{...}}\n\n'
)


def _action_selection_prompt_with_planned_path(
    goal: str,
    history: list[str],
    ui_elements: str,
    path_description: str,
    additional_guidelines: list[str] | None = None,
) -> str:
  """Action selection prompt with a prefix describing the planned path so far."""
  base_prompt = _action_selection_prompt(
      goal=goal,
      history=history,
      ui_elements=ui_elements,
      additional_guidelines=additional_guidelines,
  )
  prefix = LOOKAHEAD_NEXT_STEP_PREFIX.format(path_description=path_description)
  return prefix + '\n' + base_prompt


def _is_finished(candidate: dict) -> bool:
  """True if the candidate action is status or answer (terminal)."""
  action_str = candidate.get('action_str') or ''
  if not action_str:
    return True
  try:
    import ast
    import json
    match = re.search(r'\{.*?\}', action_str, re.DOTALL)
    if match:
      try:
        obj = ast.literal_eval(match.group())
      except (SyntaxError, ValueError):
        try:
          obj = json.loads(match.group())
        except (SyntaxError, ValueError):
          return False
      atype = (obj.get('action_type') or '').lower()
      return atype in ('status', 'answer')
  except Exception:
    pass
  return False


class LookaheadBeamSearchAgent(BeamSearchAgent):
  """Beam search with k-step lookahead scoring: score = PRM(simulated_path_end)."""

  def __init__(
      self,
      env,
      llm,
      name: str = 'LookaheadBeamSearchAgent',
      wait_after_action_seconds: float = 2.0,
      total_beams: int = 6,
      beam_width: int = 2,
      max_steps: int = 40,
      generation_temperature: float = 0.7,
      max_ui_elements_in_prompt: int = 30,
      max_history_steps: int = 5,
      verifier_llm=None,
      lookahead_k: int = 1,
  ):
    super().__init__(
        env=env,
        llm=llm,
        name=name,
        wait_after_action_seconds=wait_after_action_seconds,
        total_beams=total_beams,
        beam_width=beam_width,
        max_steps=max_steps,
        generation_temperature=generation_temperature,
        max_ui_elements_in_prompt=max_ui_elements_in_prompt,
        max_history_steps=max_history_steps,
        verifier_llm=verifier_llm,
    )
    self.lookahead_k = max(0, lookahead_k)

  def _greedy_sample(
      self,
      goal: str,
      history_str: list,
      before_ui_elements_list: str,
      before_screenshot,
      path_so_far: list[dict],
      raw_screenshot,
  ) -> Optional[dict]:
    """One greedy (temperature=0) next step given current state and path so far.

    Returns a candidate dict with reason, action_str, etc., or None on failure.
    """
    path_lines = []
    for i, step in enumerate(path_so_far, 1):
      reason = step.get('reason') or '(no reason)'
      action = step.get('action_str') or '(no action)'
      path_lines.append(f'  Step {i}: Reason: {reason[:80]}... ; Action: {action}')
    path_description = '\n'.join(path_lines) if path_lines else '  (none yet)'

    prompt = _action_selection_prompt_with_planned_path(
        goal=goal,
        history=history_str,
        ui_elements=before_ui_elements_list,
        path_description=path_description,
        additional_guidelines=getattr(self, 'additional_guidelines', None) or [],
    )

    original_temp = getattr(self.llm, 'temperature', 0.0)
    if hasattr(self.llm, 'temperature'):
      self.llm.temperature = 0.0
    if hasattr(self.llm, 'wrapped') and hasattr(self.llm.wrapped, 'temperature'):
      self.llm.wrapped.temperature = 0.0

    try:
      action_output, is_safe, raw_response = self.llm.predict_mm(
          prompt,
          [raw_screenshot, before_screenshot],
      )
      if is_safe is False or not raw_response:
        return None
      reason, action_str = m3a_utils.parse_reason_action_output(action_output)
      if (not reason) or (not action_str):
        return None
      return {
          'raw_output': action_output,
          'reason': reason,
          'action_str': action_str,
          'score': 0.0,
      }
    except Exception as e:
      logging.warning('Greedy lookahead sample failed: %s', e)
      return None
    finally:
      if hasattr(self.llm, 'temperature'):
        self.llm.temperature = original_temp
      if hasattr(self.llm, 'wrapped') and hasattr(self.llm.wrapped, 'temperature'):
        self.llm.wrapped.temperature = original_temp

  def _lookahead_score(
      self,
      candidate: dict,
      k: int,
      goal: str,
      history_str: list,
      before_ui_elements_list: str,
      before_screenshot,
      raw_screenshot,
  ) -> float:
    """Lookahead score: simulate path with k greedy steps, return PRM score at end.

    simulated_path = [candidate]; for i=1..k: if finished(path[-1]) break;
    next_step = greedy_sample(path); path.append(next_step)
    score = PRM(path[-1])
    """
    path = [candidate]
    for i in range(k):
      if _is_finished(path[-1]):
        break
      next_step = self._greedy_sample(
          goal=goal,
          history_str=history_str,
          before_ui_elements_list=before_ui_elements_list,
          before_screenshot=before_screenshot,
          path_so_far=path,
          raw_screenshot=raw_screenshot,
      )
      if next_step is None:
        break
      path.append(next_step)

    # Score the end of the simulated path with PRM
    last = path[-1]
    return self._prm_predict(
        last,
        goal=goal,
        history_str=history_str,
        before_ui_elements_list=before_ui_elements_list,
        before_screenshot=before_screenshot,
    )

  def step(self, goal: str):
    """One step: sample N candidates, score with lookahead_score(candidate, k), prune, execute best."""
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
        '----------lookahead beam step %s (N=%d, M=%d, k=%d, top_k=%d)----------',
        current_step,
        self.total_beams,
        self.beam_width,
        self.lookahead_k,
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

    # If all candidates parse failed, re-call policy once (no verifier).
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

    # Parse-failed: no verifier, direct negative score
    for idx, cand in enumerate(candidates):
      if not cand.get('action_str'):
        candidates[idx]['score'] = -10.0
    # Dedupe by action_str; score with lookahead_score(candidate, k, PRM)
    unique_candidates = {}
    for idx, cand in enumerate(candidates):
      if cand.get('action_str'):
        if cand['action_str'] not in unique_candidates:
          unique_candidates[cand['action_str']] = []
        unique_candidates[cand['action_str']].append(idx)

    for action_str_key, indices in unique_candidates.items():
      cand = candidates[indices[0]]
      score = self._lookahead_score(
          cand,
          self.lookahead_k,
          goal=goal,
          history_str=history_str,
          before_ui_elements_list=before_ui_elements_list,
          before_screenshot=before_screenshot,
          raw_screenshot=step_data['raw_screenshot'],
      )
      for idx in indices:
        candidates[idx]['score'] = score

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
    print(f'--- Sampled N={self.total_beams} (lookahead k={self.lookahead_k}, PRM scores) ---')
    for i, cand in enumerate(candidates):
      action_str = cand.get('action_str') or '(parse failed)'
      score = cand.get('score', 0.0)
      reason = cand.get('reason') or '(no reason)'
      reason_short = (reason[:100] + '...') if len(reason) > 100 else reason
      print(f'  [{i+1}/{self.total_beams}] score: {score} | action: {action_str}')
      print(f'       reason: {reason_short}')
    if not candidates:
      print('  (no candidates generated)')
    print(f'--- Prune: top_k={self._top_k} ---')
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

    print('--- Selected action (best of top_k, lookahead) ---')
    print(f'  action: {action}')
    print(f'  reason: {reason}')
    print(f'  score:  {best_score}')

    try:
      extracted = agent_utils.extract_json(action)
      if extracted is None:
        raise ValueError(f'Could not extract JSON from action: {action}')
      converted_action = json_action.JSONAction(**extracted)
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


def suggested_config(
    name: str,
    N: Optional[int] = None,
) -> tuple[int, int, int]:
  """Suggested (total_beams, beam_width, lookahead_k) for paper configs.

  - 'k1_sqrt': k=1, M=sqrt(N), default N=9 -> M=3
  - 'k3_sqrt': k=3, M=sqrt(N), default N=9 -> M=3
  - 'k3_M4': k=3, M=4, default N=12
  """
  if name == 'k1_sqrt':
    N = N or 9
    M = max(1, int(math.isqrt(N)))
    return (N, M, 1)
  if name == 'k3_sqrt':
    N = N or 9
    M = max(1, int(math.isqrt(N)))
    return (N, M, 3)
  if name == 'k3_M4':
    N = N or 12
    return (N, 4, 3)
  raise ValueError(f'Unknown config: {name}. Use k1_sqrt, k3_sqrt, or k3_M4.')
