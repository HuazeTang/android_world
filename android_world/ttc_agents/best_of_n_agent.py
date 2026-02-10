"""Best-of-N Weighted Agent (TTC Baseline)."""

import time
import re
from typing import Any, Optional, Tuple
import numpy as np
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from absl import logging
from android_world.agents import base_agent
from android_world.agents import infer
from android_world.agents import m3a
from android_world.agents import m3a_utils
from android_world.agents import agent_utils
from android_world.env import interface
from android_world.env import json_action

# Re-use M3A prompt templates and helpers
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

class BestOfNAgent(m3a.M3A):
  """Agent that uses Best-of-N sampling with a verifier to select actions."""

  def __init__(
      self,
      env: interface.AsyncEnv,
      llm: infer.MultimodalLlmWrapper,
      name: str = 'BestOfNAgent',
      wait_after_action_seconds: float = 2.0,
      n: int = 3,
      generation_temperature: float = 0.7,
      verifier_llm: Optional[infer.MultimodalLlmWrapper] = None,
  ):
    super().__init__(env, llm, name, wait_after_action_seconds)
    self.n = n
    self.generation_temperature = generation_temperature
    self.verifier_llm = verifier_llm  # If set, use for scoring; else use self.llm

  def _parse_verifier_score(self, text: str) -> float:
    """Extracts score from verifier output."""
    try:
      # Look for "Score: 8" or "Score: 8.5" or just a number at the end
      match = re.search(r'Score:\s*([0-9.]+)', text, re.IGNORECASE)
      if match:
        return float(match.group(1))
      # Fallback: look for last number in text
      numbers = re.findall(r"[-+]?\d*\.\d+|\d+", text)
      if numbers:
        return float(numbers[-1])
      return 0.0
    except Exception:
      return 0.0

  def step(self, goal: str) -> base_agent.AgentInteractionResult:
    # ----------------------------------------------------------------
    # 1. Perception (Same as M3A)
    # ----------------------------------------------------------------
    step_data = {
        'raw_screenshot': None,
        'before_screenshot_with_som': None,
        'before_ui_elements': [],
        'after_screenshot_with_som': None,
        'action_prompt': None,
        'candidates': [],  # Store N candidates
        'selected_candidate_index': -1,
        'action_output': None,
        'action_output_json': None,
        'action_reason': None,
        'action_raw_response': None,
        'summary_prompt': None,
        'summary': None,
        'summary_raw_response': None,
    }
    logging.info('----------step %s (Best-of-%d)----------', str(len(self.history) + 1), self.n)

    state = self.get_post_transition_state()
    logical_screen_size = self.env.logical_screen_size
    orientation = self.env.orientation
    physical_frame_boundary = self.env.physical_frame_boundary

    before_ui_elements = state.ui_elements
    step_data['before_ui_elements'] = before_ui_elements
    before_ui_elements_list = _generate_ui_elements_description_list(
        before_ui_elements, logical_screen_size
    )
    step_data['raw_screenshot'] = state.pixels.copy()
    before_screenshot = state.pixels.copy()
    
    # Draw SoM (Set-of-Mark)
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

    # ----------------------------------------------------------------
    # 2. Action Generation (Best-of-N Loop)
    # ----------------------------------------------------------------
    history_str = [
        'Step ' + str(i + 1) + '- ' + step_info['summary']
        for i, step_info in enumerate(self.history)
    ]
    
    action_prompt = _action_selection_prompt(
        goal,
        history_str,
        before_ui_elements_list,
        self.additional_guidelines,
    )
    step_data['action_prompt'] = action_prompt

    # Save original temperature to restore later
    original_temp = getattr(self.llm, 'temperature', 0.0)
    # Temporarily set higher temperature for diversity
    if hasattr(self.llm, 'temperature'):
        self.llm.temperature = self.generation_temperature
    
    # If wrapped (e.g. LoggingLLMWrapper), try to set inner temperature too
    if hasattr(self.llm, 'wrapped') and hasattr(self.llm.wrapped, 'temperature'):
         self.llm.wrapped.temperature = self.generation_temperature

    candidates = []
    for i in range(self.n):
        logging.info("Generating candidate %d/%d...", i + 1, self.n)
        try:
            action_output, is_safe, raw_response = self.llm.predict_mm(
                action_prompt,
                [
                    step_data['raw_screenshot'],
                    before_screenshot,
                ],
            )
            if is_safe is False:
                candidates.append({
                    'raw_output': f"Reason: Safety Triggered\nAction: {{\"action_type\": \"status\", \"goal_status\": \"infeasible\"}}",
                    'reason': "Safety Triggered",
                    'action_str': "{\"action_type\": \"status\", \"goal_status\": \"infeasible\"}",
                    'score': -1.0
                })
                continue
            if not raw_response:
                logging.warning("Empty response from LLM")
                continue
            reason, action_str = m3a_utils.parse_reason_action_output(action_output)
            if (not reason) or (not action_str):
                candidates.append({
                    'raw_output': action_output,
                    'reason': None,
                    'action_str': None,
                    'score': -10.0
                })
            else:
                candidates.append({
                    'raw_output': action_output,
                    'reason': reason,
                    'action_str': action_str,
                    'score': 0.0
                })
        except Exception as e:
            logging.error("Error generating candidate %d: %s", i, e)

    # Restore temperature
    if hasattr(self.llm, 'temperature'):
        self.llm.temperature = original_temp
    if hasattr(self.llm, 'wrapped') and hasattr(self.llm.wrapped, 'temperature'):
         self.llm.wrapped.temperature = original_temp

    # ----------------------------------------------------------------
    # 3. Action Evaluation (Verifier)
    # ----------------------------------------------------------------
    best_score = -100.0
    best_idx = 0

    # Parse-failed: no verifier, direct negative score
    for idx, cand in enumerate(candidates):
        if not cand.get('action_str'):
            candidates[idx]['score'] = -10.0

    # Deduplicate candidates to save compute (optional but good practice)
    # Simple dedupe by action string
    unique_candidates = {} # map action_str to list of indices
    for idx, cand in enumerate(candidates):
        if cand.get('action_str'):
            if cand['action_str'] not in unique_candidates:
                unique_candidates[cand['action_str']] = []
            unique_candidates[cand['action_str']].append(idx)

    # Verify each unique action (parse-ok only)
    for action_str, indices in unique_candidates.items():
        # Pick the first one's reason for verification context
        first_cand_idx = indices[0]
        cand = candidates[first_cand_idx]
        
        verifier_prompt = VERIFIER_PROMPT_TEMPLATE.format(
            goal=goal,
            history='\n'.join(history_str) if history_str else "None",
            ui_elements=before_ui_elements_list,
            action=cand['action_str'],
            reason=cand['reason']
        )
        
        # Call LLM for verification (verifier_llm if provided, else policy llm)
        verifier = self.verifier_llm if self.verifier_llm is not None else self.llm
        try:
            v_out, _, _ = verifier.predict_mm(
                verifier_prompt,
                [before_screenshot],  # Verifier sees the SOM screenshot
            )
            score = self._parse_verifier_score(v_out)
            logging.info(f"Verifier score for action '{action_str}': {score}")
        except Exception as e:
            logging.error(f"Verifier failed: {e}")
            score = 0.0
            
        # Assign score to all identical candidates
        for idx in indices:
            candidates[idx]['score'] = score
            candidates[idx]['verifier_output'] = v_out
    
    # Select best
    for idx, cand in enumerate(candidates):
        if cand['score'] > best_score:
            best_score = cand['score']
            best_idx = idx

    # Print full prompt sent to model (before action output)
    print('--- Action prompt (sent to model) ---')
    print(step_data.get('action_prompt') or '(none)')

    # Print all sampled actions with scores and raw model output
    print('--- Sampled actions (with scores) ---')
    for i, cand in enumerate(candidates):
        action_str = cand.get('action_str') or '(parse failed)'
        score = cand.get('score', 0.0)
        reason = cand.get('reason') or '(no reason)'
        reason_short = (reason[:100] + '...') if len(reason) > 100 else reason
        raw_out = cand.get('raw_output') or ''
        print(f'  [{i+1}/{self.n}] score: {score} | action: {action_str}')
        print(f'       reason: {reason_short}')
        print(f'       raw_output: {raw_out}')
    if not candidates:
        print('  (no candidates generated)')
            
    step_data['candidates'] = candidates
    step_data['selected_candidate_index'] = best_idx
    
    selected_candidate = candidates[best_idx] if candidates else None
    
    if not selected_candidate or not selected_candidate['action_str']:
        # Fallback to failing gracefully
        logging.warning("No valid candidates generated.")
        step_data['summary'] = 'No valid action candidates generated.'
        self.history.append(step_data)
        return base_agent.AgentInteractionResult(False, step_data)

    action_output = selected_candidate['raw_output']
    reason = selected_candidate['reason']
    action = selected_candidate['action_str']
    
    step_data['action_output'] = action_output
    step_data['action_reason'] = reason

    # Print finally chosen action
    print('--- Selected action ---')
    print(f'  chosen: candidate #{best_idx + 1}/{self.n}')
    print(f'  action: {action}')
    print(f'  reason: {reason}')
    print(f'  score:  {best_score}')
    
    # ----------------------------------------------------------------
    # 4. Action Execution (Same as M3A)
    # ----------------------------------------------------------------
    logging.info('Selected Action: %s', action)
    logging.info('Selected Reason: %s', reason)
    logging.info('Score: %s', best_score)

    try:
      converted_action = json_action.JSONAction(
          **agent_utils.extract_json(action),
      )
      step_data['action_output_json'] = converted_action
    except Exception as e:
      logging.info('Failed to convert the output to a valid action.')
      step_data['summary'] = 'Failed to convert output to valid action.'
      self.history.append(step_data)
      return base_agent.AgentInteractionResult(False, step_data)

    # Check index bounds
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

      # Add mark to the target element (for visualization only)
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
      return base_agent.AgentInteractionResult(
          True,
          step_data,
      )

    if converted_action.action_type == 'answer':
      logging.info('Agent answered with: %s', converted_action.text)

    try:
      self.env.execute_action(converted_action)
    except Exception as e:
      logging.info('Failed to execute action: %s', e)
      step_data['summary'] = f'Failed to execute action: {e}'
      return base_agent.AgentInteractionResult(False, step_data)

    time.sleep(self.wait_after_action_seconds)

    # ----------------------------------------------------------------
    # 5. Summarization (Same as M3A)
    # ----------------------------------------------------------------
    state = self.env.get_state(wait_to_stabilize=False)
    # ... update state vars ...
    after_ui_elements = state.ui_elements
    after_ui_elements_list = _generate_ui_elements_description_list(
        after_ui_elements, self.env.logical_screen_size
    )
    after_screenshot = state.pixels.copy()
    
    # SOM for after screenshot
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

    m3a_utils.add_screenshot_label(
        step_data['before_screenshot_with_som'], 'before'
    )
    m3a_utils.add_screenshot_label(after_screenshot, 'after')
    step_data['after_screenshot_with_som'] = after_screenshot.copy()

    summary_prompt = _summarize_prompt(
        action,
        reason,
        goal,
        before_ui_elements_list,
        after_ui_elements_list,
    )
    
    # Summarization usually uses temperature 0 (original default)
    summary, is_safe, raw_response = self.llm.predict_mm(
        summary_prompt,
        [
            before_screenshot,
            after_screenshot,
        ],
    )

    if is_safe is False:
      summary = """Summary triggered LLM safety classifier."""

    step_data['summary_prompt'] = summary_prompt
    step_data['summary'] = f'Action selected: {action}. {summary}' if raw_response else 'Error in summarization.'
    step_data['summary_raw_response'] = raw_response

    self.history.append(step_data)
    return base_agent.AgentInteractionResult(False, step_data)
