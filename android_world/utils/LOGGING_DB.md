# LLM / Trajectory 日志 DB：谁在写、路径从哪来

## 推荐：Trajectory 存储（obs → reason → action → obs → …）

| 层级 | 说明 |
|------|------|
| **公用实现** | `android_world.utils.trajectory_db.TrajectoryLogger`：按**步**保存完整轨迹。每一步包含 obs（prompt、UI elements JSON、screenshot 路径）→ reason（模型推理）→ action（JSON）。 |
| **表结构** | `runs`: id, task_name, goal, started_at, ended_at；`trajectory_steps`: id, run_id, step_index, obs_prompt, obs_ui_elements_json, obs_screenshot_paths_json, reason, action_json, created_at。截图存于 `images_dir`，路径写入 `obs_screenshot_paths_json`。 |
| **使用方式** | 在 runner 中：`TrajectoryLogger(db_path, images_dir)` → `start_run(task_name, goal)` → 每步 `log_step(run_id, step_index, obs_prompt, obs_ui_elements, obs_screenshots, reason, action)` → `end_run(run_id)`。可用 `trajectory_db.step_data_to_trajectory_args(response.data)` 从 M3A 的 `AgentInteractionResult.data` 转成 `log_step` 参数。 |

这样 DB 里保存的是完整 trajectory，便于复现、分析或重放。

## 旧：按 LLM 调用的日志（仅 prompt + 截图）

| 层级 | 说明 |
|------|------|
| **公用实现** | `android_world.agents.gelab_agent.LoggingLLMWrapper`：按**每次 LLM 调用**建表、写 SQLite、把截图存到 `images_dir`。 |
| **表结构** | `llm_logs`: id, timestamp, prompt, num_images；`log_images`: log_id, image_index, image_path。不包含 response、action、UI elements、step 归属。 |

若只需 trajectory，可不使用 `LoggingLLMWrapper`，仅用 `TrajectoryLogger`。

## 公用配置（路径）

- **工具函数**：`android_world.utils.logging_db_utils.get_logging_paths(script_suffix)`  
  返回 `(db_path, images_dir)`，例如：
  - `get_logging_paths('ttc_lookahead')` → `('ttc_lookahead.db', 'ttc_lookahead_images')`（或加上 `AGENT_LOG_DB_DIR` 前缀）
- **可选 .env**：若设置 `AGENT_LOG_DB_DIR=logs`，则所有脚本的 db 和图片都会放在 `logs/` 下。
