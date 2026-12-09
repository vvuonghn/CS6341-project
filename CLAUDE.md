# CLAUDE.md

Autonomous tic-tac-toe: an SO-101 arm draws X (minimax), a human draws O on paper, a USB camera confirms every move. Two packages, `cv/` (perception) and `control/` (game, planning, arm), plus an unused ROS message package.

## Layout

| Path | Role |
| --- | --- |
| `cv/board_state_extractor.py` | `BoardStateExtractor` (corner order, perspective warp, per-cell X/O/. via template correlation) and `BoardStateFilter` (30-frame per-cell majority vote with hysteresis). |
| `cv/simple_board_detector.py` | `SimpleBoardDetector.detect_with_stages(frame)`: Canny, contours, quad or Hough alignment, extraction, filter. Also the 6-panel dashboard image and a console CLI. |
| `cv/web_board_detector.py` | MJPEG dashboard (`serve_dashboard`, default port 8080, falls back to the next free port) and a standalone CLI. |
| `cv/test_board_state_extractor.py` | Perception tests (need `cv2`, `numpy`, `pytest`). |
| `control/tictactoe.py` | Pure game logic: `outcome`, `choose_x` (minimax, `MOVE_ORDER` tie-break), `play(draw_cell, vision=None)`. |
| `control/camera_game.py` | `BoardCamera` (capture thread, `wait_for`, `wait_for_board`, `read_o`) and `open_board_camera`. Also runs standalone for paper-only play. |
| `control/so101_control.py` | Main CLI. Config loading, `cell_center`, URDF `ArmModel` (pure-Python FK/IK), `plan_x`, `plan_board`, `validate_board_transfers`, `move_to`, `draw_x`, `play_game`. |
| `control/so101_real_robot.py` | `LockedRobot`, `DirectPhysicalRobot` (the one used), `PhysicalRobot` (older, unused), `FeedbackServer` (read-only HTTP `/state` on port 5002), RViz viewer. |
| `control/so101_sim_control.py`, `draw_scene.py`, `simulation.launch.py`, `run_simulation.sh` | ROS/RViz simulation. These need the Jazzy Docker container. |
| `control/check_real_paths.py` | Offline, connected-preflight and air-trace path checker. |
| `control/draw_x_config.json`, `board-physical.json` | Board and pen geometry (metres). |
| `tictactoe_msgs/` | `BoardState.msg`. No node publishes or subscribes to it; the publisher was deleted in `842dcdf`. |

## Execution flow (`so101_control.py --task play --camera N`)

1. `load_config`, then `ArmModel` from the URDF, then `plan_board` (IK for all 9 cells).
2. `run_physical_drawing`: connect via LeRobot, read the start pose, replan with `wrist_roll` held at its measured value, run `limit_plan_speed` and `validate_board_transfers`, then wait for you to type `MOVE`.
3. `play_game` opens the camera and dashboard. Each robot turn: `choose_x`, press Enter, `draw_x`, `move_to_start`, then the camera must confirm the expected board.
4. Each human turn: `read_o` accepts only the current board plus exactly one new O, for 5 consecutive stable frames. The filter is reset at every turn.
5. After the game, feedback stays live until Ctrl+C.

## Conventions and invariants

- Board string: 9 chars, row-major, `X`, `O`, `.`. Square N is index N-1. The filter's no-board value is `"Searching..."`.
- Cell `[row, col]` maps to robot XYZ as `x = cx + (col-1)*cell`, `y = cy + (1-row)*cell`. Column increases toward +X, row 0 is +Y. The camera's top-left cell is assumed to be `[0, 0]`; nothing verifies this.
- Joints are `<name>.pos`. Arm joints are in degrees and the gripper is 0–100. The planner works in radians internally. The joint map is identity unless `--joint-map` is given.
- All distances are in metres. The planner and IK are plain Python with no numpy. `cv/` needs Python 3.10+ (uses `slots=True` dataclasses and `X | Y` types).
- `control/` imports `cv/` by prepending its path (`camera_game.py`). Run control scripts from `control/`.
- Style: short functions, terse docstrings, `print(..., flush=True)` for operator messages, `ValueError` for bad config, `RuntimeError` for hardware faults.

## Environment

- **Perception or game tests, no robot:** a venv with `pip install -r cv/requirements.txt`. From `control/`: `python3 -m unittest test_tictactoe test_camera_game`. From the repo root: `python3 -m pytest cv/test_board_state_extractor.py`.
- **Offline planning (pure Python):** `python3 so101_control.py --task draw-board --check --speed 5 --draw-config <cfg>` and `python3 check_real_paths.py --offline --draw-config <cfg>`.
- **Physical arm:** the `lerobot` Conda env on the Mac, with a calibrated follower. The docs use port `/dev/cu.usbmodem5A680131131` and ID `group_12_test`; these are specific to one machine.
- **RViz simulation:** ROS 2 Jazzy in Docker with the `so101_description` package, via `run_simulation.sh`.
- The local machine used for the last review had no `cv2` and no `lerobot`.

## Safety constraints

- Never command the physical arm (no `--task` other than `read`/`--check` with a port, no `--air-trace`, no `play`/`draw-*`) unless the user explicitly asks in that session. Offline `--check` and `--offline` are safe.
- Always pass `--draw-config` explicitly. The default is `draw_x_config.json` (simulation geometry), not the physical board.
- The three config files disagree (cell size 0.060 vs 0.065, X size 0.03 vs 0.046, pen 0.05 vs 0.04). `pen_z_offset_mm` in the untracked root `board-physical.json` is read by no code. Confirm which config is canonical before any hardware use.
- Hardware sequence: `--check`, then `check_real_paths.py --offline`, then the connected preflight (no commands sent), then `--air-trace` at `--speed 5`, then a single center X, then the full game. Keep the motor power switch within reach.
- Only one process may own the USB port. Close the standalone detector before camera gameplay, since they share the webcam.
- The controller stops on a clipped command or an endpoint timeout. It does not retract the pen. Collision checking covers only the sampled pen tip, not the arm body, camera or mounts.
- Known open risks: camera-to-board and camera-to-robot orientation and calibration are manual; `root board-physical.json` fails the elevated air-trace plan for cell `[0,2]`; there is no timeout or manual override when the camera never confirms a move.
- Do not edit `control/archive/` references in the docs without checking: `archive/` and `mid-project/` are mentioned in the READMEs but are not in the repo.
