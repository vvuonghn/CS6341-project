# CS6341 Project: Autonomous Robotic Tic-Tac-Toe

This project detects a physical Tic-Tac-Toe board and plans X strokes for an SO-101 robot arm. The detector reports nine cells in row-major order. In camera gameplay, the human draws O on paper, the robot chooses X with minimax, and the camera confirms each drawn move. Console gameplay also accepts O moves by square number.

## Play with the USB camera

The game reads your O with a small deep-learning model (YOLO26 cell classifier, see [`yolo26/README.md`](yolo26/README.md)). It needs two steps: **calibration**, then **detection**. Camera index 0 was the USB webcam on the development Mac; device numbering can change after reconnecting.

Put an empty 3×3 paper under the camera, and keep the paper and the camera still.

### 1. Calibration and detection

Run once, from the project root, in the `lerobot` environment:

```bash
python yolo26/gradio_app.py --camera 0
```

Open http://127.0.0.1:7861.

1. **Calibration:** the page shows the live camera; press **Capture frame (freeze)**, click the 12 points on the border of the grid (top-left corner, clockwise), check the green cells, press **Confirm**. The result is saved in `yolo26/calibration.json`.
2. **Detection:** right after **Confirm**, the same page shows the live camera and the 3×3 board the model reads (X black, O blue, empty white). Draw a mark on the paper to check that it is read correctly.

Calibrate again only if the paper or the camera moves. Next time press **Use saved calibration**. Press Ctrl+C when done: only one program can use the camera.

### 2. Play with the SO-101

Use the calibrated arm and LeRobot setup from the [hardware guide](control/README-hardware.md#6-play-with-the-usb-camera). From `control/`:

```bash
python3 so101_control.py --task play --camera 0 --port "$ARM_PORT" --id "$ARM_ID" \
  --draw-config "$BOARD_CONFIG" --urdf so101_new_calib.urdf --speed 5
```

Add `--detect-x` to also check, once after each X, that the robot really drew it.

Open http://127.0.0.1:7861 and press **Start game**. The banner shows **Robot turn** while the arm draws, and **Your turn** when it is yours. Draw one O, take your hand away, press **Done drawing - detect**. The model runs only then, on the empty squares. If the paper does not match the game, the page tells you what it sees; fix the paper and press the button again.

The old OpenCV-only paper game is still in `control/camera_game.py` (it does not use the model).

## Project index

| Task | Where to start |
| --- | --- |
| Play against the physical arm | [Console gameplay and minimax](control/tictactoe.py) · [Run a physical game](control/README-hardware.md#5-play-a-console-game) |
| Detect the board in a camera or video feed | [Standalone detector and CLI](cv/simple_board_detector.py) · [Camera setup](cv/README.md) |
| Understand how a frame becomes a game state | [BoardStateExtractor and BoardStateFilter](cv/board_state_extractor.py) handle perspective correction, X/O classification, and temporal filtering. |
| Inspect the vision pipeline | [Browser dashboard](cv/web_board_detector.py) · [Perception tests](cv/test_board_state_extractor.py) · [Python dependencies](cv/requirements.txt) |
| Inspect the ROS 2 board-state interface | [BoardState.msg](tictactoe_msgs/msg/BoardState.msg) defines observed and stabilized states plus detection and search flags. [CMakeLists.txt](tictactoe_msgs/CMakeLists.txt) generates the interface. |
| Trace a cell selection through arm motion | [Arm controller](control/so101_control.py) maps a cell to a pen target, solves inverse kinematics, and plans and executes strokes. [Drawing configuration](control/draw_x_config.json) and [arm model](control/so101_new_calib.urdf) supply the geometry. |
| Preview a stroke or simulate the board | [Single-cell preview](control/preview_x.py) · [All-cell drawing](control/draw_all_cells.py) · [Simulated arm](control/so101_sim_control.py) · [RViz scene markers](control/draw_scene.py) |
| Launch RViz | [Launcher script](control/run_simulation.sh) · [ROS launch description](control/simulation.launch.py) · [RViz configuration](control/simulation.rviz) · [Control guide](control/README.md) |
| Calibrate and check the physical arm | [Hardware guide](control/README-hardware.md) · [Path checks](control/check_real_paths.py) · [Hardware interface](control/so101_real_robot.py) |

## Quickstart

### 1. Computer Vision Pipeline (`cv/`)
Extracts the 3x3 game board state in real-time from a camera, video file, or synthetic stream with sliding-window temporal stabilization:

```bash
# Setup virtual environment
python3 -m venv venv
source venv/bin/activate
pip install -r cv/requirements.txt

# Run live web dashboard (streams to http://localhost:8080)
python3 cv/web_board_detector.py

# Or run standalone console detector
python3 cv/simple_board_detector.py

# Run test suite
python3 -m pytest cv/test_board_state_extractor.py -v
```
See [`cv/README.md`](cv/README.md) for full camera options (`--camera`), WSL `usbipd` setup, and algorithm details.

### 2. Robot Arm Control & Simulation (`control/`)
Plans trajectories and executes pen-drawing strokes for grid cells:

```bash
# Run simulation preview
bash control/run_simulation.sh
```
See [`control/README.md`](control/README.md) and [`control/README-hardware.md`](control/README-hardware.md) for joint calibration and hardware operation.
