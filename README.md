# CS6341 Project: Autonomous Robotic Tic-Tac-Toe

This project detects a physical Tic-Tac-Toe board and plans X strokes for an SO-101 robot arm. The detector reports nine cells in row-major order. In camera gameplay, the human draws O on paper, the robot chooses X with minimax, and the camera confirms each drawn move. Console gameplay also accepts O moves by square number.

## Play with the USB camera

From the project root, aim the camera at an empty 3×3 board. Align the board so the camera sees controller cell [0, 0] at the top left, with columns increasing to the right and rows down the image. Stop the standalone detector if it is using the webcam. Camera index 0 was the USB webcam on the development Mac; device numbering can change after reconnecting.

Camera gameplay also hosts the live six-panel CV dashboard. Open the localhost URL printed by the game (usually http://localhost:8080). The first panel shows the camera input and the other panels show how the game reads it. The feed stays live during arm movement and turn prompts. The game and dashboard share one camera connection.

**Try a paper game with just the camera.** Use a Python environment with the packages in `cv/requirements.txt`.

```bash
python3 control/camera_game.py --camera 0
```

Draw the suggested X yourself, then draw one O when prompted. The camera must see the expected board for five consecutive frames that agree with its temporal filter. If the board disappears, an earlier mark changes, or two new Os appear, the game waits and prints what the camera sees. Press Ctrl+C to end early.

**Play with the SO-101.** Use the calibrated arm setup and LeRobot environment from the [hardware guide](control/README-hardware.md#6-play-with-the-usb-camera). The arm draws each X, returns home, and waits for the camera to verify the mark. You draw each O on paper.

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
