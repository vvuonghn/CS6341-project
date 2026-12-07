# CS6341 Project: Autonomous Robotic Tic-Tac-Toe

This repository contains the complete robotics system for autonomous Tic-Tac-Toe gameplay, integrating real-time computer vision perception with robotic arm trajectory planning and physical execution.

---

## Repository Structure

```
.
├── control/       # Robot arm control, trajectory generation, URDF, and RViz simulation
│   ├── README.md               # Arm kinematics, control options, and simulation guide
│   ├── README-hardware.md      # Physical SO-101 arm setup and calibration notes
│   ├── so101_control.py        # Core arm joint trajectory controller
│   ├── so101_real_robot.py     # Hardware interface for physical robot execution
│   ├── so101_sim_control.py    # Simulated arm controller
│   ├── simulation.launch.py    # ROS 2 launch file for RViz simulation
│   ├── simulation.rviz         # RViz visualization configuration
│   ├── so101_new_calib.urdf    # Robot URDF kinematics model
│   └── draw_*.py, preview_x.py # Motion primitives for drawing 'X' and 'O' on grid cells
│
└── cv/            # Computer vision perception pipeline and board state estimation
    ├── README.md               # CV pipeline details, WSL camera forwarding, and CLI flags
    ├── requirements.txt        # CV dependencies (opencv-python, numpy, pytest)
    ├── board_state_extractor.py # Perspective warp, 7-kernel template bank, BoardStateFilter
    ├── simple_board_detector.py # Board localization, orientation alignment, CLI runner
    ├── web_board_detector.py   # Browser MJPEG streaming dashboard (http://localhost:8080)
    └── test_board_state_extractor.py # Automated test suite (35 unit tests)
```

---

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
