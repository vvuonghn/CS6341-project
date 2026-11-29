# CS6341 Project: Autonomous Robotic Tic-Tac-Toe

Real-time Tic-Tac-Toe computer vision perception and SO-101 robot arm control.

## Structure

- `control/` — SO-101 arm kinematics, trajectory planning, URDF, and RViz simulation
- `cv/` — OpenCV board detection, temporal state filtering, MJPEG stream helper, and ROS 2 publisher
- `tictactoe_msgs/` — ROS 2 interface package defining `tictactoe_msgs/msg/BoardState` (`header`, `board_detected`, `is_searching`, `current_state`, `observed_state`)

## Quickstart

### 1. Computer Vision (`cv/`)

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r cv/requirements.txt

# Web dashboard (http://localhost:8080) or standalone console detector
python3 cv/web_board_detector.py
python3 cv/simple_board_detector.py

# Run all 41 CV unit tests
python3 -m pytest cv/ -v
```

See [cv/README.md](cv/README.md) for camera options and Windows/WSL2/Docker streaming setup.

### 2. ROS 2 Board State Publisher (`tictactoe_msgs/` + `cv/board_state_publisher.py`)

Build `tictactoe_msgs` once inside the ROS 2 Jazzy container (`--build-base /tmp/tictactoe_build` avoids slow builds on Windows `9p` mounts):

```bash
cd /home/ubuntu/data/ros2_ws
colcon build \
  --base-paths /home/ubuntu/data/project/tictactoe_msgs \
  --packages-select tictactoe_msgs \
  --build-base /tmp/tictactoe_build \
  --install-base /home/ubuntu/data/ros2_ws/install
source /home/ubuntu/data/ros2_ws/install/setup.bash
```

Run the publisher targeting `/tictactoe/board_state`:

```bash
cd /home/ubuntu/data/project
python3 cv/board_state_publisher.py --camera 0
# Or from an MJPEG stream (see cv/README.md):
python3 cv/board_state_publisher.py --camera http://<WSL_IP>:8081/stream.mjpg
# Or from a ROS 2 Image topic:
python3 cv/board_state_publisher.py --image-topic /camera/image_raw
# Or synthetic test board:
python3 cv/board_state_publisher.py --synthetic

# Inspect published messages
ros2 topic echo /tictactoe/board_state
```

Options for `cv/board_state_publisher.py`:
- `--camera`, `-c` (default `0`): camera index, `/dev/video*` path, video file, or stream URL
- `--image-topic` (default `None`): subscribe to a `sensor_msgs/Image` topic instead of OpenCV capture
- `--topic` (default `/tictactoe/board_state`): output topic name
- `--rate` (default `15.0`): polling/publishing frequency in Hz
- `--node-name` (default `board_state_publisher`): ROS 2 node name
- `--frame-id` (default `camera_frame`): header `frame_id` for OpenCV capture
- `--synthetic`: generate synthetic test frames instead of opening a camera

### 3. Robot Control & Simulation (`control/`)

```bash
bash control/run_simulation.sh
```

See [control/README.md](control/README.md) and [control/README-hardware.md](control/README-hardware.md) for kinematics, calibration, and hardware instructions.
