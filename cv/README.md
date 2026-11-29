# Tic-Tac-Toe Computer Vision (`cv/`)

Detects and rectifies a 3x3 Tic-Tac-Toe board from a camera, video file, MJPEG stream, or ROS 2 `Image` topic using OpenCV and NumPy.

## How State Output Works

- **Observed state:** Raw single-frame 9-character board string (e.g. `X...O...X`), or `Searching...` if no board is found.
- **Current state:** Temporally stabilized 9-character state using a 30-frame sliding window filter to ignore brief flickers and short hand occlusions.
- **Cell mapping (row-major):** indices `0..8` from top-left to bottom-right using `X`, `O`, and `.` (empty).

## Setup (Standalone Linux / WSL / Windows)

Requires Python 3.10+:

```bash
python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r cv/requirements.txt
```

## Streaming a Camera to Docker (Windows + WSL2)

Use this workflow to send a Windows USB webcam through WSL2 into an already-running ROS 2 Docker container without recreating the container:

1. **Windows PowerShell (Administrator)** — attach the USB webcam to WSL2:
   ```powershell
   usbipd list
   usbipd bind --busid <busid>          # one-time per USB port
   usbipd attach --wsl --busid <busid>  # re-run after WSL restarts or replug
   ```

2. **WSL2 terminal** — verify `/dev/video*`, check your WSL IP, and start the MJPEG stream:
   ```bash
   ls -la /dev/video*
   hostname -I   # use the first IP (e.g. 172.x.x.x)
   python3 cv/host_camera_stream.py --camera 0 --port 8081
   ```
   (You can preview the feed in a browser at `http://localhost:8081`. Pass `--camera /dev/video1` if your camera isn't on index `0`.)

3. **Docker container (Terminal 1)** — start the ROS 2 board state publisher:
   ```bash
   source /home/ubuntu/data/ros2_ws/install/setup.bash
   # export ROS_DOMAIN_ID=71   # if running alongside control/run_simulation.sh
   cd /home/ubuntu/data/project
   python3 cv/board_state_publisher.py --camera http://<WSL_IP>:8081/stream.mjpg
   ```
   (Use `http://localhost:8081/stream.mjpg` if the container runs with `--network=host`.)

4. **Docker container (Terminal 2)** — verify messages on `/tictactoe/board_state`:
   ```bash
   source /home/ubuntu/data/ros2_ws/install/setup.bash
   ros2 topic echo /tictactoe/board_state
   ros2 topic hz /tictactoe/board_state
   ```
   Note: `board_state_publisher.py` publishes on every processed frame (~10-15 Hz), while Terminal 1 `[INFO]` logs only print when the state changes.

5. **Cleanup** — return the webcam to Windows when done:
   ```powershell
   usbipd detach --busid <busid>
   ```

### Alternative Camera Setups

- **Direct from Windows (no `usbipd`):** Detach from WSL2 (`usbipd detach --busid <busid>`), run `py cv\host_camera_stream.py --camera 0 --port 8081` in Windows PowerShell (`pip install opencv-python`), and pass `--camera http://host.docker.internal:8081/stream.mjpg` inside Docker.
- **Direct Docker `--device` passthrough:** Attach via `usbipd` to WSL2, then start/recreate the container with `--device=/dev/video0:/dev/video0 --group-add video` and run `python3 cv/board_state_publisher.py --camera 0`.
- **Synthetic test mode:** `web_board_detector.py` and `simple_board_detector.py` fall back to a synthetic board if no camera opens. `board_state_publisher.py` publishes `is_searching: true` (`Searching...`) when no camera is available unless `--synthetic` is passed.

## Running the Scripts

### ROS 2 Board State Publisher (`board_state_publisher.py`)

Build `tictactoe_msgs` once inside the ROS 2 Jazzy container:

```bash
cd /home/ubuntu/data/ros2_ws
colcon build \
  --base-paths /home/ubuntu/data/project/tictactoe_msgs \
  --packages-select tictactoe_msgs \
  --build-base /tmp/tictactoe_build \
  --install-base /home/ubuntu/data/ros2_ws/install
source /home/ubuntu/data/ros2_ws/install/setup.bash
```

```bash
python3 cv/board_state_publisher.py --camera 0
python3 cv/board_state_publisher.py --camera http://<WSL_IP>:8081/stream.mjpg
python3 cv/board_state_publisher.py --image-topic /camera/image_raw
python3 cv/board_state_publisher.py --synthetic
```

Flags:
- `--camera`, `-c` (default `0`): camera index, `/dev/video*` path, video file, or stream URL
- `--image-topic` (default `None`): ROS 2 `sensor_msgs/Image` topic to subscribe to instead of OpenCV capture
- `--topic` (default `/tictactoe/board_state`): output topic name
- `--rate` (default `15.0`): polling/publishing frequency in Hz
- `--node-name` (default `board_state_publisher`): ROS 2 node name
- `--frame-id` (default `camera_frame`): header `frame_id` for OpenCV capture
- `--synthetic`: generate synthetic test frames instead of opening a camera

### Web Dashboard (`web_board_detector.py`)

Streams a 6-stage CV view to `http://localhost:8080`:

```bash
python3 cv/web_board_detector.py
python3 cv/web_board_detector.py --camera 1 --port 8085
```

Flags: `--camera`/`-c` (default `0`), `--port`/`-p` (default `8080`), optional positional `port`.

### Standalone Console Detector (`simple_board_detector.py`)

```bash
python3 cv/simple_board_detector.py
python3 cv/simple_board_detector.py --camera 1
```

Flags: `--camera`/`-c` (default `0`).

### Host MJPEG Camera Stream (`host_camera_stream.py`)

```bash
python3 cv/host_camera_stream.py --camera 0 --port 8081
```

Flags: `--camera`/`-c` (default `0`), `--host` (default `0.0.0.0`), `--port`/`-p` (default `8081`), `--fps` (default `15.0`), `--quality` (default `85`).

## Tests

```bash
python3 -m pytest cv/ -v
```

Runs 41 unit tests without requiring a camera or ROS 2 runtime.

## Files

- `board_state_extractor.py` — perspective warp, template matching, and `BoardStateFilter`
- `simple_board_detector.py` — board contour detection, orientation alignment, and console runner
- `board_state_publisher.py` — ROS 2 node publishing `tictactoe_msgs/msg/BoardState` to `/tictactoe/board_state`
- `host_camera_stream.py` — lightweight MJPEG server for forwarding a host/WSL webcam to Docker
- `web_board_detector.py` — browser MJPEG dashboard
- `test_board_state_extractor.py`, `test_board_state_publisher.py` — unit tests
- `requirements.txt` — Python dependencies
