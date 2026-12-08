# Real-Time Tic-Tac-Toe Board Detector & Temporal State Estimator

A computer vision and robotics perception pipeline that detects, rectifies, and extracts the 3x3 game state of a Tic-Tac-Toe board in real-time from a camera feed, video file, or synthetic stream.

Built with **pure OpenCV and NumPy** (zero heavy ML/deep-learning dependencies) with temporal state estimation to guard robot decision planners against sensor flickers and transient occlusions.

---

## Architecture Overview

```
                      ┌────────────────────────────────────────┐
                      │          Input Camera / Video          │
                      └──────────────────┬─────────────────────┘
                                         ▼
                      ┌────────────────────────────────────────┐
                      │         SimpleBoardDetector            │
                      │  • Canny Edges + Adaptive Threshold    │
                      │  • Minimum Area & Aspect Ratio Filter  │
                      │  • Hough Lines Orientation Alignment   │
                      └──────────────────┬─────────────────────┘
                                         ▼
                      ┌────────────────────────────────────────┐
                      │         BoardStateExtractor            │
                      │  • 4-Point Perspective Rectification   │
                      │  • 8% Cell Inset Margin Guard          │
                      │  • 7-Kernel Template Bank Matching     │
                      │  • Euler Topological Hole Detection    │
                      └──────────────────┬─────────────────────┘
                                         │ Raw frame reading
                                         ▼
                           Observed State: e.g. "X...O...X"
                                         │
                                         ▼
                      ┌────────────────────────────────────────┐
                      │          BoardStateFilter              │
                      │  • 30-Frame Sliding Window FIFO        │
                      │  • Per-Cell Majority Voting            │
                      │  • Hysteresis Latching (Debounce)      │
                      │  • Occlusion Grace Period              │
                      └──────────────────┬─────────────────────┘
                                         │ Stabilized belief
                                         ▼
                            Current State: e.g. "X...O...X"
```

### Observed State vs. Current State
- **Observed State ($z_t$)**: The instantaneous raw state string detected in frame $t$. Subject to single-frame sensor noise, lighting flickers, or motion blur (e.g. an `O` might briefly drop to `.` for 1 frame).
- **Current State ($\hat{x}_t$)**: The temporally stabilized state computed via per-cell majority voting across a 30-frame sliding window (~1–2 seconds). Designed for robotics: transient dropped marks or temporary hand occlusions (up to 30 frames) do not confuse downstream planners.

---

## Prerequisites & Requirements

- **Python**: `3.10` or higher (uses `dataclasses(slots=True)` and PEP 604 type unions `A | B`).
- **Operating System**: Linux (native or WSL2), macOS, or Windows.
- **Dependencies**:
  - `opencv-python>=4.8.0` (or `opencv-python-headless>=4.8.0` for headless/server containers)
  - `numpy>=1.22.0`
  - `pytest>=7.0.0` (for running automated tests)

---

## Quickstart & Environment Setup

### 1. Clone the Repository
```bash
git clone <repo-url>
cd CV
```

### 2. Create a Virtual Environment
```bash
# Linux / macOS / WSL
python3 -m venv venv

# Windows
python -m venv venv
```

### 3. Activate the Virtual Environment
```bash
# Linux / macOS / WSL
source venv/bin/activate

# Windows (Command Prompt)
venv\Scripts\activate.bat

# Windows (PowerShell)
venv\Scripts\Activate.ps1
```

### 4. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Camera Setup & Hardware Passthrough

### Native Linux / macOS / Windows
Plug in any USB webcam. The program automatically connects to camera index `0`. If index `0` is unavailable (e.g., on laptops where `0` is an IR sensor or integrated webcam), the built-in prober automatically checks indices `1` and `2`.

### WSL2 (Windows Subsystem for Linux) Camera Setup

To forward a physical USB webcam from Windows into your WSL2 environment:

1. In **Windows PowerShell (Run as Administrator)**:
   ```powershell
   # 1. List connected USB devices to find your camera's BUSID (e.g. 2-4)
   usbipd list

   # 2. Bind the device (one-time configuration per USB port)
   usbipd bind --busid <busid>

   # 3. Attach the device to your active WSL instance
   usbipd attach --wsl --busid <busid>
   ```

2. Inside your **WSL terminal**, verify that the video device node exists:
   ```bash
   ls -la /dev/video*
   ```
   You should see `/dev/video0` (and optionally `/dev/video1`).

3. When you are done or want to release the camera back to Windows:
   ```powershell
   usbipd detach --busid <busid>
   ```

### Synthetic Video Fallback (Zero-Hardware Mode)
If no physical camera is detected, the program automatically switches to an animated synthetic tilted board with simulated 1-frame transient flickers so you can immediately test the pipeline without plugging in any hardware.

---

## Running the Applications

### Option A: Web Streaming Dashboard (`web_board_detector.py`)
Streams an interactive 6-stage computer vision dashboard (Raw, Gaussian Blur, Canny Edges, Adaptive Threshold, Rectified 3x3 Grid, Final State) via an MJPEG HTTP server to your web browser, while printing real-time state telemetry to the terminal.

```bash
# 1. Default (connects to camera 0 / auto-probe, streams on http://localhost:8080)
python3 web_board_detector.py

# 2. Specify an external USB webcam index (e.g. index 1)
python3 web_board_detector.py --camera 1

# 3. Specify a Linux device node
python3 web_board_detector.py --camera /dev/video2

# 4. Replay a recorded video file offline
python3 web_board_detector.py --camera path/to/gameplay.mp4

# 5. Custom web port
python3 web_board_detector.py --port 8085

# 6. Combined short-form flags
python3 web_board_detector.py -c 1 -p 8085
```
Open **`http://localhost:8080`** (or your custom port) in any web browser.

#### CLI Options for `web_board_detector.py`:
| Option | Short | Default | Description |
| :--- | :--- | :--- | :--- |
| `--camera` | `-c` | `0` | Camera device index (`0`, `1`, `2`), device node (`/dev/video0`), or video file path. |
| `--port` | `-p` | `8080` | HTTP streaming port. Automatically falls back to next free port if occupied. |
| `legacy_port` | | `None` | Optional positional port argument for backwards compatibility (e.g. `python3 web_board_detector.py 8085`). |
| `--help` | `-h` | | Show argument usage help. |

---

### Option B: Standalone Terminal Detector (`simple_board_detector.py`)
Runs the CV detector and streams state updates directly to the console without launching a web server.

```bash
# 1. Default camera
python3 simple_board_detector.py

# 2. External USB camera on index 1
python3 simple_board_detector.py --camera 1

# 3. Replay from a recorded video file
python3 simple_board_detector.py -c path/to/gameplay.mp4
```

#### CLI Options for `simple_board_detector.py`:
| Option | Short | Default | Description |
| :--- | :--- | :--- | :--- |
| `--camera` | `-c` | `0` | Camera device index (`0`, `1`), device node, or video file path. |
| `--help` | `-h` | | Show argument usage help. |

---

## Terminal Output Interpretation

When running either application, the terminal streams real-time telemetry:

```text
Observed: X...O...X | Current: X...O...X
Observed: X...O...X | Current: X...O...X
Observed: X.......X | Current: X...O...X   <-- 1-frame flicker filtered out by temporal filter!
Observed: X...O...X | Current: X...O...X
Observed: Searching... | Current: X...O...X <-- Brief camera occlusion (hand/gripper) retained!
Observed: X...O...X | Current: X...O...X
```

- Each 9-character string maps to the 3x3 board in row-major order:
  ```
  Indices:         Sample State "X...O...X":
  0 | 1 | 2        X | . | .
  ---------        ---------
  3 | 4 | 5   =>   . | O | .
  ---------        ---------
  6 | 7 | 8        . | . | X
  ```
- `.` = Empty cell
- `X` = 'X' mark
- `O` = 'O' mark

---

## Running Automated Tests

The test suite validates corner ordering, rotation invariance (0–90°), hashtag grids, perspective distortions, hand-drawn mark variants, and temporal filtering:

```bash
pytest -v
```

All 35 tests run in ~2 seconds without requiring physical hardware or a webcam.

---

## File Structure

```
CV/
├── board_state_extractor.py       # Rectification, template bank, connected components, BoardStateFilter
├── simple_board_detector.py       # Board contour detection, orientation alignment, CLI entrypoint
├── web_board_detector.py          # Browser MJPEG streaming server with CLI camera/port flags
├── test_board_state_extractor.py  # 35 comprehensive automated unit tests
├── requirements.txt               # Package dependencies (opencv-python, numpy, pytest)
└── README.md                      # Documentation & setup guide
```
