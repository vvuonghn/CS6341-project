# SO-101 Board Motion and Drawing

Move a physical SO-101 robot to cells on a 3 x 3 board, draw an X, and display
measured joint feedback in RViz. The Mac owns the USB connection; the ROS 2
Docker container reads feedback from the Mac over HTTP.

## Requirements

- Mac: the existing `lerobot` Conda environment, calibrated SO-101, and USB access.
- Docker: ROS 2 Jazzy, RViz, `robot_state_publisher`, and the built
  `so101_description` package in the adjacent `cs6341-project` workspace.
- The same project files and board configuration available on Mac and in Docker.
- A running Docker desktop accessible through the existing VNC/noVNC setup.

The commands below use calibration ID `group_12_test` and serial port
`/dev/cu.usbmodem5A680131131`. Replace them if your setup differs. Run only one
Mac controller at a time so the USB port and feedback port are not shared.

## Run with the physical robot

Use two terminals: one on Mac and one inside the running Docker container.
Replace `/path/to/ros2_ws` with the workspace location on each machine.
All remaining commands run from the `mid-project` directory.

### Docker terminal: show live feedback in RViz

```bash
cd /path/to/ros2_ws/mid-project
bash run_simulation.sh source:=real
```

View RViz on the Docker desktop. The viewer retries until the Mac feedback
server is available at `http://host.docker.internal:5002`.

### Mac terminal: choose a task

```bash
conda activate lerobot
cd /path/to/ros2_ws/mid-project
```

Move above the selected cell centre and return without drawing:

```bash
python3 so101_control.py --port /dev/cu.usbmodem5A680131131 --id group_12_test --task move --speed 10
```

Move to the selected cell, draw an X, lift the pen, and return:

```bash
python3 so101_control.py --port /dev/cu.usbmodem5A680131131 --id group_12_test --task draw-x --speed 10
```

Visit all nine cells without drawing, returning after each cell:

```bash
python3 so101_control.py --port /dev/cu.usbmodem5A680131131 --id group_12_test --task move-board --speed 10
```

Draw an X in all nine cells, returning after each cell:

```bash
python3 so101_control.py --port /dev/cu.usbmodem5A680131131 --id group_12_test --task draw-board --speed 10
```

Wait for RViz to show feedback, then type `MOVE` in the Mac terminal. Board tasks
visit cells row by row, from `[0, 0]` to `[2, 2]`. After completion, feedback
continues until `Ctrl+C`. Stop RViz separately with `Ctrl+C` in Docker.

For feedback only, without commanding motion:

```bash
python3 so101_control.py --port /dev/cu.usbmodem5A680131131 --id group_12_test --task live
```

## Board and pen configuration

Edit `draw_x_config.json`. Coordinates and distances are in metres.

| Setting | Current value | Meaning |
| --- | --- | --- |
| `target_cell` | `[1, 1]` | Selected `[row, column]` for `move` and `draw-x` |
| `board_center_m` | `[0.20, 0.0, -0.03]` | Board centre in the robot model frame |
| `board_cell_size_m` | `0.065` | Each cell is 65 x 65 mm |
| `size_m` | `0.03` | X width and height: 30 mm |
| `lift_m` | `0.015` | Pen-up clearance: 15 mm above the board |
| `tool_link` | `gripper_frame_link` | Link used to attach the pen |
| `pen_length_m` | `0.04` | Pen length: 40 mm |
| `speed_m_s` | `0.012` | Planned Cartesian drawing speed: 12 mm/s |
| `sample_spacing_m` | `0.001` | Drawing path sampling distance: 1 mm |

Cell indices range from 0 to 2. Row 0 is toward positive model Y; column 0 is
toward negative model X. `[1, 1]` is the board centre.

`move` targets the cell centre at board height plus `lift_m`. `draw-x` first
approaches above a diagonal endpoint, lowers the pen, draws two diagonals with
a pen-up transfer between them, and lifts before returning.

Restart the Mac controller and Docker visualization after changing the config
so both processes load the same geometry.

## Motion settings

| Option | Default | Meaning |
| --- | --- | --- |
| `--speed` | `10` | Maximum planned joint speed in degrees/second |
| `--duration` | `2` | Minimum duration of each approach/return in seconds |
| `--timeout` | `10` | Endpoint waiting time after streaming, in seconds |
| `--live-port` | `5002` | Mac HTTP feedback server port |
| `--urdf` | Auto-detected | Override the robot URDF path |
| `--draw-config` | `draw_x_config.json` | Override board/pen configuration |
| `--joint-map` | Identity | Optional measured joint signs and offsets JSON |

Approach and return motions interpolate joint angles at approximately 100 ms
intervals, extending the duration when required by `--speed`. Commands are sent
directly, as in the original `mid.py`, without the older 3-degree encoder-lead
gate. Endpoint arrival requires three consecutive readings within 5 degrees for
arm joints and 3 units for the gripper (0-100 scale).

Drawing follows sampled Cartesian IK points. Segment durations respect both
`speed_m_s` and `--speed`; increasing `--speed` alone may not accelerate drawing.
The final lifted drawing pose is checked before returning.

Motor calibration does not establish the board's physical XYZ location. Without
a measured joint map, URDF and calibrated motor angles use an identity mapping.
RViz shows measured encoder motion; displayed geometry alone does not verify
physical pen contact. Transfer checks sample pen-tip clearance, not full robot
body collisions. A 5-degree joint tolerance is not a 5 mm pen-position guarantee.

For a custom feedback port, also change the Docker viewer URL, for example:

```bash
bash run_simulation.sh source:=real real_url:=http://host.docker.internal:5003
```

## Simulation and offline checks

Inside Docker, preview a task without connecting to physical motors:

```bash
bash run_simulation.sh source:=sim task:=move
bash run_simulation.sh source:=sim task:=draw-x
```

Use `task:=move-board` or `task:=draw-board` for all nine cells. Run one launch
at a time. Simulation is an ideal joint-state preview, not a physics simulation.

On Mac, validate IK and sampled transfer clearance without opening USB or ROS:

```bash
python3 so101_control.py --task move --check --speed 10
python3 so101_control.py --task draw-x --check --speed 10
python3 so101_control.py --task draw-board --check --speed 10
```

Offline transfer checks use zero joint angles as a reference start. Physical
execution checks transfers again using the measured start before confirmation
and immediately after `MOVE`.

Run the offline regression tests from this project directory:

```bash
python3 -m unittest archive.test_so101_draw
python3 -m unittest discover -s archive/tests
```

## Files

| File | Purpose |
| --- | --- |
| `so101_control.py` | Main CLI, IK, path planning, motion, and drawing tasks |
| `so101_real_robot.py` | Direct physical adapter and HTTP encoder feedback |
| `so101_sim_control.py` | Ideal simulation adapter and URDF joint-limit reader |
| `draw_x_config.json` | Board, target cell, pen, and drawing settings |
| `draw_scene.py` | Board/pen geometry and drawing markers |
| `run_simulation.sh` | ROS environment setup and visualization launcher |
| `simulation.launch.py` | Robot model publisher, viewer/controller, and RViz |
| `simulation.rviz` | RViz display configuration |
| `archive/` | Historical controllers, calibration backup, tests, video tool, and demo |

The active controller does not depend on archived controllers. Historical scripts
may still reference their original locations. The archived calibration JSON is a
backup; the active controller loads calibration through LeRobot using `--id`.

The Mac URDF fallback is
`../cs6341-project/src/so101_description/urdf/so101_new_calib.urdf`.
The Docker launcher uses the installed `so101_description` package. If the ROS
workspace is elsewhere, set `SO101_WS` before running `run_simulation.sh`.

## Troubleshooting

- **Endpoint timeout:** the final measured pose remained outside tolerance.
  Inspect the reported joint errors; `--timeout 20` allows more settling time.
  Persistent error may indicate a load, obstruction, or calibration issue.
- **Servo safety limit clipped:** LeRobot returned a command different from the
  requested waypoint. The controller stops rather than ignoring the clipping.
- **No fresh physical feedback:** check that the Mac task is still running, only
  one process owns the USB port, and the viewer URL matches `--live-port`.
- **Missing workspace setup:** build `so101_description` in the ROS workspace or
  point `SO101_WS` to the correct workspace containing `install/setup.bash`.
- **RViz does not open:** check the Docker desktop display. The launcher defaults
  to `DISPLAY=:1`; set `DISPLAY` to match the running desktop if needed.
