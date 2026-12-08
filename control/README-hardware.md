# Run the SO-101 follower on the physical board

Run these commands **on the computer plugged into the follower by USB**, from the directory containing `so101_control.py`. The checker runs directly on LeRobot. ROS, Gazebo, a leader arm, and a camera are optional for this manual board test.

## 1. Connect the follower and read its encoders

1. Clamp the base, secure the board, and leave room for the elbow, wrist, cable and pen throughout the sweep. Start with the arm supported in a clear pose beside the board. Keep the motor power switch within reach. Disconnecting can release motor torque.
2. For an assembled, configured follower, connect its controller board to the host with a USB data cable and connect the motor supply specified for **your** kit. Close teleoperation and other processes using that serial port. For first assembly, motor ID setup, and kit-specific wiring, use the [official SO-101 setup guide](https://huggingface.co/docs/lerobot/so101).
3. Activate the project's LeRobot environment and identify the follower port. Follow the port utility's unplug/replug prompts.

```bash
conda activate lerobot
lerobot-find-port
```

Set these variables in the same terminal. Replace the examples with the port the utility found and the calibration ID for this specific follower. Linux ports commonly look like `/dev/ttyACM0`.

```bash
export ARM_PORT=/dev/cu.usbmodem5A680131131
export ARM_ID=group_12_test
python3 so101_control.py --task read --port "$ARM_PORT" --id "$ARM_ID"
```

Expect six readings: five arm joints in degrees and the gripper opening on a 0–100 scale. If this arm has never been calibrated, run the following command with the pen removed and the board clear, follow the prompts, then repeat the encoder read. Reuse the existing calibration for an already calibrated arm. [LeRobot follower calibration instructions](https://huggingface.co/docs/lerobot/so101#calibrate)

```bash
lerobot-calibrate --robot.type=so101_follower --robot.port="$ARM_PORT" --robot.id="$ARM_ID"
```

## 2. Measure the board and the tip

Make a hardware-specific copy so you can keep the simulation settings.

```bash
cp draw_x_config.json board-physical.json
export BOARD_CONFIG=board-physical.json
```

Edit these fields in the copy. Distances are in metres.

| Field | What to measure |
| --- | --- |
| `board_center_m` | XYZ of the center cell **on the writing surface**, relative to the URDF `base_link` origin. Measure the signed offsets from the base origin, including any height difference between its mounting surface and the board. |
| `board_cell_size_m` | Distance between adjacent cell centers. Keep the board level and align its grid with the base XY axes. Columns increase toward +X and rows increase toward −Y. |
| `tool_link`, `pen_length_m` | The modeled tool frame and distance from its origin to the nib along local +Z. Use `gripper_frame_link` and `0.0` if the physical writing point coincides with the modeled gripper tip, as in the nine-cell simulation. For a projecting pen, measure the extension. The supplied 0.04 m is an example. A sideways or tilted mount needs a corresponding tool frame in the URDF. |
| `size_m`, `lift_m` | Width and height of each X and additional lift between its two strokes. Defaults are 30 mm and 15 mm. |

Secure the pen against slipping and set the gripper opening before starting the test. Verify the base frame and joint directions against the supported arm in known poses. The default mapping assumes calibrated motor angles equal URDF angles. If you have measured a different mapping, pass `--joint-map your-map.json` to the checker and to each physical motion command below. The adapter uses `URDF degrees = sign × encoder degrees + offset`; the map uses `signs` and `offsets_deg` keyed by joint name, e.g. `shoulder_pan`. Motor calibration alone does not locate the paper.

## 3. Check nine paths in increasing stages

**Offline planning.** This checks all surface and elevated Xs, plus sampled approaches and returns from a zero-angle reference. You can run it before plugging in the arm.

```bash
python3 check_real_paths.py --offline --draw-config "$BOARD_CONFIG"
```

**Connected preflight.** Put the arm in the clear starting pose you intend to use. This mode reads its encoders, checks the mapped start angles against URDF limits, and checks the same paths from that measured pose. It sends no position commands.

```bash
python3 check_real_paths.py --port "$ARM_PORT" --id "$ARM_ID" --draw-config "$BOARD_CONFIG"
```

**Physical air trace.** Watch from clear of the arm. This run traces both diagonals over each cell, starting at [0, 0] and proceeding row by row. Type `MOVE` when ready. With the example settings, the nib targets 15 mm above the writing surface during each stroke and 30 mm during the between-stroke transfer. It returns to the measured start after each X.

```bash
python3 check_real_paths.py --air-trace --port "$ARM_PORT" --id "$ARM_ID" \
  --draw-config "$BOARD_CONFIG" --clearance-mm 15 --speed 5
```

For each cell, check that the nib stays over the intended square, crosses its center in both directions and clears the surface during transfers. The script reports the maximum distance between commanded and encoder-estimated tip positions for sampled waypoints. It stops on a tracking error above `--tolerance-mm` (default 7.5 mm), an estimated tip at or below board height during tracing, a clipped command, or an endpoint timeout. If the nib heads toward an edge, the board, or a fixture unexpectedly, interrupt the run and use the motor power cutoff if needed. Recheck the setup before restarting. Encoder-based estimates share the planner's board and tool assumptions. An independent ruler or camera observation is needed to verify real clearance. Sampling checks tip motion only; the controller has no full-arm collision or pen-pressure sensing.

## 4. Draw on paper

After checking the actual air paths, align a test sheet and try one center X with `target_cell` set to `[1, 1]`. Check the physical mark and pressure before running the whole board. Both commands use the same hardware config and bundled URDF. Each prompts for `MOVE`.

```bash
python3 so101_control.py --task draw-x --port "$ARM_PORT" --id "$ARM_ID" \
  --draw-config "$BOARD_CONFIG" --urdf so101_new_calib.urdf --speed 5
```

After the controller reports completion, press Ctrl+C to release the connection before starting the next command.

```bash
python3 so101_control.py --task draw-board --port "$ARM_PORT" --id "$ARM_ID" \
  --draw-config "$BOARD_CONFIG" --urdf so101_new_calib.urdf --speed 5
```

The surface-drawing controller can also stream encoders to Docker RViz. Use the same hardware config in Docker and launch `bash run_simulation.sh source:=real draw_config:=/path/to/board-physical.json` with `SO101_WS` pointing to the workspace containing the installed SO-101 description. The stand-alone path checker prints its measurements locally.

## 5. Play a console game

Start with an empty 3×3 board and the measured setup used for the single-X test. From the control directory, run:

```bash
python3 so101_control.py --task play --port "$ARM_PORT" --id "$ARM_ID" \
  --draw-config "$BOARD_CONFIG" --urdf so101_new_calib.urdf --speed 5
```

Type `MOVE` when clear of the arm. The robot plays X first, opens in the center, and returns to its starting pose after each X. At the O prompt, enter a square from the layout below. You can also mark the O by hand during that prompt. Submitting a valid square starts the robot's reply, so clear the board area before pressing Enter.

```text
1 | 2 | 3
4 | 5 | 6
7 | 8 | 9
```

Square 1 is controller cell [0, 0]. Columns increase toward +X and rows toward −Y in the arm's base frame. The console shows both players' moves and announces the result. Enter `q` at the O prompt to end early. As with the other drawing tasks, feedback stays active after play ends. Press Ctrl+C to disconnect.

## 6. Play with the USB camera

Connect the USB webcam to the computer running the controller. In the same LeRobot environment, check that `python3 -c "import cv2, numpy"` succeeds. Use the measured board configuration, verified paths, arm port, and calibration ID from the preceding sections. The camera reads moves in image order. Before enabling motion, verify that square 1 in the image is physical cell [0, 0] and square 2 is [0, 1]. Secure the camera and board in that orientation.

From the control directory, try `python3 camera_game.py --camera 0` to play on paper and check recognition. End that process before starting arm gameplay. Use the USB camera index for your host.

```bash
python3 so101_control.py --task play --camera 0 --port "$ARM_PORT" --id "$ARM_ID" \
  --draw-config "$BOARD_CONFIG" --urdf so101_new_calib.urdf --speed 5
```

Camera gameplay also hosts the live six-panel CV dashboard. Open the localhost URL printed by the game (usually http://localhost:8080). The first panel shows the camera input and the other panels show how the game reads it. The feed stays live during arm movement and turn prompts. The game and dashboard share one camera connection.

Start with an empty board. Type `MOVE` at startup. Before each X, check the announced square and press Enter when clear of the arm. Wait for the arm to return home and the camera to confirm its X before drawing your O at the prompt. The camera identifies the new O and the game announces the next square or the result. If recognition stalls, the console reports the observed board; check framing, glare, mark visibility, and orientation. Ctrl+C stops the session.

In the ROS simulation, `--sim --task play --camera 0` uses the same turn logic. The camera must be available inside the simulation environment. Draw the simulated X on the paper yourself so the camera can confirm it.
