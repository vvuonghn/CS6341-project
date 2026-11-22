#!/usr/bin/env python3
"""Check all nine SO-101 X paths from a measured pose, optionally tracing in air."""
import argparse
import json
import math
from pathlib import Path

from so101_control import (JOINTS, ArmModel, connect_robot, draw_x, limit_plan_speed,
                           load_config, move_to_start, plan_board, read_joints,
                           validate_board_transfers)
from so101_real_robot import DirectPhysicalRobot

HERE = Path(__file__).resolve().parent


def validate_start(model, config, jobs, start):
    for name in JOINTS[:-1]:
        lower, upper = model.limits[name.removesuffix(".pos")]
        if not lower <= math.radians(start[name]) <= upper:
            raise ValueError(f"Measured {name} ({start[name]:.2f} deg) outside URDF limits; check the joint map")
    validate_board_transfers(model, config, jobs, start)


def air_trace(robot, model, config, jobs, start, tolerance):
    robot.gripper_position = start["gripper.pos"]
    board_z = config["board_center_m"][2]
    for index, job in enumerate(jobs, 1):
        worst = 0.0

        def check_tip(previous, sample):
            nonlocal worst
            joints = read_joints(robot)
            pose = model.fk([math.radians(joints[name]) for name in JOINTS[:-1]])
            point = [row[3] for row in pose[:3]]
            error = math.dist(point, sample["xyz"])
            worst = max(worst, error)
            if error > tolerance or point[2] <= board_z:
                raise RuntimeError(
                    f"Cell {job['cell']}, {sample['phase']}: estimated tip error "
                    f"{1000*error:.1f} mm, height above board {1000*(point[2]-board_z):.1f} mm. Stopping."
                )

        validate_start(model, config, [job], read_joints(robot))
        print(f"Air trace {index}/9, cell {job['cell']}", flush=True)
        draw_x(robot, job["plan"], on_sample=check_tip)
        move_to_start(robot, start)
        print(f"Cell {job['cell']} complete. Maximum sampled tip error {1000*worst:.1f} mm.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="Use a zero-angle reference pose without USB")
    mode.add_argument("--air-trace", action="store_true", help="Execute elevated X paths after confirmation")
    parser.add_argument("--port", help="Follower USB serial port")
    parser.add_argument("--id", help="LeRobot calibration ID")
    parser.add_argument("--draw-config", type=Path, default=HERE / "draw_x_config.json")
    parser.add_argument("--urdf", type=Path, default=HERE / "so101_new_calib.urdf")
    parser.add_argument("--joint-map", type=Path, help="Measured signs and offsets used by the main controller")
    parser.add_argument("--clearance-mm", type=float, default=15, help="Air-trace stroke height above the board")
    parser.add_argument("--tolerance-mm", type=float, default=7.5, help="Maximum sampled air-trace tracking error")
    parser.add_argument("--speed", type=float, default=5, help="Planned joint speed limit in degrees/second")
    args = parser.parse_args()
    if not args.offline and not (args.port and args.id):
        parser.error("provide --port and --id for the physical arm, or use --offline")
    if not all(math.isfinite(n) and n > 0 for n in (args.clearance_mm, args.tolerance_mm, args.speed)):
        parser.error("clearance, tolerance and speed must be finite and positive")
    if args.tolerance_mm >= args.clearance_mm:
        parser.error("tracking tolerance must be smaller than the air-trace clearance")

    config = load_config(args.draw_config)
    model = ArmModel(args.urdf, JOINTS, config["tool_link"], config["pen_length_m"])
    jobs = plan_board(model, config)
    x, y, z = config["board_center_m"]
    elevated = dict(config, board_center_m=[x, y, z+args.clearance_mm/1000])
    air_jobs = plan_board(model, elevated)
    for job in air_jobs:
        limit_plan_speed(job["plan"], args.speed)
    all_jobs = jobs + air_jobs
    if args.offline:
        validate_start(model, config, all_jobs, dict.fromkeys(JOINTS, 0.0))
        print("Offline check passed. All nine surface Xs and nine air Xs planned from the reference start.")
        return

    mapping = json.loads(args.joint_map.read_text()) if args.joint_map else None
    physical = connect_robot(args.port, args.id)
    try:
        robot = DirectPhysicalRobot(physical, JOINTS, mapping)
        robot.max_speed_deg_s = args.speed
        start = read_joints(robot)
        validate_start(model, config, all_jobs, start)
        print("All nine surface and air X paths passed IK and sampled transfer checks from the measured start.")
        if not args.air_trace:
            print("Encoder check complete. No position commands sent.")
            return
        print(f"Ready to trace 18 diagonal strokes {args.clearance_mm:g} mm above the configured board.")
        if input("Type MOVE to start the physical air trace: ").strip() != "MOVE":
            print("Canceled.")
            return
        start = read_joints(robot)
        validate_start(model, config, all_jobs, start)
        air_trace(robot, model, config, air_jobs, start, args.tolerance_mm/1000)
        print("All nine physical air traces complete.")
    finally:
        physical.disconnect()


if __name__ == "__main__":
    main()
