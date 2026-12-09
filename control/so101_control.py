#!/usr/bin/env python3
"""SO-101 drawing controller. Board coordinates and lengths use metres.

Run in the ROS container: python3 so101_control.py --sim --task draw-board
The same drawing paths run through PreviewRobot or the LeRobot adapter.
"""

import argparse
from contextlib import ExitStack
import json
import math
import random
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

JOINTS = (
    "shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
    "wrist_flex.pos", "wrist_roll.pos", "gripper.pos",
)
BOARD_ROWS = 3
MOTION_DURATION = 2.0
COMMAND_INTERVAL = 0.1
POLL_SECONDS = 0.05
ARM_TOLERANCE = 3.0
GRIPPER_TOLERANCE = 3.0


# Board configuration and cell -> XYZ


def load_config(path):
    """Read board/tool settings and resolve the selected cell to XYZ."""
    config = json.loads(Path(path).read_text())
    center = config["board_center_m"]
    if len(center) != 3 or not all(math.isfinite(value) for value in center):
        raise ValueError("board_center_m must contain three finite numbers")

    positive_settings = (
        "board_cell_size_m", "size_m", "lift_m",
        "speed_m_s", "sample_spacing_m",
    )
    for name in positive_settings:
        if not math.isfinite(config[name]) or config[name] <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if not math.isfinite(config["pen_length_m"]) or config["pen_length_m"] < 0:
        raise ValueError("pen_length_m must be finite and nonnegative")
    if config["sample_spacing_m"] > 0.002:
        raise ValueError("sample_spacing_m must be <= 0.002")
    if config["size_m"] >= config["board_cell_size_m"]:
        raise ValueError("The X must fit inside one board cell")

    config["center_m"] = list(cell_center(config, config["target_cell"]))
    return config


def cell_center(config, cell):
    """[row, column] in 0..2 -> XYZ in metres; [1,1] is board centre."""
    valid = (
        isinstance(cell, (list, tuple))
        and len(cell) == 2
        and all(type(index) is int and 0 <= index < BOARD_ROWS for index in cell)
    )
    if not valid:
        raise ValueError("target_cell must be [row, column] with integers 0..2")
    row, column = cell
    x, y, z = config["board_center_m"]
    size = config["board_cell_size_m"]
    return x + (column - 1) * size, y + (1 - row) * size, z


def robot_cell(row, column):
    """Paper square as the camera sees it (row, column) -> robot cell [row, column].

    The paper is rotated 90 deg relative to the robot base frame.
    """
    return column, BOARD_ROWS - 1 - row


# Robot motion: return to start, approach the board, draw


def connect_robot(port, robot_id):
    """Connect to a calibrated physical SO-101 without starting calibration."""
    try:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    except ImportError:
        from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig

    config = SO101FollowerConfig(port=port, id=robot_id, use_degrees=True)
    robot = SO101Follower(config)
    try:
        robot.connect(calibrate=False)
        if not robot.is_calibrated:
            raise RuntimeError("Calibration not found for this robot ID.")
    except Exception:
        if robot.is_connected:
            robot.disconnect()
        raise
    return robot


def read_joints(robot):
    observation = robot.get_observation()
    return {joint: float(observation[joint]) for joint in JOINTS}


def at_target(measured, target, arm_tolerance=ARM_TOLERANCE):
    return all(
        abs(measured[joint] - target[joint]) <= (
            GRIPPER_TOLERANCE if joint == "gripper.pos" else arm_tolerance
        )
        for joint in JOINTS
    )


def joint_action(angles_rad, gripper=0.0):
    """Five URDF joint angles -> command dictionary and chosen gripper position."""
    return dict(zip(JOINTS, [math.degrees(angle) for angle in angles_rad] + [gripper]))


def move_to(robot, target, duration=MOTION_DURATION, timeout=None):
    """Interpolate joint commands and wait for three readings at the target."""
    initial = read_joints(robot)
    if not all(math.isfinite(v) for v in (*initial.values(), *target.values())):
        raise ValueError("Non-finite joint position")
    if hasattr(robot, "max_speed_deg_s"):
        duration = max(duration, max(abs(target[j]-initial[j]) for j in JOINTS[:-1])/robot.max_speed_deg_s)
        timeout = getattr(robot, "endpoint_timeout_s", 10.0) if timeout is None else timeout
        print(f"Moving over {duration:.2f}s.", flush=True)
    start = time.perf_counter()
    steps = max(1, math.ceil(duration / COMMAND_INTERVAL))

    # Send incremental position commands instead of one sudden jump.
    for i in range(1, steps + 1):
        fraction = i / steps
        waypoint = {
            joint: initial[joint] + fraction * (target[joint] - initial[joint])
            for joint in JOINTS
        }
        sent = robot.send_action(waypoint)
        for joint in JOINTS:
            if not math.isfinite(float(sent[joint])) or abs(float(sent[joint]) - waypoint[joint]) > 0.05:
                raise RuntimeError(f"Safety limit clipped {joint}; stopping.")
        due = start + duration * fraction
        time.sleep(max(0.0, due - time.perf_counter()))

    consecutive = 0
    last_warning = time.perf_counter()
    deadline = last_warning+timeout if timeout is not None else None
    while True:
        measured = read_joints(robot)
        if not all(math.isfinite(v) for v in measured.values()):
            raise RuntimeError("Non-finite encoder feedback")
        tolerance = getattr(robot, "goal_tolerance_deg", ARM_TOLERANCE)
        consecutive = consecutive + 1 if at_target(measured, target, tolerance) else 0
        if consecutive >= 3:
            return time.perf_counter() - start, measured
        if deadline is not None and time.perf_counter() > deadline:
            errors = "\n  ".join(
                f"{j}: target={target[j]:.2f}, measured={measured[j]:.2f}, "
                f"error={abs(target[j]-measured[j]):.2f} "
                f"{'units' if j == 'gripper.pos' else 'deg'}"
                for j in JOINTS
            )
            raise RuntimeError("Robot did not reach the joint target before the timeout:\n  "+errors)

        if time.perf_counter() - last_warning >= 30:
            print("  Still waiting to reach the target; check the arm.", flush=True)
            last_warning = time.perf_counter()
        time.sleep(POLL_SECONDS)


def move_to_start(robot, start, duration=MOTION_DURATION):
    """Return to the joint pose saved before drawing."""
    print("RETURN TO START (pen up)", flush=True)
    return move_to(robot, start, duration=duration)


def jog_robot(robot, degrees=2.0, duration=MOTION_DURATION):
    """Small shoulder-pan test in calibrated motor degrees, then return."""
    initial = read_joints(robot)
    target = dict(initial)
    target["shoulder_pan.pos"] += degrees
    for label, goal in (("JOG", target), ("RETURN", initial)):
        print(f"{label}: shoulder_pan={goal['shoulder_pan.pos']:.2f} deg", flush=True)
        move_to(robot, goal, duration=duration, timeout=5.0)
        deadline = time.monotonic()+5.0
        while abs(read_joints(robot)["shoulder_pan.pos"]-goal["shoulder_pan.pos"]) > 0.5:
            if time.monotonic() > deadline:
                raise RuntimeError("Shoulder pan did not reach the jog target; stopped")
            time.sleep(POLL_SECONDS)


def move_to_draw_position(robot, plan, duration=MOTION_DURATION):
    """Move above the first endpoint with the pen lifted."""
    print("Move above start of X (pen up).", flush=True)
    target = joint_action(plan[0]["q"], getattr(robot, "gripper_position", 0.0))
    return move_to(robot, target, duration=duration)


def move_to_cell_and_return(robot, plan, duration=MOTION_DURATION):
    """Visit above the selected cell centre without touching the board."""
    start = read_joints(robot)
    print("Move above cell centre (pen up).", flush=True)
    target = joint_action(plan[0]["q"], getattr(robot, "gripper_position", 0.0))
    move_to(robot, target, duration=duration)
    move_to_start(robot, start, duration=duration)


def draw_x(robot, plan, on_sample=None, duration=MOTION_DURATION):
    """Execute a prevalidated joint path, then return with the pen lifted.

    on_sample(previous, current) is an optional observer for simulation visuals.
    The caller owns the robot connection, calibration mapping and final hold.
    """
    move_to_draw_position(robot, plan, duration=duration)
    phase = None
    for previous, sample in zip(plan, plan[1:]):
        if sample["phase"] != phase:
            phase = sample["phase"]
            print(f"DRAW: {phase}", flush=True)
        # Pace each segment before sending its endpoint. The physical adapter
        # sends once; it does not block on intermediate encoder tracking.
        interval = sample["dt"]
        if hasattr(robot, "max_speed_deg_s"):
            delta = max(abs(math.degrees(b-a)) for a, b in zip(previous["q"], sample["q"]))
            interval = max(interval, delta/robot.max_speed_deg_s)
        time.sleep(interval)
        action = joint_action(sample["q"], getattr(robot, "gripper_position", 0.0))
        sent = robot.send_action(action)
        if any(not math.isfinite(float(sent[j])) or abs(float(sent[j])-action[j]) > 0.05 for j in JOINTS):
            raise RuntimeError("Servo safety limit clipped drawing waypoint; stopping.")
        if on_sample is not None:
            on_sample(previous, sample)
    if hasattr(robot, "endpoint_timeout_s"):
        # Verify the final lifted pose before returning toward the initial pose.
        move_to(robot, joint_action(plan[-1]["q"], robot.gripper_position), duration=COMMAND_INTERVAL)
    print("X complete. Pen lifted.", flush=True)


def draw_board(robot, jobs, on_cell=None, on_sample=None, duration=MOTION_DURATION):
    """Draw each cell once, returning to the captured starting pose after each X."""
    start = read_joints(robot)
    print("Saved initial joint pose. Returning here after every cell.", flush=True)
    for index, job in enumerate(jobs, 1):
        print(f"\n=== Cell {job['cell']} ({index}/{len(jobs)}) ===", flush=True)
        if on_cell is not None:
            on_cell(job["cell"])
        draw_x(robot, job["plan"], on_sample=on_sample, duration=duration)
        move_to_start(robot, start, duration=duration)
    print("All nine cells complete. Robot is back at its initial pose.", flush=True)


def play_game(robot, model, config, jobs, start, observer, duration, camera=None, *, detect_x=False, vision=None):
    from tictactoe import play

    by_cell = {tuple(job["cell"]): job for job in jobs}

    def draw_cell(row, column):
        # The Gradio button already says the board is clear, so the arm starts at once.
        job = by_cell[robot_cell(row, column)]
        measured = read_joints(robot)
        validate_board_transfers(model, config, [job], measured)
        observer.begin_cell(job["cell"])
        draw_x(robot, job["plan"], on_sample=observer.record_sample, duration=duration)
        move_to_start(robot, start, duration=duration)

    if camera is None:
        play(draw_cell)
    elif vision is not None:
        play(draw_cell, vision)  # panel already open, opened before Start
    else:
        with open_yolo_panel(camera, detect_x) as vision:
            play(draw_cell, vision)


# Cartesian path planning and validation


def plan_move(model, config):
    """Plan one pen-up target above the selected cell centre."""
    x, y, z = config["center_m"]
    target = (x, y, z + config["lift_m"])
    q = model.ik(target, [0, 0, -1.4, 0, 0], restarts=32)
    return [{"xyz": target, "q": q, "stroke": None, "dt": 0.0, "phase": "approach"}]


def plan_x(model, config, *, wrist_roll=None):
    """Sample two Cartesian diagonals, with a pen-up transfer between them."""
    x, y, z = config["center_m"]
    half, lift = config["size_m"] / 2, config["lift_m"]
    fraction = config.get("crossing_fraction_from_bottom", 0.5)
    if not 0 < fraction < 1:
        raise ValueError("crossing_fraction_from_bottom must be between 0 and 1 (exclusive)")
    # Both strokes start at the near (-X) edge. Their lateral spans set
    # how far along +X they cross while keeping both touchdowns at equal reach.
    scale = half / max(fraction, 1 - fraction)
    near_half = scale * fraction
    far_half = scale * (1 - fraction)
    a, b = (x-half, y-near_half, z), (x+half, y+far_half, z)
    c, d = (x-half, y+near_half, z), (x+half, y-far_half, z)

    def above(point):
        return point[0], point[1], point[2] + lift

    seed = [0, 0, -1.4, 0, 0]
    q = model.ik(above(a), seed, restarts=32, wrist_roll=wrist_roll)
    plan = [{"xyz": above(a), "q": q, "stroke": None, "dt": 0.0, "phase": "approach"}]
    segments = [
        (a, None, "lower"),
        (b, 0, "draw first diagonal"),
        (above(b), None, "lift"),
        (above(c), None, "transfer"),
        (c, None, "lower"),
        (d, 1, "draw second diagonal"),
        (above(d), None, "lift"),
    ]
    for target, stroke, phase in segments:
        start = plan[-1]["xyz"]
        distance = math.dist(start, target)
        count = max(1, math.ceil(distance / config["sample_spacing_m"]))
        for i in range(1, count+1):
            point = target if i == count else tuple(v + (w-v)*i/count for v, w in zip(start, target))
            next_q = model.ik(point, q, wrist_roll=wrist_roll)
            delta = max(abs(v-w) for v, w in zip(next_q, q))
            if delta > math.radians(5):
                raise ValueError(f"Discontinuous IK at {point}")
            dt = max(distance/count/config["speed_m_s"], delta/math.radians(25), 0.03)
            plan.append({"xyz": point, "q": next_q, "stroke": stroke, "dt": dt, "phase": phase})
            q = next_q
    return plan


def plan_board(model, config, planner=plan_x):
    """Preflight all nine cells before any robot movement."""
    jobs = []
    for row in range(BOARD_ROWS):
        for column in range(BOARD_ROWS):
            cell = list(robot_cell(row, column))
            cell_config = dict(config, target_cell=cell, center_m=list(cell_center(config, cell)))
            try:
                plan = planner(model, cell_config)
            except ValueError as error:
                raise ValueError(f"Cell {cell}: {error}") from error
            jobs.append({"cell": cell, "plan": plan})
    return jobs


def validate_board_transfers(model, config, jobs, start):
    """Check sampled pen-tip clearance on approach/return; no body collision model."""
    start_q = [math.radians(start[j]) for j in JOINTS[:-1]]
    x, y, z = config["board_center_m"]
    half = config["board_cell_size_m"]*1.5
    for job in jobs:
        for initial, target in ((start_q, job["plan"][0]["q"]), (job["plan"][-1]["q"], start_q)):
            for i in range(101):
                q = [a+(b-a)*i/100 for a, b in zip(initial, target)]
                px, py, pz = [r[3] for r in model.fk(q)[:3]]
                if abs(px-x) <= half and abs(py-y) <= half and pz <= z+0.0005:
                    raise ValueError(f"Cell {job['cell']}: pen tip crosses board during approach/return")


def summarize(model, plan):
    error = max(math.dist([row[3] for row in model.fk(p["q"])[:3]], p["xyz"]) for p in plan)
    print(f"Motion plan: {len(plan)} Cartesian samples; max FK error={error*1000:.3f} mm; "
          f"drawing sequence={sum(p['dt'] for p in plan):.1f}s", flush=True)


def limit_plan_speed(plan, speed):
    """Keep the Cartesian path, lengthening segments to respect joint speed."""
    for previous, sample in zip(plan, plan[1:]):
        delta = max(abs(math.degrees(b-a)) for a, b in zip(previous["q"], sample["q"]))
        sample["dt"] = max(sample["dt"], delta/speed)


# Kinematics: URDF model, forward kinematics and inverse kinematics


def matmul(a, b):
    return [[sum(x * y for x, y in zip(row, col)) for col in zip(*b)] for row in a]


def identity():
    return [[float(i == j) for j in range(4)] for i in range(4)]


def transform(xyz=(0, 0, 0), rpy=(0, 0, 0)):
    """URDF origin: translation and roll/pitch/yaw -> homogeneous matrix."""
    r, p, y = rpy
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return [
        [cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr, xyz[0]],
        [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr, xyz[1]],
        [-sp, cp*sr, cp*cr, xyz[2]],
        [0, 0, 0, 1],
    ]


def rotation(axis, angle):
    norm = math.sqrt(sum(v*v for v in axis))
    x, y, z = [v / norm for v in axis]
    c, s, d = math.cos(angle), math.sin(angle), 1 - math.cos(angle)
    return [[c+x*x*d, x*y*d-z*s, x*z*d+y*s, 0],
            [y*x*d+z*s, c+y*y*d, y*z*d-x*s, 0],
            [z*x*d-y*s, z*y*d+x*s, c+z*z*d, 0], [0, 0, 0, 1]]


def solve_linear(a, b):
    """Small pivoted Gaussian solve for damped normal equations."""
    rows = [list(row) + [rhs] for row, rhs in zip(a, b)]
    n = len(b)
    for col in range(n):
        pivot = max(range(col, n), key=lambda i: abs(rows[i][col]))
        rows[col], rows[pivot] = rows[pivot], rows[col]
        divisor = rows[col][col]
        if abs(divisor) < 1e-15:
            raise ValueError("Singular IK system")
        rows[col] = [v / divisor for v in rows[col]]
        for row in range(n):
            if row != col:
                factor = rows[row][col]
                rows[row] = [v - factor*w for v, w in zip(rows[row], rows[col])]
    return [row[-1] for row in rows]


class ArmModel:
    """Five-joint URDF chain with a pen tip along the tool's local +Z."""
    def __init__(self, urdf, joints, tool_link, pen_length):
        self.names = [j.removesuffix(".pos") for j in joints[:-1]]
        self.pen_length = pen_length
        root = ET.parse(urdf).getroot()
        by_child = {j.find("child").attrib["link"]: j for j in root.findall("joint")}
        chain, link = [], tool_link
        while link != "base_link":
            if link not in by_child:
                raise ValueError(f"No URDF chain from base_link to {tool_link}")
            joint = by_child[link]
            chain.append(joint)
            link = joint.find("parent").attrib["link"]
        self.chain, self.limits = [], {}
        for joint in reversed(chain):
            origin = joint.find("origin")
            attrs = origin.attrib if origin is not None else {}
            xyz = [float(v) for v in attrs.get("xyz", "0 0 0").split()]
            rpy = [float(v) for v in attrs.get("rpy", "0 0 0").split()]
            name = joint.attrib["name"]
            axis_node = joint.find("axis")
            axis = [float(v) for v in axis_node.attrib["xyz"].split()] if axis_node is not None else [1, 0, 0]
            if joint.attrib["type"] != "fixed":
                if name not in self.names or joint.attrib["type"] != "revolute":
                    raise ValueError(f"Unsupported joint in pen chain: {name}")
                limit = joint.find("limit")
                self.limits[name] = (float(limit.attrib["lower"]), float(limit.attrib["upper"]))
            self.chain.append((name, transform(xyz, rpy), axis))
        if set(self.limits) != set(self.names):
            raise ValueError("Pen chain must contain the five arm joints")

    def link_poses(self, q):
        """Yield each chain link pose in base_link, from shoulder to tool."""
        result = identity()
        values = dict(zip(self.names, q))
        for name, origin, axis in self.chain:
            result = matmul(result, origin)
            if name in values:
                result = matmul(result, rotation(axis, values[name]))
            yield result

    def fk(self, q):
        """Joint angles in radians -> pen-tip pose in base_link."""
        *_, tool = self.link_poses(q)
        return matmul(tool, transform((0, 0, self.pen_length)))

    def feature(self, q):
        t = self.fk(q)
        return [t[i][3] for i in range(3)] + [0.08*t[i][2] for i in range(3)]

    def ik(self, target, seed, restarts=0, *, wrist_roll=None):
        """XYZ -> joint angles, holding the pen axis downward and yaw free."""
        desired = list(target) + [0, 0, -0.08]
        active = list(range(len(self.names)))
        if wrist_roll is not None:
            roll_index = self.names.index("wrist_roll")
            lower, upper = self.limits["wrist_roll"]
            if not lower <= wrist_roll <= upper:
                raise ValueError(f"Measured wrist roll {math.degrees(wrist_roll):.1f} deg is outside "
                                 f"the modeled range [{math.degrees(lower):.1f}, {math.degrees(upper):.1f}] deg.")
            active.remove(roll_index)
        rng = random.Random(12)
        for attempt in range(restarts + 1):
            q = list(seed) if attempt == 0 else [rng.uniform(*self.limits[n]) for n in self.names]
            if wrist_roll is not None:
                q[roll_index] = wrist_roll
            for _ in range(180):
                current = self.feature(q)
                error = [a-b for a, b in zip(desired, current)]
                if math.dist(current[:3], target) < 0.00005 and math.dist(current[3:], desired[3:]) < 0.0004:
                    return q
                h = 1e-5
                columns = []
                for j in active:
                    shifted = q.copy()
                    shifted[j] += h
                    columns.append([(v-w)/h for v, w in zip(self.feature(shifted), current)])
                jac = list(zip(*columns))
                a = [[sum(row[i]*row[j] for row in jac) + (1e-5 if i == j else 0) for j in range(len(active))] for i in range(len(active))]
                b = [sum(row[i]*e for row, e in zip(jac, error)) for i in range(len(active))]
                step = solve_linear(a, b)
                scale = min(1.0, 0.15 / max(max(abs(v) for v in step), 1e-12))
                previous = sum(v*v for v in error)
                for _ in range(8):
                    candidate = q.copy()
                    for j, delta in zip(active, step):
                        lower, upper = self.limits[self.names[j]]
                        candidate[j] = max(lower, min(upper, q[j] + scale*delta))
                    if sum((a-b)**2 for a, b in zip(desired, self.feature(candidate))) < previous:
                        q = candidate
                        break
                    scale *= 0.5
                else:
                    break
        raise ValueError(f"IK failed at XYZ={tuple(round(v, 5) for v in target)}; adjust board position/size")


# Command-line entry point


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Draw X on the SO-101 3x3 board")
    parser.add_argument("--port", help="Physical robot USB serial port")
    parser.add_argument("--id", help="Physical robot calibration ID")
    parser.add_argument("--sim", action="store_true", help="Use the ROS simulation adapter")
    parser.add_argument("--task", choices=("read", "live", "jog", "move", "move-board", "draw-x", "draw-board", "play"), default="move")
    parser.add_argument("--camera", type=int, help="Camera index: the yolo26 model reads your O in play (Gradio panel)")
    parser.add_argument("--detect-x", action="store_true",
                        help="Check once, after the arm is done, that the X was drawn (needs --camera)")
    parser.add_argument("--jog-deg", type=float, default=2.0, help="Physical shoulder-pan test offset; maximum 5 deg")
    parser.add_argument("--live-port", type=int, default=5002, help="Read-only physical feedback server port")
    parser.add_argument("--joint-map", type=Path, help="Measured URDF signs/offsets JSON for commands and feedback")
    parser.add_argument("--draw-config", type=Path, default=Path(__file__).with_name("draw_x_config.json"))
    parser.add_argument("--urdf", type=Path, help="Robot URDF; defaults to installed so101_description")
    parser.add_argument("--duration", type=float, default=MOTION_DURATION, help="Seconds for approach/return")
    parser.add_argument("--speed", type=float, default=10.0, help="Maximum joint speed in degrees/second")
    parser.add_argument("--timeout", type=float, default=10.0, help="Seconds to wait for endpoint arrival")
    parser.add_argument("--check", action="store_true", help="Validate paths without starting ROS")
    args = parser.parse_args(argv)
    if args.camera is not None and (args.task != "play" or args.camera < 0):
        parser.error("--camera requires --task play and a nonnegative camera index")
    if args.detect_x and args.camera is None:
        parser.error("--detect-x needs --camera")
    if args.task in ("read", "live", "jog"):
        if args.sim or args.check:
            parser.error(f"{args.task} connects to the physical robot; omit --sim and --check")
        if not args.port or not args.id:
            parser.error("physical connection requires --port and --id")
    elif not args.sim and not args.check and (not args.port or not args.id):
        parser.error("physical drawing requires --port and --id; use --sim for simulation")
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("duration must be finite and positive")
    for name in ("speed", "timeout"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name} must be finite and positive")
    if not math.isfinite(args.jog_deg) or abs(args.jog_deg) > 5:
        parser.error("--jog-deg must be finite and between -5 and 5")
    if not 1 <= args.live_port <= 65535:
        parser.error("--live-port must be between 1 and 65535")
    return args


def run_physical_live(args):
    """Own the USB connection on Mac and stream measured encoders to Docker."""
    from so101_real_robot import FeedbackServer, LockedRobot

    mapping = json.loads(args.joint_map.read_text()) if args.joint_map else None
    physical = connect_robot(args.port, args.id)
    robot = LockedRobot(physical)
    try:
        with FeedbackServer(robot, JOINTS, port=args.live_port, joint_map=mapping) as bridge:
            print("Open Docker RViz with: bash run_simulation.sh source:=real", flush=True)
            if args.task == "jog":
                print(f"Physical test: pan {args.jog_deg:+g} deg, then back to the current pose.", flush=True)
                if input("Open RViz first, then type MOVE to start: ").strip() == "MOVE":
                    jog_robot(robot, args.jog_deg, duration=max(2.0, args.duration))
                else:
                    print("Movement canceled. Live feedback continues.", flush=True)
            print("Live physical feedback active. Ctrl+C to disconnect.", flush=True)
            while True:
                data, code = bridge.get_state()
                if code != 200:
                    raise RuntimeError(f"Physical feedback failed: {data}")
                time.sleep(0.1)
    except KeyboardInterrupt:
        print("Stopped by user.", flush=True)
    finally:
        physical.disconnect()


def open_yolo_panel(camera, detect_x):
    """Gradio panel + yolo26 cell classifier. Detects only on the button (and once per X with --detect-x)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "yolo26"))
    from yolo_play import open_yolo_vision

    return open_yolo_vision(camera, detect_x)


def run_physical_drawing(args, config, model, jobs):
    """Execute the same preplanned paths on LeRobot and keep real feedback live."""
    from so101_real_robot import FeedbackServer, LockedRobot, DirectPhysicalRobot

    stack = ExitStack()

    mapping = json.loads(args.joint_map.read_text()) if args.joint_map else None
    physical = connect_robot(args.port, args.id)
    raw_robot = LockedRobot(physical)
    try:
        robot = DirectPhysicalRobot(raw_robot, JOINTS, mapping)
        robot.max_speed_deg_s = args.speed
        robot.endpoint_timeout_s = args.timeout
        with FeedbackServer(raw_robot, JOINTS, port=args.live_port, joint_map=mapping) as bridge:
            start = read_joints(robot)
            drawing = args.task in ("draw-x", "draw-board", "play")
            if drawing:
                roll = start["wrist_roll.pos"]
                for job in jobs:
                    cell_config = dict(config, center_m=cell_center(config, job["cell"]))
                    job["plan"] = plan_x(model, cell_config, wrist_roll=math.radians(roll))
                    limit_plan_speed(job["plan"], args.speed)
                print(f"Drawing wrist roll held at {roll:.1f} deg.", flush=True)
            validate_board_transfers(model, config, jobs, start)
            print(f"REAL ROBOT: {args.task}, {len(jobs)} cell(s).", flush=True)
            print(f"Direct waypoint streaming: {args.speed:g} deg/s, endpoint tolerance 5 deg.", flush=True)
            print("Open Docker: bash run_simulation.sh source:=real", flush=True)
            panel = None
            if args.task == "play" and args.camera is not None:
                # Open the Gradio panel first so you can check the camera; its Start button replaces MOVE.
                panel = stack.enter_context(open_yolo_panel(args.camera, args.detect_x))
                print("Open the game panel and press Start to begin (Ctrl+C to cancel).", flush=True)
                panel.wait_for_start()
            elif input(f"Type MOVE to execute {args.task}: ").strip() != "MOVE":
                print("Movement canceled.", flush=True)
                return
            # Recheck the measured start if the arm was moved while waiting.
            start = read_joints(robot)
            if drawing and abs(start["wrist_roll.pos"] - roll) > ARM_TOLERANCE:
                raise ValueError("Wrist moved after planning. Restart from the desired wrist position.")
            validate_board_transfers(model, config, jobs, start)
            if args.task in ("move", "move-board"):
                for job in jobs:
                    print(f"Visit cell {job['cell']} (pen up).", flush=True)
                    move_to_cell_and_return(robot, job["plan"], duration=args.duration)
            elif args.task == "play":
                play_game(robot, model, config, jobs, start, bridge, args.duration, args.camera,
                          detect_x=args.detect_x, vision=panel)
            elif args.task == "draw-board":
                draw_board(robot, jobs, on_cell=bridge.begin_cell,
                           on_sample=bridge.record_sample, duration=args.duration)
            else:
                bridge.begin_cell(jobs[0]["cell"])
                draw_x(robot, jobs[0]["plan"], on_sample=bridge.record_sample, duration=args.duration)
                move_to_start(robot, start, duration=args.duration)
            print("Task complete. Keeping physical feedback active; Ctrl+C to disconnect.", flush=True)
            while True:
                data, code = bridge.get_state()
                if code != 200:
                    raise RuntimeError(f"Physical feedback failed: {data}")
                time.sleep(0.1)
    except KeyboardInterrupt:
        print("Stopped by user.", flush=True)
    finally:
        stack.close()
        physical.disconnect()


def main(argv=None):
    args = parse_args(argv)
    if args.task in ("live", "jog"):
        run_physical_live(args)
        return
    if args.task == "read":
        robot = connect_robot(args.port, args.id)
        try:
            for name, value in read_joints(robot).items():
                unit = "0-100" if name == "gripper.pos" else "deg"
                print(f"{name:<22} {value:8.2f} {unit}", flush=True)
        finally:
            robot.disconnect()
        return

    bundled_urdf = Path(__file__).resolve().with_name("so101_new_calib.urdf")
    if args.urdf == Path(bundled_urdf.name) and not args.urdf.exists():
        args.urdf = bundled_urdf
    if args.urdf is None:
        try:
            from ament_index_python.packages import get_package_share_directory
            args.urdf = Path(get_package_share_directory("so101_description")) / "urdf/so101_new_calib.urdf"
        except ImportError:
            args.urdf = bundled_urdf

    config = load_config(args.draw_config)
    model = ArmModel(args.urdf, JOINTS, config["tool_link"], config["pen_length_m"])

    # Plan every point before connecting to the simulation.
    if args.task in ("draw-board", "play"):
        jobs = plan_board(model, config)
    elif args.task == "move-board":
        jobs = plan_board(model, config, planner=plan_move)
    elif args.task == "move":
        jobs = [{"cell": config["target_cell"], "plan": plan_move(model, config)}]
    else:
        jobs = [{"cell": config["target_cell"], "plan": plan_x(model, config)}]
    if args.sim or args.check:
        validate_board_transfers(model, config, jobs, dict.fromkeys(JOINTS, 0.0))
    for job in jobs:
        limit_plan_speed(job["plan"], args.speed)
        print(f"Cell {job['cell']}: XYZ={cell_center(config, job['cell'])}", flush=True)
        summarize(model, job["plan"])
    if args.check:
        return
    if not args.sim:
        run_physical_drawing(args, config, model, jobs)
        return

    # ROS and RViz stay outside the planning and motion functions above.
    from so101_sim_control import PreviewRobot
    from draw_scene import DrawScene

    robot = PreviewRobot(args.urdf, JOINTS)
    robot.max_speed_deg_s = args.speed
    robot.goal_tolerance_deg = 5.0
    try:
        scene = DrawScene(robot.node, model, config)
        robot.on_publish = scene.publish
        # Allow ROS discovery before the first movement.
        for _ in range(20):
            robot.publish()
            time.sleep(COMMAND_INTERVAL)

        if args.task in ("move", "move-board"):
            for job in jobs:
                print(f"Visit cell {job['cell']} (pen up).", flush=True)
                move_to_cell_and_return(robot, job["plan"], duration=args.duration)
        elif args.task == "play":
            play_game(robot, model, config, jobs, read_joints(robot), scene, args.duration, args.camera,
                      detect_x=args.detect_x)
        elif args.task == "draw-board":
            draw_board(
                robot, jobs, on_cell=scene.begin_cell,
                on_sample=scene.record_sample, duration=args.duration,
            )
        else:
            draw_x(
                robot, jobs[0]["plan"], on_sample=scene.record_sample,
                duration=args.duration,
            )

        print("Finished. Ctrl+C to close RViz.", flush=True)
        while True:
            robot.publish()
            time.sleep(POLL_SECONDS)
    except KeyboardInterrupt:
        print("Stopped by user.", flush=True)
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
