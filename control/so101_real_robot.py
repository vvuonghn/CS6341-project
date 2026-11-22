"""Physical feedback bridge: Mac owns USB; Docker only reads measured states.

No HTTP route accepts motor commands. ROS imports are confined to run_viewer().

Mac (LeRobot): so101_control.py --task draw-board --port SERIAL --id ROBOT_ID
Docker: bash run_simulation.sh source:=real
Open RViz, then type MOVE in the Mac terminal to draw every cell and return.
For read-only live feedback, use --task live instead of jog.

Optional --joint-map JSON on Mac: {"offsets_deg": {"shoulder_pan": 0.0, ...},
"signs": {"shoulder_pan": 1, ...}, "verified": false}.
Without measured offsets, real encoders are shown as direct URDF angles;
the displayed zero pose is unverified. PhysicalRobot applies the inverse map
to motor commands. Identity mapping uses direct degrees like the old controller;
it does not establish a calibrated real-world XYZ frame for the board.
"""

import argparse
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen


class LockedRobot:
    """Serialize servo-bus access between the controller and feedback sampler."""

    def __init__(self, robot):
        self.robot = robot
        self.lock = threading.Lock()

    def get_observation(self):
        with self.lock:
            return self.robot.get_observation()

    def send_action(self, action):
        with self.lock:
            return self.robot.send_action(action)


class PhysicalRobot:
    """Same degree-based interface as PreviewRobot, backed by real servos.

    Default signs/offsets are identity, matching the original joint-position
    controller. Optional measured offsets are applied in both directions.
    Commands are slew-limited and bounded to the original 3-degree tolerance.
    """

    max_speed_deg_s = 10
    goal_tolerance_deg = 3.0
    max_encoder_lead_deg = 3.0
    stall_timeout_s = 5.0
    command_period_s = 0.05

    def __init__(self, robot, joints, joint_map=None):
        self.robot, self.joints = robot, joints
        mapping = joint_map or {}
        self.offsets = mapping.get("offsets_deg", {})
        self.signs = mapping.get("signs", {})
        for joint in joints[:-1]:
            name = joint.removesuffix(".pos")
            if self.signs.get(name, 1.0) not in (-1, 1) or not math.isfinite(self.offsets.get(name, 0.0)):
                raise ValueError(f"Invalid physical joint mapping for {name}")
        self.command = self._read_raw()
        self.gripper_position = self.command["gripper.pos"]

    def _read_raw(self):
        data = self.robot.get_observation()
        values = {joint: float(data[joint]) for joint in self.joints}
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError("Non-finite encoder feedback")
        return values

    def get_observation(self):
        values = self._read_raw()
        for joint in self.joints[:-1]:
            name = joint.removesuffix(".pos")
            values[joint] = (values[joint]*self.signs.get(name, 1.0)+self.offsets.get(name, 0.0)+180)%360-180
        return values

    def _motion_error(self, reason, target, measured):
        details = []
        for joint in self.joints:
            unit = "units" if joint == "gripper.pos" else "deg"
            details.append(
                f"{joint}: target={target[joint]:.2f}, "
                f"measured={measured[joint]:.2f}, "
                f"error={abs(target[joint]-measured[joint]):.2f} {unit}"
            )
        return RuntimeError(reason+"\n  "+"\n  ".join(details))

    def send_action(self, action):
        raw = self._read_raw()
        goal = {}
        for joint in self.joints:
            value = float(action[joint])
            if not math.isfinite(value):
                raise ValueError(f"Non-finite target for {joint}")
            if joint == "gripper.pos":
                if not 0 <= value <= 100:
                    raise ValueError("Gripper target must be in 0..100")
                goal[joint] = value
            else:
                name = joint.removesuffix(".pos")
                inverse = (value-self.offsets.get(name, 0.0))/self.signs.get(name, 1.0)
                goal[joint] = raw[joint]+(inverse-raw[joint]+180)%360-180

        last_progress = time.monotonic()
        best_remaining = sum(abs(goal[j]-self.command[j]) for j in self.joints)
        while True:
            measured = self._read_raw()
            command = {}
            for joint in self.joints:
                previous = self.command[joint]
                step = self.max_speed_deg_s*self.command_period_s if joint != "gripper.pos" else 1.0
                candidate = previous+max(-step, min(step, goal[joint]-previous))
                if joint != "gripper.pos":
                    # Limit this joint independently; a slow elbow need not
                    # freeze wrist/pan commands that are already tracking.
                    if goal[joint] > previous:
                        candidate = max(previous, min(candidate, measured[joint]+self.max_encoder_lead_deg))
                    else:
                        candidate = min(previous, max(candidate, measured[joint]-self.max_encoder_lead_deg))
                command[joint] = candidate

            within_lead = all(
                abs(command[j]-measured[j]) <= self.max_encoder_lead_deg+1e-9
                for j in self.joints[:-1]
            )
            changed = any(abs(command[j]-self.command[j]) > 1e-6 for j in self.joints)
            if within_lead and changed:
                sent = self.robot.send_action(command)
                clipped = [j for j in self.joints if abs(float(sent[j])-command[j]) > 0.05]
                if clipped:
                    details = "; ".join(f"{j}: requested={command[j]:.2f}, sent={float(sent[j]):.2f}" for j in clipped)
                    raise RuntimeError(f"Servo safety limit clipped a target; stopping. {details}")
                self.command = command

            remaining = sum(abs(goal[j]-self.command[j]) for j in self.joints)
            if remaining < best_remaining-0.001:
                best_remaining = remaining
                last_progress = time.monotonic()
            if within_lead and all(abs(goal[j]-self.command[j]) < 0.001 for j in self.joints):
                # Intermediate commands are streamed, rather than settling at
                # every sub-degree waypoint. move_to() checks endpoint arrival.
                time.sleep(self.command_period_s)
                return dict(action)
            if time.monotonic()-last_progress > self.stall_timeout_s:
                raise self._motion_error(
                    f"Servo tracking stalled: no command progress for {self.stall_timeout_s:g}s "
                    f"within {self.max_encoder_lead_deg:g} deg encoder lead.",
                    goal, measured,
                )
            time.sleep(self.command_period_s)


class DirectPhysicalRobot(PhysicalRobot):
    """Map coordinates and send each waypoint once, without a tracking gate.

The controller owns interpolation, timing, speed limits and endpoint checks.
The older PhysicalRobot remains available for comparison.
"""

    max_speed_deg_s = 10.0
    goal_tolerance_deg = 5.0
    endpoint_timeout_s = 10.0

    def send_action(self, action):
        raw = self._read_raw()
        goal = {}
        for joint in self.joints:
            value = float(action[joint])
            if not math.isfinite(value):
                raise ValueError(f"Non-finite target for {joint}")
            if joint == "gripper.pos":
                if not 0 <= value <= 100:
                    raise ValueError("Gripper target must be in 0..100")
                goal[joint] = value
            else:
                name = joint.removesuffix(".pos")
                inverse = (value-self.offsets.get(name, 0.0))/self.signs.get(name, 1.0)
                goal[joint] = raw[joint]+(inverse-raw[joint]+180)%360-180
        sent = self.robot.send_action(goal)
        for joint in self.joints:
            if not math.isfinite(float(sent[joint])) or abs(float(sent[joint])-goal[joint]) > 0.05:
                raise RuntimeError(f"Servo safety limit clipped {joint}; stopping.")
        return dict(action)


class FeedbackServer:
    def __init__(self, robot, joints, host="0.0.0.0", port=5002, joint_map=None):
        self.robot, self.joints = robot, joints
        self.mapping = joint_map or {}
        self.offsets = self.mapping.get("offsets_deg", {})
        self.signs = self.mapping.get("signs", {})
        for joint in joints[:-1]:
            name = joint.removesuffix(".pos")
            if not math.isfinite(self.offsets.get(name, 0.0)):
                raise ValueError(f"Non-finite offset for {name}")
            if self.signs.get(name, 1.0) not in (-1, 1):
                raise ValueError(f"Invalid axis sign for {name}")
        self.lock = threading.Lock()
        self.snapshot = None
        self.last_sample = None
        self.error = None
        self.drawing = {"cell": None, "stroke": None}
        self.sequence = 0
        self.stop = threading.Event()
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path != "/state":
                    self.send_error(404)
                    return
                payload, code = bridge.get_state()
                body = json.dumps(payload, allow_nan=False).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.http = ThreadingHTTPServer((host, port), Handler)
        self.http.daemon_threads = True
        self.threads = []

    def sample(self):
        observation = self.robot.get_observation()
        measured = {joint: float(observation[joint]) for joint in self.joints}
        if not all(math.isfinite(value) for value in measured.values()):
            raise ValueError("Non-finite encoder feedback")
        angles = {}
        for joint in self.joints[:-1]:
            name = joint.removesuffix(".pos")
            angle = measured[joint]*self.signs.get(name, 1.0) + self.offsets.get(name, 0.0)
            angles[name] = (angle+180.0) % 360.0-180.0
        with self.lock:
            self.sequence += 1
            self.snapshot = {
                "raw_joints": measured,
                "urdf_arm_deg": angles,
                "mapping_verified": self.mapping.get("verified", False) is True,
                "sequence": self.sequence,
                "drawing": dict(self.drawing),
            }
            self.last_sample = time.monotonic()
            self.error = None

    def begin_cell(self, cell):
        with self.lock:
            self.drawing = {"cell": list(cell), "stroke": None}

    def record_sample(self, previous, sample):
        with self.lock:
            self.drawing["stroke"] = sample["stroke"]

    def get_state(self):
        with self.lock:
            if self.error or self.snapshot is None:
                return {"ok": False, "error": self.error or "Waiting for encoder feedback"}, 503
            age = time.monotonic()-self.last_sample
            return dict(self.snapshot, ok=age <= 1.0, age_s=age), 200 if age <= 1.0 else 503

    def _sample_loop(self):
        while not self.stop.wait(0.1):
            try:
                self.sample()
            except Exception as error:
                with self.lock:
                    self.error = str(error)

    def __enter__(self):
        try:
            self.sample()
        except Exception:
            self.http.server_close()
            raise
        for target in (self.http.serve_forever, self._sample_loop):
            thread = threading.Thread(target=target, daemon=True)
            thread.start()
            self.threads.append(thread)
        print(f"Live encoder feedback: port {self.http.server_port}, GET /state (read only)", flush=True)
        if self.mapping.get("verified") is not True:
            print("URDF zero offsets are unverified; RViz joint motion is an encoder preview.", flush=True)
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.http.shutdown()
        self.http.server_close()
        for thread in self.threads:
            thread.join(timeout=2.0)


def run_viewer(url, urdf, draw_config):
    import rclpy
    from sensor_msgs.msg import JointState
    from so101_control import JOINTS, ArmModel, load_config
    from so101_sim_control import load_joint_limits
    from draw_scene import DrawScene

    config = load_config(draw_config)
    limits = load_joint_limits(urdf, JOINTS)
    model = ArmModel(urdf, JOINTS, config["tool_link"], config["pen_length_m"])
    rclpy.init(args=[])
    node = rclpy.create_node("so101_real_feedback")
    publisher = node.create_publisher(JointState, "joint_states", 10)
    scene = DrawScene(node, model, config)
    last_warning = 0.0
    mapping_notice = False
    try:
        while rclpy.ok():
            started = time.monotonic()
            try:
                with urlopen(url.rstrip("/")+"/state", timeout=0.5) as response:
                    data = json.load(response)
                if not data.get("ok") or data["age_s"] > 1.0:
                    raise RuntimeError("Encoder feedback is stale")
                values = [float(data["urdf_arm_deg"][j.removesuffix(".pos")]) for j in JOINTS[:-1]]
                grip = float(data["raw_joints"]["gripper.pos"])
                if not all(math.isfinite(v) for v in values+[grip]):
                    raise ValueError("Non-finite feedback")
                message = JointState()
                message.header.stamp = node.get_clock().now().to_msg()
                message.name = [joint.removesuffix(".pos") for joint in JOINTS]
                low, high = limits["gripper"]
                message.position = [math.radians(v) for v in values] + [low+max(0.0, min(100.0, grip))/100*(high-low)]
                publisher.publish(message)
                if data.get("drawing", {}).get("cell") is not None:
                    scene.record_feedback([math.radians(v) for v in values], data["drawing"], data["sequence"])
                scene.publish()
                if not data.get("mapping_verified") and not mapping_notice:
                    node.get_logger().warning("Showing real encoders; URDF zero offsets have not been verified.")
                    mapping_notice = True
            except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
                if started-last_warning > 3.0:
                    node.get_logger().warning(f"No fresh physical feedback: {error}")
                    last_warning = started
            rclpy.spin_once(node, timeout_sec=0.0)
            time.sleep(max(0.0, 0.1-(time.monotonic()-started)))
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Show physical encoder feedback in RViz")
    parser.add_argument("--url", default="http://host.docker.internal:5002")
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--draw-config", type=Path, default=Path(__file__).with_name("draw_x_config.json"))
    args = parser.parse_args()
    run_viewer(args.url, args.urdf, args.draw_config)
