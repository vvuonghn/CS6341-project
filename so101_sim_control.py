"""ROS adapter with ideal joint feedback for the drawing simulation."""

import math
import xml.etree.ElementTree as ET


def load_joint_limits(path, joints):
    root = ET.parse(path).getroot()
    limits = {}
    for joint in root.findall("joint"):
        limit = joint.find("limit")
        if limit is not None:
            limits[joint.attrib["name"]] = (
                float(limit.attrib["lower"]), float(limit.attrib["upper"])
            )
    for name in joints:
        joint = name.removesuffix(".pos")
        if joint not in limits:
            raise ValueError(f"Missing joint limits in URDF: {joint}")
    return limits


class PreviewRobot:
    """Robot interface backed by joint-state messages, with no motor connection."""

    def __init__(self, path, joints):
        import rclpy
        from sensor_msgs.msg import JointState

        self._limits = load_joint_limits(path, joints)
        rclpy.init(args=[])
        self._rclpy = rclpy
        self._message_type = JointState
        self._joints = joints
        self.node = rclpy.create_node("so101_sim_control")
        self._publisher = self.node.create_publisher(JointState, "joint_states", 10)
        self.state = dict.fromkeys(self._joints, 0.0)
        self.on_publish = None

    def joint_positions(self):
        """Current positions in URDF joint order and radians."""
        lower, upper = self._limits["gripper"]
        gripper = lower + self.state["gripper.pos"] / 100 * (upper - lower)
        return [math.radians(self.state[name]) for name in self._joints[:-1]] + [gripper]

    def publish(self):
        msg = self._message_type()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.name = [name.removesuffix(".pos") for name in self._joints]
        msg.position = self.joint_positions()
        self._publisher.publish(msg)
        if self.on_publish is not None:
            self.on_publish()

    def get_observation(self):
        self.publish()
        return self.state.copy()

    def disconnect(self):
        self.node.destroy_node()
        self._rclpy.try_shutdown()

    def send_action(self, action):
        self.state.update(action)
        self.publish()
        return action.copy()
