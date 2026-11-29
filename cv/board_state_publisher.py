#!/usr/bin/env python3
"""ROS 2 node publishing Tic-Tac-Toe board state to /tictactoe/board_state."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import threading
import time


def _configure_container_python_paths() -> None:
    """Prioritize system apt OpenCV/cv_bridge-compatible NumPy 1.x outside virtualenvs."""
    cv_dir = str(Path(__file__).resolve().parent)
    if cv_dir not in sys.path:
        sys.path.insert(0, cv_dir)

    if sys.prefix != sys.base_prefix:
        return

    dist_pkg = Path("/usr/lib/python3/dist-packages")
    if not (dist_pkg / "numpy").exists() or not any(dist_pkg.glob("cv2*.so")):
        return

    dist_str = str(dist_pkg)
    if dist_str in sys.path:
        sys.path.remove(dist_str)

    insert_idx = 0
    for idx, entry in enumerate(sys.path):
        if entry.startswith("/usr/local/"):
            insert_idx = idx
            break
        insert_idx = idx + 1
    sys.path.insert(insert_idx, dist_str)


_configure_container_python_paths()

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from simple_board_detector import (  # noqa: E402
    DetectedBoard,
    PipelineStages,
    SimpleBoardDetector,
    open_capture_device,
)

SEARCHING_STATE = "Searching..."


@dataclass(frozen=True, slots=True)
class BoardStateFields:
    """Pure-Python representation of tictactoe_msgs/msg/BoardState fields."""

    board_detected: bool
    is_searching: bool
    current_state: str
    observed_state: str


def searching_state_fields() -> BoardStateFields:
    """Returns fields representing an undetected/searching board state."""
    return BoardStateFields(
        board_detected=False,
        is_searching=True,
        current_state=SEARCHING_STATE,
        observed_state=SEARCHING_STATE,
    )


def build_board_state_fields(
    board: DetectedBoard | None, stages: PipelineStages
) -> BoardStateFields:
    """Builds BoardState fields from a SimpleBoardDetector frame result."""
    current_state = stages.current_state or SEARCHING_STATE
    observed_state = stages.observed_state or SEARCHING_STATE
    return BoardStateFields(
        board_detected=board is not None,
        is_searching=current_state == SEARCHING_STATE,
        current_state=current_state,
        observed_state=observed_state,
    )


def populate_board_state_msg(
    msg,
    fields: BoardStateFields,
    *,
    stamp=None,
    frame_id: str = "camera_frame",
):
    """Populates a tictactoe_msgs/msg/BoardState (or compatible) message instance."""
    if stamp is not None:
        msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.board_detected = fields.board_detected
    msg.is_searching = fields.is_searching
    msg.current_state = fields.current_state
    msg.observed_state = fields.observed_state
    return msg


def generate_synthetic_frame(
    frame_count: int, synthetic_angle: int
) -> tuple[np.ndarray, int]:
    """Generates an animated tilted synthetic Tic-Tac-Toe board frame for hardware-free testing."""
    frame = np.ones((480, 640, 3), dtype=np.uint8) * 240
    center_x = int(320 + 35 * np.sin(np.radians(synthetic_angle)))
    next_angle = (synthetic_angle + 2) % 360

    rotation = cv2.getRotationMatrix2D((center_x, 240), 12, 1.0)
    canvas = np.zeros((480, 640), dtype=np.uint8)
    cv2.rectangle(canvas, (center_x - 130, 110), (center_x + 130, 370), 255, -1)
    cv2.line(canvas, (center_x - 45, 120), (center_x - 45, 360), 0, 4)
    cv2.line(canvas, (center_x + 45, 120), (center_x + 45, 360), 0, 4)
    cv2.line(canvas, (center_x - 120, 195), (center_x + 120, 195), 0, 4)
    cv2.line(canvas, (center_x - 120, 285), (center_x + 120, 285), 0, 4)

    # X in top-left (0, 0)
    cv2.line(canvas, (center_x - 100, 140), (center_x - 60, 180), 0, 4)
    cv2.line(canvas, (center_x - 60, 140), (center_x - 100, 180), 0, 4)

    # O in center (1, 1) with simulated transient 1-frame drop every 35 frames
    if frame_count % 35 != 0:
        cv2.circle(canvas, (center_x, 240), 22, 0, 4)

    # X in bottom-right (2, 2)
    cv2.line(canvas, (center_x + 60, 305), (center_x + 100, 345), 0, 4)
    cv2.line(canvas, (center_x + 100, 305), (center_x + 60, 345), 0, 4)

    rotated = cv2.warpAffine(canvas, rotation, (640, 480))
    frame[rotated == 0] = (30, 30, 30)
    return frame, next_angle


def create_board_state_node(
    camera_source: int | str = 0,
    topic: str = "/tictactoe/board_state",
    publish_rate_hz: float = 15.0,
    node_name: str = "board_state_publisher",
    image_topic: str | None = None,
    frame_id: str = "camera_frame",
    use_synthetic: bool = False,
    image_timeout_s: float = 2.0,
):
    """Creates the ROS 2 node publishing tictactoe_msgs/msg/BoardState."""
    import rclpy
    from rclpy.exceptions import InvalidHandle
    from rclpy.node import Node
    from rclpy.qos import (
        DurabilityPolicy,
        HistoryPolicy,
        QoSProfile,
        ReliabilityPolicy,
        qos_profile_sensor_data,
    )
    from tictactoe_msgs.msg import BoardState

    try:
        from rclpy._rclpy_pybind11 import RCLError
    except ImportError:  # pragma: no cover
        RCLError = RuntimeError  # type: ignore[assignment]

    class BoardStatePublisherNode(Node):
        """Wraps SimpleBoardDetector and publishes BoardState messages to ROS 2."""

        def __init__(self) -> None:
            super().__init__(node_name)
            self.detector = SimpleBoardDetector()
            self.topic = topic if topic.startswith("/") else f"/{topic}"
            self.image_topic = image_topic
            self.frame_id = frame_id
            self.publish_rate_hz = max(0.5, float(publish_rate_hz))
            self.image_timeout_s = max(0.1, float(image_timeout_s))

            state_qos = QoSProfile(
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
                history=HistoryPolicy.KEEP_LAST,
                depth=10,
            )
            self.publisher_ = self.create_publisher(BoardState, self.topic, state_qos)

            self.cap: cv2.VideoCapture | None = None
            self._use_synthetic = bool(use_synthetic)
            self.synthetic_angle = 0
            self.frame_count = 0

            self._frame_lock = threading.Lock()
            self._bridge = None
            self._latest_ros_frame: np.ndarray | None = None
            self._latest_ros_header = None
            self._latest_frame_seq = 0
            self._last_processed_seq = 0
            self._last_ros_frame_time: float | None = None

            if self.image_topic:
                self._use_synthetic = False
                from cv_bridge import CvBridge
                from sensor_msgs.msg import Image

                self._bridge = CvBridge()
                self.image_sub = self.create_subscription(
                    Image,
                    self.image_topic,
                    self._on_image_msg,
                    qos_profile_sensor_data,
                )
                source_desc = f"ROS image topic '{self.image_topic}'"
            elif self._use_synthetic:
                source_desc = "synthetic test board (--synthetic)"
            else:
                self.cap, opened = open_capture_device(camera_source)
                if opened:
                    source_desc = f"camera/video '{camera_source}'"
                else:
                    self.get_logger().error(
                        f"Camera source '{camera_source}' could not be opened "
                        "(no /dev/video* device passed into container?). "
                        "Publishing Searching state (pass --synthetic to test with synthetic frames, "
                        "or --image-topic to subscribe to a ROS 2 Image topic)."
                    )
                    source_desc = f"unavailable camera '{camera_source}'"

            self.get_logger().info(
                f"Publishing tictactoe_msgs/msg/BoardState on '{self.topic}' "
                f"at {self.publish_rate_hz:.1f} Hz ({source_desc})."
            )

            self._last_logged_status: tuple[bool, bool, str, str] | None = None
            self._timer = self.create_timer(1.0 / self.publish_rate_hz, self._on_timer)

        def _on_image_msg(self, msg) -> None:
            if self._bridge is None:
                return
            frame = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            with self._frame_lock:
                self._latest_ros_frame = frame
                self._latest_ros_header = msg.header
                self._latest_frame_seq += 1
                self._last_ros_frame_time = time.monotonic()

        def _acquire_frame(self) -> tuple[np.ndarray | None, object | None, bool]:
            if self.image_topic:
                with self._frame_lock:
                    if self._latest_ros_frame is None or self._last_ros_frame_time is None:
                        return None, None, True
                    stale = (time.monotonic() - self._last_ros_frame_time) > self.image_timeout_s
                    if self._latest_frame_seq == self._last_processed_seq:
                        return None, None, stale
                    self._last_processed_seq = self._latest_frame_seq
                    return self._latest_ros_frame.copy(), self._latest_ros_header, False

            if self.cap is not None and self.cap.isOpened():
                ret, frame = self.cap.read()
                if not ret:
                    return None, None, True
                return frame, None, False

            if self._use_synthetic:
                self.frame_count += 1
                frame, self.synthetic_angle = generate_synthetic_frame(
                    self.frame_count, self.synthetic_angle
                )
                return frame, None, False

            return None, None, True

        def _on_timer(self) -> None:
            if not rclpy.ok():
                return

            frame, img_header, should_signal_searching = self._acquire_frame()
            if frame is None:
                if should_signal_searching:
                    self.detector.state_filter.reset()
                    self._publish_fields(searching_state_fields())
                return

            board, stages = self.detector.detect_with_stages(frame)
            fields = build_board_state_fields(board, stages)
            self._publish_fields(fields, img_header=img_header)

        def _publish_fields(
            self, fields: BoardStateFields, img_header=None
        ) -> bool:
            if not rclpy.ok():
                return False

            stamp = self.get_clock().now().to_msg()
            frame_id = self.frame_id
            if img_header is not None:
                if img_header.stamp.sec != 0 or img_header.stamp.nanosec != 0:
                    stamp = img_header.stamp
                if img_header.frame_id:
                    frame_id = img_header.frame_id

            msg = populate_board_state_msg(
                BoardState(),
                fields,
                stamp=stamp,
                frame_id=frame_id,
            )
            try:
                self.publisher_.publish(msg)
            except (RCLError, InvalidHandle):
                return False

            status = (
                fields.board_detected,
                fields.is_searching,
                fields.observed_state,
                fields.current_state,
            )
            if status != self._last_logged_status:
                self._last_logged_status = status
                self.get_logger().info(
                    f"detected={fields.board_detected} searching={fields.is_searching} | "
                    f"Observed: {fields.observed_state} | Current: {fields.current_state}"
                )
            return True

        def close(self) -> None:
            if self.cap is not None and self.cap.isOpened():
                self.cap.release()

    return BoardStatePublisherNode()


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    """Parses CLI flags while leaving ROS 2 remap/node args intact."""
    parser = argparse.ArgumentParser(
        description="Publish Tic-Tac-Toe board state as tictactoe_msgs/msg/BoardState."
    )
    parser.add_argument(
        "--camera",
        "-c",
        default="0",
        help="Camera index (0, 1, 2), device node (/dev/video0), or video path (default: 0).",
    )
    parser.add_argument(
        "--image-topic",
        default=None,
        help="Optional ROS 2 sensor_msgs/Image topic to subscribe to instead of OpenCV capture.",
    )
    parser.add_argument(
        "--topic",
        default="/tictactoe/board_state",
        help="ROS 2 output topic name (default: /tictactoe/board_state).",
    )
    parser.add_argument(
        "--rate",
        type=float,
        default=15.0,
        help="Timer polling/publishing rate in Hz (default: 15.0).",
    )
    parser.add_argument(
        "--node-name",
        default="board_state_publisher",
        help="ROS 2 node name (default: board_state_publisher).",
    )
    parser.add_argument(
        "--frame-id",
        default="camera_frame",
        help="Header frame_id when capturing directly via OpenCV (default: camera_frame).",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate synthetic test board frames instead of opening a camera.",
    )
    return parser.parse_known_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Initializes ROS 2 and spins the Tic-Tac-Toe board state publisher node."""
    args, ros_args = parse_args(argv)
    camera_source: int | str = int(args.camera) if args.camera.isdigit() else args.camera

    import rclpy
    from rclpy.executors import ExternalShutdownException

    rclpy.init(args=ros_args)
    node = create_board_state_node(
        camera_source=camera_source,
        topic=args.topic,
        publish_rate_hz=args.rate,
        node_name=args.node_name,
        image_topic=args.image_topic,
        frame_id=args.frame_id,
        use_synthetic=args.synthetic,
    )
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
