"""Unit tests for the ROS 2 board state publisher helpers and message mapping."""

from dataclasses import dataclass, field

from board_state_publisher import (
    SEARCHING_STATE,
    BoardStateFields,
    build_board_state_fields,
    generate_synthetic_frame,
    parse_args,
    populate_board_state_msg,
    searching_state_fields,
)
import numpy as np
from simple_board_detector import PipelineStages, SimpleBoardDetector


@dataclass
class _DummyStamp:
    sec: int = 0
    nanosec: int = 0


@dataclass
class _DummyHeader:
    stamp: _DummyStamp = field(default_factory=_DummyStamp)
    frame_id: str = ""


@dataclass
class _DummyBoardStateMsg:
    header: _DummyHeader = field(default_factory=_DummyHeader)
    board_detected: bool = False
    is_searching: bool = True
    current_state: str = ""
    observed_state: str = ""


def _empty_stages(observed: str, current: str) -> PipelineStages:
    blank = np.zeros((10, 10, 3), dtype=np.uint8)
    return PipelineStages(
        raw=blank,
        blurred_gray=blank[:, :, 0],
        edges_dilated=blank[:, :, 0],
        adaptive_thresh=blank[:, :, 0],
        roi_with_margins=blank,
        final_annotated=blank,
        state_str=current,
        observed_state=observed,
        current_state=current,
    )


def test_searching_state_fields() -> None:
    fields = searching_state_fields()
    assert fields.board_detected is False
    assert fields.is_searching is True
    assert fields.current_state == SEARCHING_STATE
    assert fields.observed_state == SEARCHING_STATE


def test_build_fields_during_occlusion_grace_period() -> None:
    stages = _empty_stages(observed=SEARCHING_STATE, current="X...O...X")
    fields = build_board_state_fields(board=None, stages=stages)
    assert fields.board_detected is False
    assert fields.is_searching is False
    assert fields.observed_state == SEARCHING_STATE
    assert fields.current_state == "X...O...X"


def test_build_fields_when_board_lost() -> None:
    stages = _empty_stages(observed=SEARCHING_STATE, current=SEARCHING_STATE)
    fields = build_board_state_fields(board=None, stages=stages)
    assert fields.board_detected is False
    assert fields.is_searching is True
    assert fields.observed_state == SEARCHING_STATE
    assert fields.current_state == SEARCHING_STATE


def test_synthetic_frame_to_board_state_fields() -> None:
    frame, next_angle = generate_synthetic_frame(frame_count=1, synthetic_angle=10)
    assert frame.shape == (480, 640, 3)
    assert next_angle == 12

    detector = SimpleBoardDetector()
    board, stages = detector.detect_with_stages(frame)
    fields = build_board_state_fields(board, stages)
    assert fields == BoardStateFields(
        board_detected=True,
        is_searching=False,
        current_state="X...O...X",
        observed_state="X...O...X",
    )


def test_populate_board_state_msg() -> None:
    fields = BoardStateFields(
        board_detected=True,
        is_searching=False,
        current_state="X...O...X",
        observed_state="X...O...X",
    )
    stamp = _DummyStamp(sec=12, nanosec=345)
    msg = populate_board_state_msg(
        _DummyBoardStateMsg(),
        fields,
        stamp=stamp,
        frame_id="overhead_cam",
    )
    assert msg.header.stamp == stamp
    assert msg.header.frame_id == "overhead_cam"
    assert msg.board_detected is True
    assert msg.is_searching is False
    assert msg.current_state == "X...O...X"
    assert msg.observed_state == "X...O...X"


def test_parse_args_defaults() -> None:
    args, ros_args = parse_args([])
    assert args.camera == "0"
    assert args.image_topic is None
    assert args.topic == "/tictactoe/board_state"
    assert args.rate == 15.0
    assert args.synthetic is False
    assert ros_args == []
