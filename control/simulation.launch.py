"""Run only a model publisher, joint preview, and RViz in an isolated ROS domain."""

import os
import sys
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    here = Path(__file__).resolve().parent
    # ros2 launch loads this file by path; make local helpers importable.
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    from so101_control import load_config
    from draw_scene import robot_description_with_pen
    share = Path(get_package_share_directory("so101_description"))
    urdf = share / "urdf" / "so101_new_calib.urdf"
    declarations = [
        DeclareLaunchArgument("source", default_value="sim", choices=["sim", "real"]),
        DeclareLaunchArgument("real_url", default_value="http://host.docker.internal:5002"),
        DeclareLaunchArgument("task", default_value="draw-x"),
        DeclareLaunchArgument("draw_config", default_value=str(here / "draw_x_config.json")),
        DeclareLaunchArgument("duration", default_value="2.0"),
    ]

    def launch_nodes(context):
        config = load_config(LaunchConfiguration("draw_config").perform(context))
        description = robot_description_with_pen(urdf.read_text(), config)
        if LaunchConfiguration("source").perform(context) == "real":
            command = [
                sys.executable, "-u", str(here / "so101_real_robot.py"),
                "--url", LaunchConfiguration("real_url"),
                "--urdf", str(urdf), "--draw-config", LaunchConfiguration("draw_config"),
            ]
        else:
            command = [
                sys.executable, "-u", str(here / "so101_control.py"), "--sim",
                "--task", LaunchConfiguration("task"), "--draw-config", LaunchConfiguration("draw_config"),
                "--urdf", str(urdf), "--duration", LaunchConfiguration("duration"),
            ]
        return [
            Node(
                package="robot_state_publisher", executable="robot_state_publisher",
                parameters=[{"robot_description": ParameterValue(description, value_type=str)}], output="screen",
            ),
            Node(
                package="rviz2", executable="rviz2",
                arguments=["-d", str(here / "simulation.rviz")],
                additional_env={"LIBGL_ALWAYS_SOFTWARE": os.environ.get("LIBGL_ALWAYS_SOFTWARE", "1")},
                output="screen",
            ),
            ExecuteProcess(
                cmd=command,
                output="screen",
            ),
        ]

    return LaunchDescription(declarations + [OpaqueFunction(function=launch_nodes)])
