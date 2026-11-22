#!/usr/bin/env python3
"""Draw nine Xs with the SO-101 gripper tip in a ROS 2 simulation."""

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET

from draw_scene import DrawScene, robot_description_with_pen
from so101_control import (ArmModel, JOINTS, draw_board, joint_action, load_config,
                           plan_board, validate_board_transfers)
from so101_sim_control import PreviewRobot

HERE = Path(__file__).resolve().parent


def launch_rviz(stack, urdf, config):
    folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
    robot = ET.fromstring(robot_description_with_pen(urdf.read_text(), config))
    mount = robot.find("joint[@name='sim_pen_mount']/origin")
    mount.set("xyz", f"0 0 {-config['pen_length_m']}")
    description = folder / "drawing.urdf"
    ET.ElementTree(robot).write(description)
    from ament_index_python.packages import get_package_prefix
    prefix = Path(get_package_prefix("robot_state_publisher"))
    publisher = prefix / "lib/robot_state_publisher/robot_state_publisher"
    for command in ([str(publisher), str(description)], ["rviz2", "-d", str(HERE / "simulation.rviz")]):
        child = subprocess.Popen(command)
        stack.callback(child.wait)
        stack.callback(child.terminate)


def gazebo_service(action, request_type, request):
    reply = subprocess.check_output(
        ["gz", "service", "-s", f"/world/drawing/{action}", "--reqtype", "gz.msgs."+request_type,
         "--reptype", "gz.msgs.Boolean", "--timeout", "5000", "--req", request], text=True)
    if "data: true" not in reply:
        raise RuntimeError(f"Gazebo {action} failed: {reply.strip()}")


def gazebo_ink(cell, stroke, points):
    a, b = points[0], points[-1]
    x, y, z = [(u+v)/2 for u, v in zip(a, b)]
    yaw = math.atan2(b[1]-a[1], b[0]-a[0])
    name = f"board_ink_{cell[0]}_{cell[1]}_{stroke}"
    sdf = f'''<sdf version="1.9"><model name="{name}"><static>true</static>
      <pose>{x} {y} {z+0.0008} 0 0 {yaw}</pose><link name="ink"><visual name="ink">
      <geometry><box><size>{math.dist(a,b)} 0.002 0.0004</size></box></geometry>
      <material><ambient>0.02 0.18 0.9 1</ambient><diffuse>0.02 0.18 0.9 1</diffuse></material>
      </visual></link></model></sdf>'''
    gazebo_service("create", "EntityFactory", "sdf: "+json.dumps(sdf))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--existing-viewers", action="store_true", help="Use the running tip-at-gripper RViz scene")
    parser.add_argument("--gazebo", action="store_true", help="Mirror into a running 'drawing' world with /drawing joint bridges")
    parser.add_argument("--check", action="store_true", help="Check all paths without ROS or a display")
    args = parser.parse_args()
    urdf = HERE / "so101_new_calib.urdf"
    config = load_config(HERE / "draw_x_config.json")
    model = ArmModel(urdf, JOINTS, config["tool_link"], pen_length=0)
    jobs = plan_board(model, config)
    parked = joint_action([1.5, 0, 0, 0, 0])
    validate_board_transfers(model, config, jobs, parked)
    print("Validated all nine Xs and pen-up transfers.", flush=True)
    if args.check:
        return

    import rclpy
    os.environ.setdefault("ROS_DOMAIN_ID", "71")
    with ExitStack() as stack:
        if not args.existing_viewers:
            launch_rviz(stack, urdf, config)
        robot = PreviewRobot(urdf, JOINTS)
        stack.callback(robot.disconnect)
        robot.state.update(parked)
        scene = DrawScene(robot.node, model, config)
        pubs = []
        if args.gazebo:
            from std_msgs.msg import Float64
            listing = subprocess.check_output(["gz", "model", "--list"], text=True)
            models = {line.strip()[2:] for line in listing.splitlines() if line.strip().startswith("- ")}
            for job in jobs:
                for stroke in (0, 1):
                    name = f"board_ink_{job['cell'][0]}_{job['cell'][1]}_{stroke}"
                    if name in models:
                        gazebo_service("remove", "Entity", f'name: "{name}" type: MODEL')
            for key in JOINTS:
                pubs.append(robot.node.create_publisher(Float64, "/drawing/"+key.removesuffix(".pos"), 1))

        def publish():
            for publisher, angle in zip(pubs, robot.joint_positions()):
                publisher.publish(Float64(data=angle))

        def record(previous, current):
            scene.record_sample(previous, current)
            stroke = previous["stroke"]
            if args.gazebo and stroke is not None and stroke != current["stroke"]:
                gazebo_ink(scene.config["target_cell"], stroke, scene.strokes[scene.stroke_offset+stroke])

        robot.on_publish = publish
        # Clear just this board's ink IDs in viewers left open from an earlier run.
        from visualization_msgs.msg import Marker, MarkerArray
        clear_ink = MarkerArray(markers=[
            Marker(ns="ink", id=i, action=Marker.DELETE) for i in range(1, 2*len(jobs)+1)
        ])
        for _ in range(15):
            scene.publisher.publish(clear_ink)
            robot.publish()
            time.sleep(0.1)
        draw_board(robot, jobs, on_cell=scene.begin_cell, on_sample=record)
        print("Holding the completed board. Press Ctrl+C to exit.", flush=True)
        while rclpy.ok():
            robot.publish()
            scene.publish()
            time.sleep(0.5)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
