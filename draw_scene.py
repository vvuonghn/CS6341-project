"""Simulation visuals only: RViz ink/labels and URDF pen/board geometry.

The controller loads this module only for simulation. ROS messages are imported
only when a DrawScene is created or published.
"""

import math
import xml.etree.ElementTree as ET

from so101_control import cell_center


def board_geometry(config):
    """3x3 board: row 0 is +Y, column 0 is -X; [1,1] is the centre."""
    x, y, z = config["board_center_m"]
    cell = config["board_cell_size_m"]
    half = 1.5 * cell
    cells = [
        {"id": row*3+col+1, "row": row, "column": col,
         "center_m": cell_center(config, [row, col])}
        for row in range(3) for col in range(3)
    ]
    grid = []
    for i in range(4):
        offset = -half+i*cell
        grid.extend([(x+offset, y-half, z), (x+offset, y+half, z),
                     (x-half, y+offset, z), (x+half, y+offset, z)])
    return cells, grid


def robot_description_with_pen(urdf_text, config):
    """Attach pen/TCP and a white 3x3 board directly to the displayed URDF."""
    root = ET.fromstring(urdf_text)
    tool = config["tool_link"]
    links = {node.attrib["name"] for node in root.findall("link")}
    if tool not in links:
        raise ValueError(f"Pen attachment link not in URDF: {tool}")
    if {"sim_pen_link", "sim_pen_tip_link"} & links:
        raise ValueError("URDF already contains simulation pen links")
    length = config["pen_length_m"]
    pen = ET.SubElement(root, "link", name="sim_pen_link")
    for name, radius, size, offset, color in [
        ("barrel", 0.0035, length*0.8, length*0.4, "1 0.35 0.05 1"),
        ("nib", 0.001, length*0.2, length*0.9, "0.05 0.05 0.05 1"),
        ("holder", 0.006, length*0.15, length*0.075, "0.25 0.25 0.3 1"),
    ]:
        if size == 0:
            continue
        visual = ET.SubElement(pen, "visual", name=name)
        ET.SubElement(visual, "origin", xyz=f"0 0 {offset}", rpy="0 0 0")
        geometry = ET.SubElement(visual, "geometry")
        ET.SubElement(geometry, "cylinder", radius=str(radius), length=str(size))
        material = ET.SubElement(visual, "material", name=f"sim_pen_{name}")
        ET.SubElement(material, "color", rgba=color)
    joint = ET.SubElement(root, "joint", name="sim_pen_mount", type="fixed")
    ET.SubElement(joint, "parent", link=tool)
    ET.SubElement(joint, "child", link="sim_pen_link")
    ET.SubElement(joint, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(root, "link", name="sim_pen_tip_link")
    joint = ET.SubElement(root, "joint", name="sim_pen_tip_joint", type="fixed")
    ET.SubElement(joint, "parent", link="sim_pen_link")
    ET.SubElement(joint, "child", link="sim_pen_tip_link")
    ET.SubElement(joint, "origin", xyz=f"0 0 {length}", rpy="0 0 0")
    # Keep the board in RobotModel so it is visible before any drawing node
    # publishes markers, and even when the MarkerArray display is disabled.
    board = ET.SubElement(root, "link", name="sim_board_link")

    def box(name, xyz, size, rgba):
        visual = ET.SubElement(board, "visual", name=name)
        ET.SubElement(visual, "origin", xyz=" ".join(map(str, xyz)), rpy="0 0 0")
        geometry = ET.SubElement(visual, "geometry")
        ET.SubElement(geometry, "box", size=" ".join(map(str, size)))
        material = ET.SubElement(visual, "material", name=f"sim_board_{name}")
        ET.SubElement(material, "color", rgba=rgba)

    cell = config["board_cell_size_m"]
    width = cell * 3
    box("white_surface", (0, 0, -0.002), (width, width, 0.004), "1 1 1 1")
    for i in range(4):
        offset = -width/2+i*cell
        box(f"vertical_{i}", (offset, 0, 0.00025), (0.0015, width, 0.0005), "0 0 0 1")
        box(f"horizontal_{i}", (0, offset, 0.00025), (width, 0.0015, 0.0005), "0 0 0 1")
    joint = ET.SubElement(root, "joint", name="sim_board_fixed_joint", type="fixed")
    ET.SubElement(joint, "parent", link="base_link")
    ET.SubElement(joint, "child", link="sim_board_link")
    ET.SubElement(joint, "origin", xyz=" ".join(map(str, config["board_center_m"])), rpy="0 0 0")
    return ET.tostring(root, encoding="unicode")


class DrawScene:
    def __init__(self, node, model, config):
        from visualization_msgs.msg import MarkerArray
        self.node, self.model, self.config = node, model, dict(config)
        self.strokes = []
        self.stroke_offset = 0
        self.feedback_offsets = {}
        self.feedback_sequence = None
        self.publisher = node.create_publisher(MarkerArray, "drawing_markers", 1)
        self.begin_cell(config.get("target_cell"))

    def begin_cell(self, cell):
        """Select the next cell while retaining ink from all completed cells."""
        if cell is not None:
            self.config["target_cell"] = list(cell)
            self.config["center_m"] = list(cell_center(self.config, cell))
        if self.strokes and not any(self.strokes[-2:]):
            self.stroke_offset = len(self.strokes)-2
        else:
            self.stroke_offset = len(self.strokes)
            self.strokes.extend([[], []])
        self.publish()

    def record_sample(self, previous, sample):
        """Add ink for executed pen-down samples; never connect pen-up transfers."""
        if sample["stroke"] is not None:
            stroke = self.strokes[self.stroke_offset+sample["stroke"]]
            if not stroke:
                stroke.append(tuple(row[3] for row in self.model.fk(previous["q"])[:3]))
            stroke.append(tuple(row[3] for row in self.model.fk(sample["q"])[:3]))
        self.publish()

    def record_feedback(self, joint_angles, drawing, sequence):
        """Trace measured physical FK only near the selected board cell."""
        if sequence == self.feedback_sequence:
            return
        self.feedback_sequence = sequence
        cell = tuple(drawing["cell"])
        if cell not in self.feedback_offsets:
            self.begin_cell(cell)
            self.feedback_offsets[cell] = self.stroke_offset
        self.config["target_cell"] = list(cell)
        self.config["center_m"] = list(cell_center(self.config, cell))
        stroke = drawing.get("stroke")
        if stroke not in (0, 1):
            return
        point = tuple(row[3] for row in self.model.fk(joint_angles)[:3])
        cx, cy, cz = self.config["center_m"]
        half = self.config["board_cell_size_m"]/2
        if abs(point[0]-cx) <= half and abs(point[1]-cy) <= half and abs(point[2]-cz) <= 0.003:
            self.strokes[self.feedback_offsets[cell]+stroke].append(point)

    def publish(self):
        from geometry_msgs.msg import Point
        from visualization_msgs.msg import Marker, MarkerArray
        markers = []

        def marker(idx, kind, color):
            m = Marker()
            m.header.frame_id = "base_link"
            m.header.stamp = self.node.get_clock().now().to_msg()
            m.ns, m.id, m.type = "draw_x", idx, kind
            m.pose.orientation.w = 1.0
            m.color.r, m.color.g, m.color.b, m.color.a = color
            markers.append(m)
            return m

        cell_size = self.config["board_cell_size_m"]
        for i, stroke in enumerate(self.strokes):
            line = marker(i+1, Marker.TRIANGLE_LIST, (0.05, 0.25, 1.0, 1.0))
            # Separate namespace prevents ink IDs overlapping labels/highlight.
            line.ns = "ink"
            if len(stroke) < 2:
                line.action = Marker.DELETE
            # Give ink a fixed width in the board plane for every camera angle.
            line.scale.x = line.scale.y = line.scale.z = 1.0
            for a, b in zip(stroke, stroke[1:]):
                dx, dy = b[0] - a[0], b[1] - a[1]
                length = math.hypot(dx, dy)
                if length < 1e-9:
                    continue
                nx, ny = -dy * 0.00075 / length, dx * 0.00075 / length
                corners = [
                    Point(x=p[0]+side*nx, y=p[1]+side*ny, z=p[2]+0.001)
                    for p, side in ((a, -1), (b, -1), (b, 1), (a, 1))
                ]
                line.points.extend(corners[j] for j in (0, 1, 2, 0, 2, 3))
        cells, _ = board_geometry(self.config)
        if "target_cell" in self.config:
            cx, cy, cz = self.config["center_m"]
            selected = marker(11, Marker.CUBE, (0.25, 0.85, 0.35, 0.12))
            selected.pose.position = Point(x=cx, y=cy, z=cz+0.00015)
            selected.scale.x = selected.scale.y = cell_size*0.96
            selected.scale.z = 0.0002
        for cell in cells:
            cx, cy, cz = cell["center_m"]
            label = marker(20+cell["id"], Marker.TEXT_VIEW_FACING, (0.3, 0.3, 0.35, 1.0))
            label.text = f"[{cell['row']},{cell['column']}]"
            label.scale.z = 0.0055
            label.pose.position = Point(x=cx-cell_size*0.20, y=cy+cell_size*0.35, z=cz+0.004)
        self.publisher.publish(MarkerArray(markers=markers))
