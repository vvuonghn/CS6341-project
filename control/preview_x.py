"""Render the SO-101 drawing an X with its gripper frame as the pen tip."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from draw_scene import board_geometry
from so101_control import ArmModel, JOINTS, cell_center, load_config, plan_x, summarize

HERE = Path(__file__).resolve().parent
ARM = "#687989"
INK = "#1747aa"


def projection(points, bounds):
    """Fit a metric plane into a panel with equal scales on both axes."""
    left, top, right, bottom = bounds
    xs, ys = zip(*points)
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    scale = min((right-left) / (xmax-xmin), (bottom-top) / (ymax-ymin))

    def project(point):
        x = (left+right)/2 + (point[0]-(xmin+xmax)/2)*scale
        y = (top+bottom)/2 - (point[1]-(ymin+ymax)/2)*scale
        return round(x), round(y)

    return project


def render(model, config, plan, output):
    poses = []
    for sample in plan:
        links = [(0, 0, 0)]
        for pose in model.link_poses(sample["q"]):
            links.append(tuple(row[3] for row in pose[:3]))
        poses.append(links)

    _, grid = board_geometry(config)
    top = projection([p[:2] for p in grid], (20, 48, 340, 368))
    side_points = [(x, z) for links in poses for x, _, z in links]
    side_grid = [(x, z) for x, _, z in grid]
    side = projection(side_points + side_grid, (390, 65, 695, 350))

    board = Image.new("RGB", (720, 408), "white")
    draw = ImageDraw.Draw(board)
    draw.text((20, 16), f"Board from above   |   Cell {config['target_cell']}", fill="black")
    draw.text((390, 16), "Arm from the side   |   X-Z plane", fill="black")
    for a, b in zip(grid[::2], grid[1::2]):
        draw.line((top(a), top(b)), fill="#adb7c1", width=2)
    draw.line((side(min(side_grid)), side(max(side_grid))), fill="#adb7c1", width=3)

    frames, durations = [], []
    elapsed_ms = 0
    previous_ms = 0
    for i, (links, sample) in enumerate(zip(poses, plan)):
        pen_down = sample["stroke"] is not None
        tip = top(links[-1])
        if pen_down:
            draw.line((top(poses[i-1][-1]), tip), fill=INK, width=3)

        frame = board.copy()
        fg = ImageDraw.Draw(frame)
        arm = [side((x, z)) for x, _, z in links]
        fg.line(arm, fill=ARM, width=4)
        for x, y in arm[:-1]:
            fg.ellipse((x-3, y-3, x+3, y+3), fill=ARM)
        for x, y in (arm[-1], tip):
            fg.ellipse((x-4, y-4, x+4, y+4), fill=INK if pen_down else "#ca6828")
        height = 1000*(links[-1][2]-config["center_m"][2])
        fg.text((20, 384), f"{sample['phase'].capitalize()}    |    Tip height above board {height:.1f} mm", fill="black")
        frames.append(frame.convert("P", palette=Image.Palette.ADAPTIVE))
        if i+1 < len(plan):
            elapsed_ms += plan[i+1]["dt"]*1000
            rounded = round(elapsed_ms/10)*10
            durations.append(rounded-previous_ms)
            previous_ms = rounded
        else:
            durations.append(1500)

    frames[0].save(output, format="GIF", save_all=True, append_images=frames[1:],
                   duration=durations, loop=0, disposal=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", nargs=2, type=int, choices=range(3), metavar=("ROW", "COL"))
    parser.add_argument("--draw-config", type=Path, default=HERE / "draw_x_config.json")
    parser.add_argument("--output", type=Path, default=Path("draw_x.gif"))
    args = parser.parse_args()
    config = load_config(args.draw_config)
    if args.cell is not None:
        config["target_cell"] = args.cell
        config["center_m"] = cell_center(config, args.cell)
    model = ArmModel(HERE / "so101_new_calib.urdf", JOINTS, config["tool_link"], pen_length=0.0)
    plan = plan_x(model, config)
    summarize(model, plan)
    render(model, config, plan, args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
