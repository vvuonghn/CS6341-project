# YOLO26 cell classifier

A small model that looks at **one cell** of the tic-tac-toe paper and says what is in it.

| Class | Meaning |
| --- | --- |
| `0` | empty |
| `1` | O |
| `2` | X |

Run every command from the project root, with the `lerobot` Python environment:

```bash
cd /Users/vuonghn/data/ros2_ws/CS6341-project
python -m pip install -r yolo26/requirements.txt   # once
```

---

## I. Training mode

### 1. Capture frames

```bash
python yolo26/capture_video.py --camera 0
```

- Saves every frame to `yolo26/frame/<time>/`. This folder is one **session**.
- Keep the camera, the paper and the X/O marks still during one session.
- `Space` pause / resume, `Q` or `Esc` stop.
- Move the paper or change a mark? Start a new session.
- Delete the first ~15 frames of a session (they are often too bright).

### 2. Crop

```bash
python yolo26/crop.py yolo26/frame/<session>
```

Click the **12 points** on the border of the grid, starting at the top-left corner, clockwise:

```text
 1 →  2 →  3 → 4
 ↑              ↓
12              5
 ↑              ↓
11              6
 ↑              ↓
10 ←  9 ←  8 ← 7
```

- Points 2, 3, 5, 6, 8, 9, 11, 12 are where the inner grid lines meet the border.
- `Enter` confirm, `U` undo, `R` reset, `Q` quit.
- Result: `yolo26/crop/<session>/1..9/` (one folder per cell position) and `grid.json`.

```text
1 2 3
4 5 6
7 8 9
```

### 3. Label

Open `yolo26/data/gt.json` and give all 9 cells of each session a class (`0`, `1` or `2`):

```json
{
  "<session>": {
    "1": 2, "2": 0, "3": 1,
    "4": 0, "5": 2, "6": 0,
    "7": 0, "8": 1, "9": 0
  }
}
```

- The key must match the session folder name.
- One label set is used for every frame of the session.
- Tip: put X, O and empty in **different cells** in different sessions, so every class appears in every cell.

### 4. Sample and build the dataset

```bash
python yolo26/build_dataset.py --frames-per-sample 15 --seed 42
```

- Picks 15 random frames per session in `gt.json` and takes all 9 cells of each.
- Output: `yolo26/dataset/cls/{0,1,2}/` and `manifest.json`.
- It will not write into a folder that already has data. Use a new one:

```bash
python yolo26/build_dataset.py --output-dir yolo26/dataset_v2
```

### 5. Train

```bash
python yolo26/train.py --data yolo26/dataset --device mps --epochs 50 --batch 8
```

- Starts from the pretrained `yolo26m-cls.pt` (downloaded on first run).
- Splits 80% train / 20% val and balances the classes for you.
- `--device`: `mps` Apple GPU, `0` CUDA, `cpu`.
- Result: `yolo26/runs/cell_cls_seed42_<time>/train/weights/best.pt`.
- Each run gets its own folder. Old runs are never overwritten.

### 6. Train again: load the old model, new data + old data

1. Capture, crop and label the new sessions (steps 1 to 3). Keep the **old sessions** in `gt.json` and in `frame/` and `crop/`. They are used again automatically.
2. Build a new dataset from all sessions:

```bash
python yolo26/build_dataset.py --output-dir yolo26/dataset_v2
```

3. Train, starting from your previous `best.pt`:

```bash
python yolo26/train.py \
  --data yolo26/dataset_v2 \
  --model yolo26/runs/<old_run>/train/weights/best.pt \
  --device mps --epochs 30 --batch 8
```

### 7. Run inference on each sample

```bash
python yolo26/inference_sample.py
```

- Uses the newest `best.pt` in `yolo26/runs/`. Add `--weights <path>` to choose another.
- Goes through every session in `yolo26/frame/` and reads frame `000015.jpg` (`--frame 30` for `000030.jpg`).
- For each session: click the 12 points, press `Enter`, see the class and confidence of all 9 cells.
- If the session has labels in `gt.json`, wrong cells are shown in red.
- `N` next, `R` click again, `Q` quit.
- Pictures are saved in `yolo26/outputs/inference_samples/`.

Good accuracy here is not proof. The frames come from the same sessions as the training data.
Test on a **new** session to see the real quality.

---

## II. Calibration

Calibration tells the game where the 9 cells are in the camera picture.
Do it **once**, with the paper and the camera in their final place. Do it again if either one moves.

```bash
python yolo26/gradio_app.py --camera 0
```

Open `http://127.0.0.1:7861`, then:

1. The page shows the live camera. Press **Capture frame (freeze)** when the paper is in view (**Live again** goes back to live).
2. Click the same **12 points** as in step 2 above (top-left corner, clockwise). The text above the picture tells you which point is next.
3. Check that the green cells fit the grid. Use **Undo** or **Reset** to fix mistakes.
4. Press **Confirm**.

The result is saved in `yolo26/calibration.json`. Next time press **Use saved calibration**.

- `--rotate 180` is the default. It turns the picture the same way as the robot game, so the cells read 1 to 9 like on the paper. Use `--rotate 0` for the raw picture.
- Only one program can use the camera. Close this page (`Ctrl+C`) before you start the robot game.
