# Piece detection (Mahmoud)

YOLOv8m detector for the 12 piece classes in `configs/classes.json`, trained on Amr's
`yolo_pieces` dataset (official by-game split from `data/split.json`, images resized to 1280 px).

| File | Purpose |
|---|---|
| `train_pieces_colab.ipynb` | Run everything in Colab (GPU): data, training, detections, report |
| `train_pieces.py` | Training + evaluation on val and test; writes `report.md` / `report.json` |
| `detect_pieces.py` | Writes the shared detections file, optional `--tta` |

Training settings: `yolov8m.pt`, image size 1024 (1280 to try next), AdamW lr 0.001, cosine LR,
early stopping after 20 epochs without progress, seed 0. Augmentation: HSV, rotation ±5°,
scale ±30%, translate 10%, mosaic (off for the last 10 epochs). **Horizontal and vertical
flips are off**, because a mirrored board is a different position.

Checkpoints are written to `ChessVision/Piece detection/runs/<name>` on Drive, so training
resumes after a Colab disconnect. The best weights are copied to
`ChessVision/Piece detection/weights/<name>_best.pt`.

## Detections file

```json
{"G000_IMG000.jpg": {"image_size": [1280, 1280],
                     "detections": [{"box": [x1, y1, x2, y2], "box_norm": [...],
                                     "class": 7, "class_name": "black_rook", "conf": 0.93}]}}
```

Boxes are in pixels of the 1280 px images, the same coordinates as Mina's `test_corners.json`.
NMS is class-agnostic, so overlapping boxes of different classes are merged.

## Corner ordering (support for Mina)

`code/corner_ordering.py` turns raw corner detections into TL, TR, BR, BL (a8, h8, h1, a1)
or a rejection. Unlike taking the best box per class, it still returns a board when one
label is wrong or duplicated, because it sorts the points clockwise and lets the labels vote
for the rotation. Tests: `cd code && python -m unittest -v test_corner_ordering`.

## Results

To be filled in from `report.md` after the first training run.
