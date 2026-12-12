# Piece detection (Mahmoud)

YOLOv8m detector for the 12 piece classes in `configs/classes.json`, trained on Amr's
`yolo_pieces` dataset (official by-game split from `data/split.json`, images resized to 1280 px).

| File | Purpose |
|---|---|
| `train_pieces_colab.ipynb` | Run everything in Colab (GPU): data, training, detections, report |
| `train_pieces.py` | Training + evaluation on val and test; writes `report.md` / `report.json` |
| `detect_pieces.py` | Writes the shared detections file, optional `--tta` |
| `check_detections.py` | Scores a detections file: box matching + boards with oracle (ground-truth) corners |
| `results/` | Report, training curves, confusion matrix and the test detections files |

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

## Results: run `pieces_m_1024`

YOLOv8m, 1024 px, T4 GPU. Early stopping ended training after 49 epochs (1.6 h); the best
epoch was 29. Weights: `ChessVision/Piece detection/weights/pieces_m_1024_best.pt` on Drive.

### Detector metrics (ultralytics)

| Split | Games | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|
| val | 6, 47, 58 | 1.000 | 0.928 | 0.999 | 1.000 |
| test | 0, 33, 76 | 0.998 | 0.911 | 0.996 | 0.998 |

Lowest test AP50: pawns (0.990 for each colour). Lowest test precision: white bishop (0.982)
and white queen (0.987). Full table in `results/report.md`.

### Test set: boxes and boards (`check_detections.py`, conf ≥ 0.25)

6,294 ground-truth pieces in 306 test images.

| | Normal | TTA (`--tta`) |
|---|---|---|
| Correct box and class | 6,285 | 6,287 |
| Wrong class | 7 | 5 |
| Missed | 2 | 2 |
| Extra boxes | 7 | 17 |
| Per-square accuracy (oracle corners) | 99.95% | 99.96% |
| Boards with ≤ 1 wrong square | 100% | 100% |
| Exactly correct boards | 97.1% | 97.7% |

Confusions (true → predicted, normal run): white king → white queen ×2, black rook → black pawn ×2,
black bishop → black pawn, black rook → white rook, black pawn → white pawn.

How to read this:
- The board numbers use the **ground-truth corners**, so they measure the piece detector alone.
  The full pipeline with Mina's predicted corners will be lower; هبه's `evaluate.py` reports that.
- TTA fixes 2 class errors and gives 2 more fully correct boards, but adds 10 extra boxes. The
  extras have low confidence, so they don't change any square here. TTA also makes inference slower.
- Raising the confidence threshold to 0.5 changes nothing on the board with TTA and removes most
  of its extra boxes, so 0.5 is a reasonable default with TTA (to be confirmed by ناديه's tuning).
- For reference, the ChessReD paper reports 15.26% exactly correct boards for its end-to-end model.
  That isn't a like-for-like comparison, because ours uses true corners.
