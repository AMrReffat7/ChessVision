"""
ChessVision pipeline: photo -> corners -> pieces -> squares -> legality / FEN / SVG.

Public API (the only function a GUI needs):
    from pipeline import image_to_fen
    fen, board_svg = image_to_fen("photo.jpg")     # raises BoardRejected

Usage (from the repo root):
    python code/pipeline.py photo.jpg --out results/run1
"""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from corner_ordering import order_corners_from_yolo
from legality import check_legality, render_board_svg, squares_to_fen

ROOT = Path(__file__).resolve().parent.parent
CORNER_WEIGHTS = ROOT / "Corner detection" / "best.pt"
PIECE_WEIGHTS = (ROOT / "Piece Detection & Piece Refinement" / "models" / "yolo"
                 / "pieces_m_1024_best.pt")

# Contract order TL, TR, BR, BL = a8, h8, h1, a1, on an 8x8 board (1 unit = 1 square)
BOARD = np.float32([[0, 0], [8, 0], [8, 8], [0, 8]])


def anchor_point(box, lift=0.25):
    """Point where the piece touches the board: bottom centre, lifted by lift * box width."""
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, max(y2 - lift * (x2 - x1), (y1 + y2) / 2)


def map_to_squares(corners, detections, lift=0.25, margin=0.15):
    """
    corners    : 4 [x, y] points ordered TL, TR, BR, BL.
    detections : [{"box": [x1, y1, x2, y2], "class": int, "class_name": str, "conf": float}]
    Returns (squares, placed, warnings).
    """
    H = cv2.getPerspectiveTransform(np.float32(corners), BOARD)
    squares, placed, warnings = {}, [], []
    # Highest confidence first, so it wins if two boxes fall on one square.
    for det in sorted(detections, key=lambda d: -d["conf"]):
        point = np.float32([[anchor_point(det["box"], lift)]])
        u, v = cv2.perspectiveTransform(point, H)[0, 0]
        if not (-margin <= u <= 8 + margin and -margin <= v <= 8 + margin):
            continue                      # off the board, e.g. a captured piece
        col = min(max(int(u), 0), 7)
        row = min(max(int(v), 0), 7)
        square = f"{'abcdefgh'[col]}{8 - row}"
        if square in squares:
            warnings.append(f"two detections on {square}: kept {squares[square]}, "
                            f"dropped {det['class_name']}")
            continue
        squares[square] = det["class_name"]
        placed.append({**det, "square": square})
    return squares, placed, warnings


class BoardRejected(ValueError):
    """The 4 board corners could not be found, so no position can be produced."""


class ChessVision:
    def __init__(self, corner_weights=CORNER_WEIGHTS, piece_weights=PIECE_WEIGHTS):
        from ultralytics import YOLO
        self.corner_model = YOLO(str(corner_weights))
        self.piece_model = YOLO(str(piece_weights))

    def detect(self, image):
        """Raw model outputs for a BGR image: (ordered corners result, piece detections)."""
        r = self.corner_model.predict(image, imgsz=960, conf=0.25, verbose=False)[0]
        found = order_corners_from_yolo(r)
        r = self.piece_model.predict(image, imgsz=1024, conf=0.25, iou=0.6,
                                     agnostic_nms=True, verbose=False)[0]
        detections = [{"box": box, "class": int(c), "class_name": r.names[int(c)], "conf": float(s)}
                      for box, c, s in zip(r.boxes.xyxy.tolist(),
                                           r.boxes.cls.tolist(),
                                           r.boxes.conf.tolist())]
        return found, detections

    def run(self, image_path):
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"cannot read image: {image_path}")

        found, detections = self.detect(image)
        if found["status"] != "ok":
            return {"status": "rejected", "reason": found["reason"]}

        squares, placed, warnings = map_to_squares(found["corners"], detections)
        report = check_legality(squares)
        report["warnings"] += warnings
        if not found["orientation_from_labels"]:
            report["warnings"].append("board orientation is a guess (no corner labels)")

        return {
            "status": "ok",
            "fen": squares_to_fen(squares),
            "squares": squares,
            "pieces": placed,
            "corners": found["corners"],
            **report,
        }


@lru_cache(maxsize=1)
def _default_model():
    return ChessVision()          # load the weights once


def image_to_fen(image_path):
    """photo path -> (fen, board_svg). Raises BoardRejected if the board is not found."""
    result = _default_model().run(image_path)
    if result["status"] != "ok":
        raise BoardRejected(result["reason"])
    return result["fen"], render_board_svg(result["squares"], last_errors=result["errors"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    p.add_argument("--out", default="results/run")
    a = p.parse_args()

    result = ChessVision().run(a.image)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result, indent=2))

    if result["status"] != "ok":
        print("Rejected:", result["reason"])
        return
    (out / "board.fen").write_text(result["fen"] + "\n")
    (out / "board.svg").write_text(
        render_board_svg(result["squares"], last_errors=result["errors"]))
    print(result["fen"])
    for message in result["errors"] + result["warnings"]:
        print("-", message)


if __name__ == "__main__":
    main()
