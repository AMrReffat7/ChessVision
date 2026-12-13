#!/usr/bin/env python3
"""
Quick check of a detections file against the ground truth (Mahmoud).

Two levels:
  1. Boxes: greedy match by IoU >= 0.5 -> correct class / wrong class / missed / extra,
     plus the most common confusions (true -> predicted).
  2. Boards with ORACLE corners: each box's bottom-centre (raised by 12% of the box
     height) is warped with the ground-truth corners onto the 8x8 grid; when two boxes
     land on one square the higher confidence wins. Reports per-square accuracy,
     boards with <= 1 wrong square, and exactly correct boards.
     This isolates the piece detector; the full pipeline (predicted corners) is
     measured by the team's evaluate.py.

Needs chessred2k_annotations.json (from github.com/alpkirisci/chess_detection_computer_vision).

Usage
  python check_detections.py --annotations chessred2k_annotations.json \
      --detections results/pieces_m_1024_test.json results/pieces_m_1024_test_tta.json
"""
import argparse
import json
from collections import Counter, defaultdict

import cv2
import numpy as np

FILES = "abcdefgh"


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def evaluate(det, ann, thr, base_offset):
    names = [c["name"].replace("-", "_") for c in ann["categories"]][:12]
    images = {im["file_name"]: im for im in ann["images"]}
    gt_pieces = defaultdict(list)
    for p in ann["annotations"]["pieces"]:
        gt_pieces[p["image_id"]].append(p)
    corners = {c["image_id"]: c["corners"] for c in ann["annotations"]["corners"]}

    stats, confusions, board_errors = Counter(), Counter(), []
    for fn, entry in det.items():
        im = images[fn]
        w_used, h_used = entry["image_size"]
        s = w_used / im["width"]  # annotation pixels -> detection pixels
        gt = []
        for p in gt_pieces[im["id"]]:
            x, y, bw, bh = (v * s for v in p["bbox"])
            gt.append((p["category_id"], [x, y, x + bw, y + bh], p["chessboard_position"]))
        dets = [d for d in entry["detections"] if d["conf"] >= thr]

        used = set()
        for d in sorted(dets, key=lambda d: -d["conf"]):
            best, bj = 0.5, None
            for j, (_, box, _) in enumerate(gt):
                if j not in used and iou(d["box"], box) >= best:
                    best, bj = iou(d["box"], box), j
            if bj is None:
                stats["extra"] += 1
                continue
            used.add(bj)
            if d["class"] == gt[bj][0]:
                stats["correct"] += 1
            else:
                stats["wrong_class"] += 1
                confusions[(names[gt[bj][0]], names[d["class"]])] += 1
        stats["missed"] += len(gt) - len(used)

        k = corners[im["id"]]
        src = np.float32([k["top_left"], k["top_right"], k["bottom_right"], k["bottom_left"]]) * s
        H = cv2.getPerspectiveTransform(src, np.float32([[0, 0], [8, 0], [8, 8], [0, 8]]))
        pred = {}
        for d in sorted(dets, key=lambda d: d["conf"]):  # higher confidence written last
            x1, y1, x2, y2 = d["box"]
            pt = cv2.perspectiveTransform(np.float32([[[(x1 + x2) / 2, y2 - base_offset * (y2 - y1)]]]), H)[0, 0]
            if 0 <= pt[0] < 8 and 0 <= pt[1] < 8:
                pred[FILES[int(pt[0])] + str(8 - int(pt[1]))] = d["class"]
        truth = {sq: c for c, _, sq in gt}
        board_errors.append(sum(truth.get(f + r, -1) != pred.get(f + r, -1) for f in FILES for r in "12345678"))

    e = np.array(board_errors)
    return stats, confusions, {
        "boards": len(e),
        "per_square_accuracy": float(1 - e.sum() / (64 * len(e))),
        "mean_wrong_squares": float(e.mean()),
        "boards_at_most_1_error": float((e <= 1).mean()),
        "exact_boards": float((e == 0).mean()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--annotations", required=True)
    p.add_argument("--detections", nargs="+", required=True)
    p.add_argument("--conf", type=float, nargs="+", default=[0.25, 0.5])
    p.add_argument("--base-offset", type=float, default=0.12, help="fraction of box height above the bottom edge")
    a = p.parse_args()
    ann = json.load(open(a.annotations))
    for path in a.detections:
        det = json.load(open(path))
        for thr in a.conf:
            st, conf, b = evaluate(det, ann, thr, a.base_offset)
            print(f"\n{path}  conf>={thr}")
            print(f"  boxes : correct {st['correct']}, wrong class {st['wrong_class']}, "
                  f"missed {st['missed']}, extra {st['extra']}")
            print(f"  boards (oracle corners, {b['boards']}): per-square {b['per_square_accuracy']:.4%}, "
                  f"mean wrong {b['mean_wrong_squares']:.3f}, <=1 error {b['boards_at_most_1_error']:.1%}, "
                  f"exact {b['exact_boards']:.1%}")
            if conf:
                print("  confusions (true -> predicted):", ", ".join(f"{t}->{q} x{n}" for (t, q), n in conf.most_common(8)))


if __name__ == "__main__":
    main()
