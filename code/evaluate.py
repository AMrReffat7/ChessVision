#!/usr/bin/env python3
"""
ChessVision evaluation harness (placement only).

Scores the SAME mapping code the pipeline uses (pipeline.map_to_squares) from the
saved corner and detection files, so no model weights or images are needed.

    python code/evaluate.py --annotations chessred2k_annotations.json \
        --split split.json --corners test_corners.json \
        --detections pieces_m_1024_test.json --out results

Modes
  full                 predicted corners + predicted pieces
  oracle_orientation   predicted corners, rotated to match the true orientation
  oracle_corners       true corners (includes true orientation) + predicted pieces
  oracle_boxes         predicted corners + true boxes and classes
  geometry_only        true corners + true boxes (errors come from the mapping alone)

A rejected board (corners not found) counts as a failure: all 64 squares wrong.

Each wrong square of the full pipeline gets exactly ONE cause, checked in order:
  corners      rejected, or the square becomes right with the true corners
               but not by fixing orientation alone
  orientation  the square becomes right by fixing only the orientation
  missed       a true piece has no matching detection
  wrong_class  the piece was found on the right square with the wrong class
  wrong_square a detected real piece landed on the wrong square (or lost a conflict)
  extra        a detection that matches no real piece
One misplaced piece usually makes two wrong squares (where it left, where it landed).
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from pipeline import BOARD, anchor_point, map_to_squares

ROOT = Path(__file__).resolve().parent.parent
SQUARES = [f + r for r in "87654321" for f in "abcdefgh"]
CAUSES = ["corners", "orientation", "missed", "wrong_class", "wrong_square", "extra"]
MODES = ["full", "oracle_orientation", "oracle_corners", "oracle_boxes", "geometry_only"]


def load_ground_truth(path, names):
    """{image: {width, corners (TL,TR,BR,BL), pieces: [{box, class_name, square}]}}"""
    ann = json.load(open(path))
    pieces = defaultdict(list)
    for p in ann["annotations"]["pieces"]:
        if p["category_id"] < len(names):
            pieces[p["image_id"]].append(p)
    corners = {c["image_id"]: c["corners"] for c in ann["annotations"]["corners"]}
    gt = {}
    for im in ann["images"]:
        k = corners.get(im["id"])
        if k is None:
            continue
        gt[im["file_name"]] = {
            "width": im["width"],
            "corners": [k[n] for n in ("top_left", "top_right", "bottom_right", "bottom_left")],
            "pieces": [{"box": [p["bbox"][0], p["bbox"][1], p["bbox"][0] + p["bbox"][2],
                                p["bbox"][1] + p["bbox"][3]],
                        "class_name": names[p["category_id"]],
                        "square": p["chessboard_position"]} for p in pieces[im["id"]]],
        }
    return gt


def fix_orientation(pred, true):
    """Rotate the predicted corner order to the rotation closest to the true one."""
    pred, true = np.float32(pred), np.float32(true)
    return min((np.roll(pred, r, axis=0) for r in range(4)),
               key=lambda c: float(np.linalg.norm(c - true, axis=1).sum()))


def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(dets, pieces):
    """Greedy one-to-one match by confidence. Returns {detection index: piece index}."""
    used, out = set(), {}
    for i in sorted(range(len(dets)), key=lambda i: -dets[i]["conf"]):
        cands = [(iou(dets[i]["box"], p["box"]), j) for j, p in enumerate(pieces) if j not in used]
        score, j = max(cands, default=(0.0, None))
        if score >= 0.5:
            used.add(j)
            out[i] = j
    return out


def square_of(det, corners):
    """Square one detection maps to by itself (None if off the board)."""
    squares, _, _ = map_to_squares(corners, [det])
    return next(iter(squares), None)


def evaluate_image(gt, width, dets, corners):
    """
    width   : width of the image the detections/corners refer to.
    dets    : predicted detections, already confidence-filtered.
    corners : predicted corners TL,TR,BR,BL or None if rejected.
    Returns ({mode: predicted squares or None}, truth, {square: cause}).
    """
    s = width / gt["width"]
    true_corners = [[x * s, y * s] for x, y in gt["corners"]]
    pieces = [{**p, "box": [v * s for v in p["box"]], "conf": 1.0} for p in gt["pieces"]]
    truth = {p["square"]: p["class_name"] for p in pieces}

    def squares(c, d):
        return None if c is None else map_to_squares(c, d)[0]

    oriented = None if corners is None else fix_orientation(corners, true_corners)
    preds = {
        "full": squares(corners, dets),
        "oracle_orientation": squares(oriented, dets),
        "oracle_corners": squares(true_corners, dets),
        "oracle_boxes": squares(corners, pieces),
        "geometry_only": squares(true_corners, pieces),
    }

    causes = {}
    matched = match(dets, pieces)                       # det index -> piece index
    det_of_piece = {j: i for i, j in matched.items()}
    piece_on = {p["square"]: j for j, p in enumerate(pieces)}
    placed = {}
    if corners is not None:
        _, kept, _ = map_to_squares(corners, [{**d, "_i": i} for i, d in enumerate(dets)])
        placed = {d["square"]: d["_i"] for d in kept}
    for sq in SQUARES:
        if corners is None:
            causes[sq] = "corners"
            continue
        want = truth.get(sq)
        if preds["full"].get(sq) == want:
            continue
        if preds["oracle_orientation"].get(sq) == want:
            # Right after rotating only. Exact ordering vs imprecise points are separated
            # by whether the rotation changed anything at all.
            changed = not np.allclose(oriented, corners)
            causes[sq] = "orientation" if changed else "corners"
        elif preds["oracle_corners"].get(sq) == want:
            causes[sq] = "corners"
        elif want is not None:
            i = det_of_piece.get(piece_on[sq])
            if i is None:
                causes[sq] = "missed"
            elif square_of(dets[i], corners) == sq and dets[i]["class_name"] != want:
                causes[sq] = "wrong_class"
            else:
                causes[sq] = "wrong_square"
        else:
            causes[sq] = "wrong_square" if placed.get(sq) in matched else "extra"
    return preds, truth, causes


def summarise(rows):
    """rows: [(predicted squares or None, truth)]"""
    wrong, occ_ok, occ_n = [], 0, 0
    for pred, truth in rows:
        occ_n += len(truth)
        if pred is None:
            wrong.append(64)
            continue
        wrong.append(sum(pred.get(sq) != truth.get(sq) for sq in SQUARES))
        occ_ok += sum(pred.get(sq) == c for sq, c in truth.items())
    w = np.array(wrong)
    ok = w[[pred is not None for pred, _ in rows]]
    return {
        "boards": len(w),
        "rejected": int(sum(pred is None for pred, _ in rows)),
        "per_square_accuracy": float(1 - w.sum() / (64 * len(w))),
        "occupied_square_accuracy": float(occ_ok / occ_n) if occ_n else None,
        "mean_wrong_squares": float(w.mean()),
        "boards_at_most_1_error": float((w <= 1).mean()),
        "exact_boards": float((w == 0).mean()),
        "accepted_only": None if not len(ok) else {
            "boards": len(ok),
            "per_square_accuracy": float(1 - ok.sum() / (64 * len(ok))),
            "mean_wrong_squares": float(ok.mean()),
            "boards_at_most_1_error": float((ok <= 1).mean()),
            "exact_boards": float((ok == 0).mean()),
        },
    }


def evaluate(gt, images, detections, corners, conf=0.25):
    rows = {m: [] for m in MODES}
    games = defaultdict(list)
    causes, per_image = Counter(), []
    for name in images:
        if name not in detections or name not in corners:
            raise KeyError(f"{name} is missing from the detections or corners file")
        dets = [d for d in detections[name]["detections"] if d["conf"] >= conf]
        preds, truth, why = evaluate_image(gt[name], detections[name]["image_size"][0],
                                           dets, corners[name]["corners"])
        for m in MODES:
            rows[m].append((preds[m], truth))
        games[name.split("_")[0]].append((preds["full"], truth))
        causes.update(why.values())
        per_image.append({"image": name, "rejected": preds["full"] is None,
                          "wrong_squares": 64 if preds["full"] is None else len(why),
                          **{c: sum(v == c for v in why.values()) for c in CAUSES}})
    return {
        "conf_threshold": conf,
        "modes": {m: summarise(rows[m]) for m in MODES},
        "per_game_full": {g: summarise(r) for g, r in sorted(games.items())},
        "wrong_squares_by_cause": {c: causes[c] for c in CAUSES},
    }, per_image


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--annotations", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--corners", required=True)
    p.add_argument("--detections", required=True)
    p.add_argument("--subset", default="test", choices=["train", "val", "test"])
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--out", default="results")
    a = p.parse_args()

    names = json.load(open(ROOT / "configs" / "classes.json"))["names"]
    split = json.load(open(a.split))
    images = [n for n, v in split.items() if v["split"] == a.subset]
    report, per_image = evaluate(load_ground_truth(a.annotations, names), images,
                                 json.load(open(a.detections)), json.load(open(a.corners)), a.conf)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = Path(a.detections).stem
    (out / f"eval_{tag}.json").write_text(json.dumps(report, indent=2))
    with open(out / f"per_image_{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_image[0]))
        w.writeheader()
        w.writerows(per_image)

    print(f"{'mode':20}{'per-square':>11}{'occupied':>10}{'mean wrong':>12}{'<=1 err':>9}{'exact':>8}")
    for m, r in report["modes"].items():
        print(f"{m:20}{r['per_square_accuracy']:11.2%}{r['occupied_square_accuracy']:10.2%}"
              f"{r['mean_wrong_squares']:12.3f}{r['boards_at_most_1_error']:9.1%}{r['exact_boards']:8.1%}")
    print("rejected boards:", report["modes"]["full"]["rejected"])
    print("accepted only  :", {k: round(v, 4) for k, v in report["modes"]["full"]["accepted_only"].items()})
    for g, r in report["per_game_full"].items():
        print(f"  game {g}: per-square {r['per_square_accuracy']:.2%}, exact {r['exact_boards']:.1%}, rejected {r['rejected']}")
    print("wrong squares by cause:", report["wrong_squares_by_cause"])


if __name__ == "__main__":
    main()
