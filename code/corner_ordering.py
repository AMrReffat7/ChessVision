"""
Corner ordering and rejection (Mahmoud, supporting Mina's corner detection).

Takes the raw output of the corner detector (points, class ids, confidences) and returns
the 4 board corners in the shared contract order TL, TR, BR, BL, or a rejection.

Mina's current export keeps the best box per class and returns None when a class is
missing (7 of 306 test images). order_corners() can still recover a board when, for
example, two boxes were given the same class: it uses the geometry (clockwise order)
and lets the class labels vote for the rotation.

    from ultralytics import YOLO
    from corner_ordering import order_corners_from_yolo
    r = YOLO("Corner detection/best.pt").predict(img, imgsz=960, conf=0.25)[0]
    out = order_corners_from_yolo(r)      # {"corners": [[x,y] x4] TL,TR,BR,BL, "conf": ...}

Facts this relies on (checked on all 2,078 ChessReD2K images):
  * The corner classes are BOARD corners, not image corners:
        0 top_left = a8, 1 top_right = h8, 2 bottom_left = a1, 3 bottom_right = h1
    Mapping every piece through these corners puts 43,149 / 43,149 pieces on their
    labelled square, so the labels also fix the board orientation.
  * Going TL -> TR -> BR -> BL is always clockwise on screen (image y axis down).
    So once the 4 points are sorted clockwise, only the starting point (one of 4
    rotations) is unknown, and the class labels vote for it.

Why not the repo's best_H_for_4points(): it tries all 24 orderings and keeps the one
with the lowest reprojection error, but any ordering of 4 points gives an exact
homography (error ~0), so its choice is effectively arbitrary and can mirror the board.

Contract output for one image:
    {"corners": [[x, y] x4] ordered TL, TR, BR, BL, "conf": float,
     "orientation_from_labels": bool, "label_agreement": 0..4, "status": "ok"}
or, when rejected:
    {"corners": None, "conf": 0.0, "status": "rejected", "reason": "..."}
"""
from __future__ import annotations

from itertools import combinations

import numpy as np

CORNER_CLASSES = ["top_left", "top_right", "bottom_left", "bottom_right"]
# Contract order TL, TR, BR, BL expressed as corner class ids.
CONTRACT_ORDER = [0, 1, 3, 2]


def _reject(reason: str) -> dict:
    return {"corners": None, "conf": 0.0, "status": "rejected", "reason": reason}


def _merge_duplicates(pts, cls, conf, tol):
    """Greedy merge of points closer than tol. Each cluster keeps its best point
    and sums the confidence given to each class (class votes)."""
    clusters = []
    for i in np.argsort(-conf):
        for c in clusters:
            if np.hypot(*(pts[i] - c["pt"])) < tol:
                if cls is not None:
                    c["votes"][cls[i]] += conf[i]
                break
        else:
            votes = np.zeros(4)
            if cls is not None:
                votes[cls[i]] += conf[i]
            clusters.append({"pt": pts[i].copy(), "conf": float(conf[i]), "votes": votes})
    return clusters


def _clockwise(pts):
    """Sort points clockwise on screen (y down) around their centroid."""
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    return np.argsort(ang)


def _convex_area(quad):
    """Signed area (>0 = clockwise on screen) if the quad is strictly convex, else 0."""
    nxt = np.roll(quad, -1, axis=0)
    nxt2 = np.roll(quad, -2, axis=0)
    cross = (nxt[:, 0] - quad[:, 0]) * (nxt2[:, 1] - nxt[:, 1]) - (nxt[:, 1] - quad[:, 1]) * (nxt2[:, 0] - nxt[:, 0])
    if not (np.all(cross > 0) or np.all(cross < 0)):
        return 0.0
    x, y = quad[:, 0], quad[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def order_corners(points, classes=None, confs=None, image_size=None,
                  merge_frac=0.03, min_area_frac=0.01, max_candidates=8) -> dict:
    """
    points     : (N, 2) corner centres in pixels.
    classes    : (N,) corner class ids 0..3 or None if the detector has one generic class.
    confs      : (N,) confidences (defaults to 1.0).
    image_size : (width, height); used for the merge distance and the minimum area.
                 If None, the bounding box of the points is used instead.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    n = len(pts)
    if n < 4:
        return _reject(f"only {n} corner detections (need 4)")
    conf = np.ones(n) if confs is None else np.asarray(confs, dtype=np.float64).reshape(-1)
    cls = None if classes is None else np.asarray(classes, dtype=int).reshape(-1)
    if cls is not None and ((cls < 0) | (cls > 3)).any():
        raise ValueError("corner class ids must be 0..3")

    if image_size is not None:
        w, h = image_size
    else:
        w, h = np.ptp(pts[:, 0]) or 1.0, np.ptp(pts[:, 1]) or 1.0
    diag = float(np.hypot(w, h))

    clusters = _merge_duplicates(pts, cls, conf, tol=merge_frac * diag)
    if len(clusters) < 4:
        return _reject(f"only {len(clusters)} distinct corners after merging duplicates (need 4)")

    # Keep the strongest candidates, then choose the 4 that form a valid convex quad
    # with the highest total confidence.
    clusters = sorted(clusters, key=lambda c: -c["conf"])[:max_candidates]
    min_area = min_area_frac * w * h
    best = None
    for combo in combinations(range(len(clusters)), 4):
        cand = [clusters[i] for i in combo]
        quad = np.array([c["pt"] for c in cand])
        order = _clockwise(quad)
        area = _convex_area(quad[order])
        if area < min_area:
            continue
        score = sum(c["conf"] for c in cand)
        if best is None or score > best[0]:
            best = (score, [cand[i] for i in order])
    if best is None:
        return _reject("no 4 corners form a valid convex board")
    cw = best[1]  # 4 clusters, clockwise on screen

    # Choose which clockwise point is TL using the class votes.
    scores = [sum(cw[(k + r) % 4]["votes"][CONTRACT_ORDER[k]] for k in range(4)) for r in range(4)]
    r = int(np.argmax(scores))
    from_labels = scores[r] > 0
    if not from_labels:
        # No usable labels: start at the point nearest the image's top-left.
        # Orientation is then unknown and must come from orientation.py.
        r = int(np.argmin([c["pt"].sum() for c in cw]))
    ordered = [cw[(k + r) % 4] for k in range(4)]
    agreement = sum(int(np.argmax(c["votes"]) == CONTRACT_ORDER[k] and c["votes"].max() > 0)
                    for k, c in enumerate(ordered))

    return {
        "corners": [[float(c["pt"][0]), float(c["pt"][1])] for c in ordered],
        "conf": float(np.mean([c["conf"] for c in ordered])),
        "orientation_from_labels": bool(from_labels),
        "label_agreement": int(agreement),
        "status": "ok",
    }


def order_corners_from_yolo(result, conf_threshold=0.0) -> dict:
    """Convenience wrapper for one ultralytics Results object from the corner model."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return _reject("no corner detections")
    xywh = boxes.xywh.cpu().numpy()
    conf = boxes.conf.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)
    keep = conf >= conf_threshold
    h, w = result.orig_shape
    multi_class = len(result.names) == 4
    return order_corners(xywh[keep, :2], cls[keep] if multi_class else None, conf[keep], image_size=(w, h))
