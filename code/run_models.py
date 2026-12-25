#!/usr/bin/env python3
"""
Run the real models (same code path as pipeline.py) on a folder of images and write
corners.json + detections.json for evaluate.py.

    python code/run_models.py <images folder> --split split.json --out results/live
    python code/evaluate.py ... --corners results/live/corners.json \
                                --detections results/live/detections.json
"""
import argparse
import json
from pathlib import Path

import cv2

from pipeline import CORNER_WEIGHTS, PIECE_WEIGHTS, ChessVision


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images")
    p.add_argument("--split", required=True)
    p.add_argument("--subset", default="test", choices=["train", "val", "test"])
    p.add_argument("--out", default="results/live")
    p.add_argument("--corner-weights", default=CORNER_WEIGHTS)
    p.add_argument("--piece-weights", default=PIECE_WEIGHTS)
    a = p.parse_args()

    model = ChessVision(a.corner_weights, a.piece_weights)
    names = [n for n, v in json.load(open(a.split)).items() if v["split"] == a.subset]
    corners, detections = {}, {}
    for i, name in enumerate(names, 1):
        image = cv2.imread(str(Path(a.images) / name))
        if image is None:
            raise FileNotFoundError(f"cannot read {name} in {a.images}")
        found, dets = model.detect(image)
        corners[name] = {"corners": found["corners"], "conf": found["conf"]}
        detections[name] = {"image_size": [image.shape[1], image.shape[0]], "detections": dets}
        print(f"\r{i}/{len(names)}", end="")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "corners.json").write_text(json.dumps(corners))
    (out / "detections.json").write_text(json.dumps(detections))
    print(f"\nwrote {out}/corners.json and detections.json")


if __name__ == "__main__":
    main()
