#!/usr/bin/env python3
"""
Run the piece detector on a folder of images and write the shared detections file.
Owner: Mahmoud. Contract:  {image: [{box, class, conf}]}

Each detection:
  "box"        [x1, y1, x2, y2] in pixels of the image that was given (1280 px for the
               team dataset, the same space as Mina's test_corners.json)
  "box_norm"   the same box divided by width/height (0..1)
  "class"      class id 0..11 (configs/classes.json), "class_name", "conf"
Each image entry also has "image_size": [width, height].

agnostic_nms is ON (overlapping boxes of different classes are merged, as in the plan).
--tta turns on ultralytics test-time augmentation (multi-scale + flip at inference;
boxes are flipped back, and a piece's class does not depend on mirroring).

Output format: {"G000_IMG000.jpg": {"image_size": [1280, 1280], "detections": [ ... ]}, ...}

Usage
  python detect_pieces.py --weights pieces_m_1024_best.pt \
      --images /content/data/yolo_pieces/test/images --out detections_test.json [--tta]
"""
import argparse
import json
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--images", required=True, help="folder of .jpg images (or a single image)")
    p.add_argument("--out", required=True, help="output JSON file")
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--conf", type=float, default=0.25, help="Nadia tunes this threshold")
    p.add_argument("--iou", type=float, default=0.6)
    p.add_argument("--tta", action="store_true")
    p.add_argument("--batch", type=int, default=8)
    return p.parse_args()


def main():
    a = parse_args()
    from ultralytics import YOLO

    src = Path(a.images)
    files = [src] if src.is_file() else sorted(src.glob("*.jpg"))
    model = YOLO(a.weights)
    names = model.names
    if len(names) != 12:
        print(f"WARNING: model has {len(names)} classes, expected 12")

    out = {}
    for i in range(0, len(files), a.batch):
        chunk = [str(f) for f in files[i:i + a.batch]]
        for res in model.predict(chunk, imgsz=a.imgsz, conf=a.conf, iou=a.iou, agnostic_nms=True,
                                 augment=a.tta, verbose=False):
            h, w = res.orig_shape
            dets = []
            for (x1, y1, x2, y2), c, s in zip(res.boxes.xyxyn.cpu().numpy().tolist(),
                                              res.boxes.cls.cpu().numpy().astype(int).tolist(),
                                              res.boxes.conf.cpu().numpy().tolist()):
                dets.append({
                    "box": [round(x1 * w, 1), round(y1 * h, 1), round(x2 * w, 1), round(y2 * h, 1)],
                    "box_norm": [round(v, 6) for v in (x1, y1, x2, y2)],
                    "class": c, "class_name": names[c], "conf": round(s, 4),
                })
            out[Path(res.path).name] = {"image_size": [w, h], "detections": dets}
        print(f"{min(i + a.batch, len(files))}/{len(files)} images")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out))
    print(f"Wrote {len(out)} images, {sum(len(v['detections']) for v in out.values())} detections to {a.out}")


if __name__ == "__main__":
    main()
