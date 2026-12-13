#!/usr/bin/env python3
"""
Train the 12-class piece detector (YOLOv8m). Owner: Mahmoud (piece detection lead).

Settings follow the project plan:
  * 12 classes (no "empty"), Amr's yolo_pieces dataset (data/chessvision_data.zip on Drive):
    official by-game split from data/split.json, images already resized to 1280 px
  * image size 1024 by default (try 1280 later), YOLOv8m
  * augmentation: HSV, small rotation/scale/translate, mosaic, blur (via albumentations
    if installed); horizontal AND vertical flip OFF, because mirroring changes the position
  * fixed seed, checkpoints written straight to Google Drive, resumes after a disconnect
  * at the end: evaluates on the TEST split and writes report.json + report.md

Usage (Colab, GPU runtime)
  python train_pieces.py --data /content/data/yolo_pieces/dataset.yaml --name pieces_m_1024
  # after a Colab disconnect, run the SAME command again: it resumes from last.pt
"""
import argparse
import json
import shutil
from pathlib import Path

import yaml


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="yolo_pieces/dataset.yaml (see the Colab notebook)")
    p.add_argument("--model", default="yolov8m.pt", help="yolov8m.pt (baseline) or yolov8l.pt (حماده's comparison)")
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=-1, help="-1 = let ultralytics pick for the GPU memory")
    p.add_argument("--patience", type=int, default=20, help="early stopping patience (epochs)")
    p.add_argument("--project", default="/content/drive/MyDrive/ChessVision/Piece detection/runs", help="where runs/checkpoints are saved")
    p.add_argument("--name", default="pieces_m_1024")
    p.add_argument("--weights-dir", default="/content/drive/MyDrive/ChessVision/Piece detection/weights",
                   help="best.pt is also copied here as <name>_best.pt (shared weights folder)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--cache", default="disk", choices=["disk", "ram", "none"])
    p.add_argument("--fresh", action="store_true", help="ignore an existing last.pt and start over")
    p.add_argument("--eval-only", action="store_true", help="skip training, only evaluate best.pt on test")
    return p.parse_args()


def check_dataset(path):
    cfg = yaml.safe_load(Path(path).read_text())
    nc = cfg.get("nc", len(cfg["names"]))
    if nc != 12 or "empty" in cfg["names"]:
        raise SystemExit(f"{path} must have 12 classes without 'empty' (has nc={nc}). "
                         "Use Amr's yolo_pieces dataset.")
    return cfg


def train(a, run_dir):
    from ultralytics import YOLO

    last = run_dir / "weights" / "last.pt"
    if last.exists() and not a.fresh:
        print(f"Resuming from {last}")
        return YOLO(str(last)).train(resume=True)

    model = YOLO(a.model)
    return model.train(
        data=a.data, imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, patience=a.patience,
        project=a.project, name=a.name, exist_ok=True, save_period=-1,
        seed=a.seed, deterministic=True, workers=a.workers,
        cache=False if a.cache == "none" else a.cache,
        optimizer="AdamW", lr0=0.001, weight_decay=0.0005, cos_lr=True,
        # --- augmentation (no flips: mirroring changes the chess position) ---
        fliplr=0.0, flipud=0.0,
        hsv_h=0.015, hsv_s=0.6, hsv_v=0.4,
        degrees=5.0, translate=0.1, scale=0.3, shear=0.0, perspective=0.0,
        mosaic=1.0, close_mosaic=10, mixup=0.0,
        plots=True,
    )


def evaluate(a, run_dir):
    from ultralytics import YOLO

    best = run_dir / "weights" / "best.pt"
    model = YOLO(str(best))
    names = model.names
    report = {"run": a.name, "model": a.model, "imgsz": a.imgsz, "weights": str(best)}
    for split in ("val", "test"):
        m = model.val(data=a.data, split=split, imgsz=a.imgsz, batch=8, plots=True,
                      project=str(run_dir), name=f"eval_{split}", exist_ok=True)
        per_class = {names[int(c)]: round(float(ap), 4) for c, ap in zip(m.box.ap_class_index, m.box.ap50)}
        report[split] = {
            "mAP50": round(float(m.box.map50), 4),
            "mAP50-95": round(float(m.box.map), 4),
            "precision": round(float(m.box.mp), 4),
            "recall": round(float(m.box.mr), 4),
            "AP50_per_class": per_class,
        }
    (run_dir / "report.json").write_text(json.dumps(report, indent=2))

    lines = [f"# Piece detector: {a.name}", "",
             f"- Model: `{a.model}`, image size {a.imgsz}, weights `{best}`",
             "- Split: by game (no game in two splits). Flips disabled.", "",
             "| Split | mAP50 | mAP50-95 | Precision | Recall |", "|---|---|---|---|---|"]
    for s in ("val", "test"):
        r = report[s]
        lines.append(f"| {s} | {r['mAP50']} | {r['mAP50-95']} | {r['precision']} | {r['recall']} |")
    lines += ["", "## Test AP50 per class", "", "| Class | AP50 |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in report["test"]["AP50_per_class"].items()]
    lines += ["", "Training curves: `results.png`; confusion matrix: `eval_test/confusion_matrix.png`."]
    (run_dir / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    if a.weights_dir:
        dst = Path(a.weights_dir)
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, dst / f"{a.name}_best.pt")
        print(f"Copied best.pt to {dst / (a.name + '_best.pt')}")


def main():
    a = parse_args()
    check_dataset(a.data)
    run_dir = Path(a.project) / a.name
    if not a.eval_only:
        train(a, run_dir)
    evaluate(a, run_dir)


if __name__ == "__main__":
    main()
