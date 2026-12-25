"""
Integration tests (pytest). No model weights or images are needed: the saved test-set
outputs are replayed through the real ChessVision.run / image_to_fen / predict.py.

    pip install pytest numpy opencv-python chess
    python -m pytest tests

Inputs
  results/corners.json, results/detections.json   model outputs (in the repo, from run_models.py)
  data/split.json                                 (in the repo)
  test_corners.json is NOT used any more: it is the corner owner's own export, kept in
      "Corner detection/test_corners.json" (7 rejected). The tests use results/corners.json,
      produced by the integrated pipeline (4 rejected).
  annotations (NOT in the repo, 11 MB): chessred2k_annotations.json from
      github.com/alpkirisci/chess_detection_computer_vision
      Put it at data/chessred2k_annotations.json, or set CHESSVISION_ANNOTATIONS to its path.
      Tests that need it are skipped when it is missing.
"""
import json
import os
import sys
from pathlib import Path

import chess
import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
import evaluate as ev
import pipeline
import predict

NAMES = json.load(open(ROOT / "configs" / "classes.json"))["names"]


def load(path):
    if not path.exists():
        pytest.skip(f"missing {path}")
    return json.load(open(path))


@pytest.fixture(scope="module")
def data():
    split = load(ROOT / "data" / "split.json")
    return {"test": [n for n, v in split.items() if v["split"] == "test"],
            "corners": load(ROOT / "results" / "corners.json"),
            "dets": load(ROOT / "results" / "detections.json")}


@pytest.fixture(scope="module")
def gt():
    path = Path(os.environ.get("CHESSVISION_ANNOTATIONS", ROOT / "data" / "chessred2k_annotations.json"))
    if not path.exists():
        pytest.skip(f"annotations not found: {path}")
    return ev.load_ground_truth(path, NAMES)


@pytest.fixture
def photo(tmp_path):
    path = tmp_path / "blank.jpg"
    cv2.imwrite(str(path), np.zeros((1280, 1280, 3), np.uint8))
    return path


class Tensor:  # minimal stand-in for a torch tensor
    def __init__(self, a): self.a = np.asarray(a, dtype=np.float32)
    def cpu(self): return self
    def numpy(self): return self.a
    def tolist(self): return self.a.tolist()


class Obj:
    def __init__(self, **kw): self.__dict__.update(kw)
    def __len__(self): return len(self.cls.a)


class Model:
    def __init__(self, result): self.result = result
    def predict(self, *a, **k): return [self.result]


def fake(data, name):
    """ChessVision whose two models return the saved outputs for one image."""
    c = data["corners"][name]["corners"]
    # saved order TL,TR,BR,BL = corner classes 0,1,3,2
    boxes = Obj(xywh=Tensor([[x, y, 10, 10] for x, y in c] if c else np.zeros((0, 4))),
                conf=Tensor([0.9] * 4 if c else []), cls=Tensor([0, 1, 3, 2] if c else []))
    d = data["dets"][name]["detections"]
    pieces = Obj(xyxy=Tensor([x["box"] for x in d]), cls=Tensor([x["class"] for x in d]),
                 conf=Tensor([x["conf"] for x in d]))
    cv = pipeline.ChessVision.__new__(pipeline.ChessVision)
    cv.corner_model = Model(Obj(boxes=boxes, orig_shape=(1280, 1280), names={i: "" for i in range(4)}))
    cv.piece_model = Model(Obj(boxes=pieces, names=dict(enumerate(NAMES))))
    return cv


def good_and_bad(data):
    good = next(n for n in data["test"] if data["corners"][n]["corners"])
    bad = next(n for n in data["test"] if not data["corners"][n]["corners"])
    return good, bad


def test_detection_format(data):
    for entry in data["dets"].values():
        for d in entry["detections"]:
            assert NAMES[d["class"]] == d["class_name"]


def test_run_matches_saved_outputs(data, photo):
    for name in data["test"]:
        result = fake(data, name).run(photo)
        corners = data["corners"][name]["corners"]
        if corners is None:
            assert result["status"] == "rejected", name
        else:
            expected = pipeline.map_to_squares(corners, data["dets"][name]["detections"])[0]
            assert result["squares"] == expected, name


def test_image_to_fen(data, photo, monkeypatch):
    good, bad = good_and_bad(data)
    monkeypatch.setattr(pipeline, "_default_model", lambda: fake(data, good))
    fen, svg = pipeline.image_to_fen(photo)
    chess.Board(fen)
    assert svg.startswith("<svg")
    monkeypatch.setattr(pipeline, "_default_model", lambda: fake(data, bad))
    with pytest.raises(pipeline.BoardRejected):
        pipeline.image_to_fen(photo)


def test_predict_cli(data, photo, tmp_path, monkeypatch):
    good, bad = good_and_bad(data)
    out = tmp_path / "out"
    monkeypatch.setattr(predict, "ChessVision", lambda *a: fake(data, good))
    assert predict.main([str(photo), "--out", str(out)]) == 0
    assert {"board.fen", "board.svg", "result.json"} <= {p.name for p in out.iterdir()}
    # a rejected photo must not leave the previous board behind
    monkeypatch.setattr(predict, "ChessVision", lambda *a: fake(data, bad))
    assert predict.main([str(photo), "--out", str(out)]) == 2
    assert [p.name for p in out.iterdir()] == ["result.json"]


def test_predict_without_cairosvg(data, photo, tmp_path, monkeypatch):
    good, _ = good_and_bad(data)
    monkeypatch.setitem(sys.modules, "cairosvg", None)      # makes "import cairosvg" fail
    monkeypatch.delitem(sys.modules, "preview", raising=False)
    monkeypatch.setattr(predict, "ChessVision", lambda *a: fake(data, good))
    out = tmp_path / "out"
    assert predict.main([str(photo), "--out", str(out)]) == 0
    assert (out / "board.svg").exists() and not (out / "board.png").exists()


def test_evaluation_matches_saved_report(data, gt):
    saved = load(ROOT / "results" / "eval_detections.json")
    report, _ = ev.evaluate(gt, data["test"], data["dets"], data["corners"])
    rejected = sum(data["corners"][n]["corners"] is None for n in data["test"])
    assert report["modes"]["full"]["rejected"] == saved["modes"]["full"]["rejected"] == rejected
    assert report["wrong_squares_by_cause"] == saved["wrong_squares_by_cause"]
    for key in ("per_square_accuracy", "exact_boards", "boards_at_most_1_error"):
        assert report["modes"]["full"][key] == pytest.approx(saved["modes"]["full"][key])


def test_error_causes(data, gt):
    g = gt[good_and_bad(data)[0]]
    s = 1280 / g["width"]
    pieces = [{**p, "box": [v * s for v in p["box"]], "conf": 1.0} for p in g["pieces"]]
    true = [[x * s, y * s] for x, y in g["corners"]]
    _, _, why = ev.evaluate_image(g, 1280, pieces, true[2:] + true[:2])     # board turned 180
    assert why and set(why.values()) == {"orientation"}
    _, _, why = ev.evaluate_image(g, 1280, pieces[1:], true)                # one piece dropped
    assert list(why.values()) == ["missed"]
