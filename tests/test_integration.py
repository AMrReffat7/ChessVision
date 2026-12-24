"""
Integration tests with stand-in detectors (no weights needed).
Replays the saved test-set outputs through the real ChessVision.run / image_to_fen / predict.py.

    python tests/test_integration.py <annotations.json> <dir with split/corners/detections json>
"""
import json
import sys
import tempfile
from pathlib import Path

import chess
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
import evaluate as ev
import pipeline
import predict

ANN, DATA = sys.argv[1], Path(sys.argv[2])
names = json.load(open(ev.ROOT / "configs" / "classes.json"))["names"]
gt = ev.load_ground_truth(ANN, names)
split = json.load(open(DATA / "split.json"))
corners = json.load(open(DATA / "test_corners.json"))
dets = json.load(open(DATA / "pieces_m_1024_test.json"))


class T:  # minimal stand-in for a torch tensor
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


def fake(name):
    """ChessVision whose two models return the saved outputs for one image."""
    c = corners[name]["corners"]
    # saved order TL,TR,BR,BL = corner classes 0,1,3,2
    boxes = Obj(xywh=T([[x, y, 10, 10] for x, y in c] if c else np.zeros((0, 4))),
                conf=T([0.9] * 4 if c else []), cls=T([0, 1, 3, 2] if c else []))
    d = dets[name]["detections"]
    pieces = Obj(xyxy=T([x["box"] for x in d]), cls=T([x["class"] for x in d]), conf=T([x["conf"] for x in d]))
    cv = pipeline.ChessVision.__new__(pipeline.ChessVision)
    cv.corner_model = Model(Obj(boxes=boxes, orig_shape=(1280, 1280), names={i: "" for i in range(4)}))
    cv.piece_model = Model(Obj(boxes=pieces, names=dict(enumerate(names))))
    return cv


tmp = Path(tempfile.mkdtemp())
photo = tmp / "blank.jpg"
cv2.imwrite(str(photo), np.zeros((1280, 1280, 3), np.uint8))

test = [n for n, v in split.items() if v["split"] == "test"]
rejected = exact = mismatch = flagged = flagged_wrong = wrong = 0
for n in test:
    r = fake(n).run(photo)
    expected = ev.evaluate_image(gt[n], 1280, dets[n]["detections"], corners[n]["corners"])
    if r["status"] != "ok":
        rejected += 1
        mismatch += expected[0]["full"] is not None
        continue
    mismatch += r["squares"] != expected[0]["full"]
    ok = r["squares"] == expected[1]
    exact += ok
    wrong += not ok
    flagged += bool(r["errors"])
    flagged_wrong += bool(r["errors"]) and not ok
print(f"run(): images={len(test)} rejected={rejected} exact={exact} mismatch_with_evaluate={mismatch}")
print(f"legality: wrong boards={wrong}, flagged={flagged}, flagged and wrong={flagged_wrong}")
assert mismatch == 0 and rejected == 7

# public API
good, bad = test[0], "G033_IMG001.jpg"
pipeline._default_model = lambda: fake(good)
fen, svg = pipeline.image_to_fen(photo)
chess.Board(fen)
assert svg.startswith("<svg")
pipeline._default_model = lambda: fake(bad)
try:
    pipeline.image_to_fen(photo)
    raise AssertionError("expected BoardRejected")
except pipeline.BoardRejected:
    pass

# command line: success, then rejection must not leave a stale board behind
predict.ChessVision = lambda *a: fake(good)
assert predict.main([str(photo), "--out", str(tmp / "o")]) == 0
assert {"board.fen", "board.svg", "board.png", "result.json"} <= {p.name for p in (tmp / "o").iterdir()}
predict.ChessVision = lambda *a: fake(bad)
assert predict.main([str(photo), "--out", str(tmp / "o")]) == 2
assert [p.name for p in (tmp / "o").iterdir()] == ["result.json"]

# error attribution: a rotated board must be blamed on orientation, a dropped piece on "missed"
g = gt[good]
s = 1280 / g["width"]
pieces = [{**p, "box": [v * s for v in p["box"]], "conf": 1.0} for p in g["pieces"]]
true = [[x * s, y * s] for x, y in g["corners"]]
_, _, why = ev.evaluate_image(g, 1280, pieces, true[2:] + true[:2])
assert why and set(why.values()) == {"orientation"}
_, _, why = ev.evaluate_image(g, 1280, pieces[1:], true)
assert list(why.values()) == ["missed"]
print("all integration tests passed")
