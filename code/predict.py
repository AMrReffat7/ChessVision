#!/usr/bin/env python3
"""
Command line: photo in, FEN + digital board out.

    python code/predict.py photo.jpg --out outputs/run1

Writes board.fen, board.svg, result.json (and board.png if cairosvg is installed).
Exit code 0 = ok, 2 = board rejected (corners not found).
"""
import argparse
import json
import sys
from pathlib import Path

from legality import render_board_svg
from pipeline import CORNER_WEIGHTS, PIECE_WEIGHTS, ChessVision


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image")
    p.add_argument("--out", default="outputs/run")
    p.add_argument("--corner-weights", default=CORNER_WEIGHTS)
    p.add_argument("--piece-weights", default=PIECE_WEIGHTS)
    a = p.parse_args(argv)

    result = ChessVision(a.corner_weights, a.piece_weights).run(a.image)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result, indent=2))
    if result["status"] != "ok":
        for old in ("board.fen", "board.svg", "board.png"):   # no stale output from a previous run
            (out / old).unlink(missing_ok=True)
        print("Rejected:", result["reason"], file=sys.stderr)
        return 2

    svg = render_board_svg(result["squares"], last_errors=result["errors"])
    (out / "board.fen").write_text(result["fen"] + "\n")
    (out / "board.svg").write_text(svg)
    try:
        from preview import save_png
        save_png(svg, out / "board.png")
    except (ImportError, OSError) as e:
        print(f"note: board.png skipped ({e})", file=sys.stderr)
    print(result["fen"])
    for message in result["errors"] + result["warnings"]:
        print("-", message)
    return 0


if __name__ == "__main__":
    sys.exit(main())
