"""
ChessVision preview: board.png + an interactive preview.html (hover a piece).

Usage (from the repo root, after pipeline.py):
    python code/preview.py photo.jpg --run outputs/run1
"""
import argparse
import base64
import json
from pathlib import Path

import cairosvg
import cv2

from legality import render_board_svg

PAGE = """<!doctype html>
<meta charset="utf-8">
<style>
 .wrap {{ display:flex; flex-wrap:wrap; gap:16px; font-family:sans-serif }}
 .wrap > svg {{ width:100%; max-width:480px; height:auto }}
 .piece {{ fill:transparent; stroke:#00e5ff; stroke-width:{stroke}; cursor:pointer }}
 .piece.on {{ fill:rgba(255,235,59,.4); stroke:#ffeb3b }}
 #board .square.on {{ fill:#ffeb3b }}
</style>
<p id="info" style="font:16px sans-serif">Move the mouse over a piece.</p>
<div class="wrap">
 <svg viewBox="0 0 {w} {h}"><image href="data:image/jpeg;base64,{photo}" width="{w}" height="{h}"/>{boxes}</svg>
 <div id="board">{board}</div>
</div>
<p style="font-family:monospace">{fen}</p>
<script>
for (const box of document.querySelectorAll('.piece')) {{
  const square = () => document.querySelector('#board .square.' + box.dataset.square);
  box.onmouseenter = () => {{
    box.classList.add('on'); square().classList.add('on');
    document.getElementById('info').textContent = box.dataset.label;
  }};
  box.onmouseleave = () => {{
    box.classList.remove('on'); square().classList.remove('on');
  }};
}}
</script>
"""


def save_png(svg, path, size=800):
    cairosvg.svg2png(bytestring=svg.encode(), write_to=str(path),
                     output_width=size, output_height=size)


def build_html(image_path, result, board_svg):
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"cannot read image: {image_path}")
    h, w = image.shape[:2]
    photo = base64.b64encode(cv2.imencode(".jpg", image)[1]).decode()

    boxes = []
    for p in result["pieces"]:
        x1, y1, x2, y2 = p["box"]
        label = f'{p["square"]}: {p["class_name"].replace("_", " ")} ({p["conf"]:.0%})'
        boxes.append(f'<rect class="piece" x="{x1}" y="{y1}" width="{x2 - x1}" '
                     f'height="{y2 - y1}" data-square="{p["square"]}" data-label="{label}"/>')

    return PAGE.format(w=w, h=h, photo=photo, boxes="".join(boxes), board=board_svg,
                       fen=result["fen"], stroke=max(2, w // 500))


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("image", help="the same photo given to pipeline.py")
    a.add_argument("--run", default="outputs/run", help="folder containing result.json")
    args = a.parse_args()

    run = Path(args.run)
    result = json.loads((run / "result.json").read_text())
    if result["status"] != "ok":
        print("Nothing to preview:", result["reason"])
        return

    svg = render_board_svg(result["squares"], last_errors=result["errors"])
    save_png(svg, run / "board.png")
    (run / "preview.html").write_text(build_html(args.image, result, svg), encoding="utf-8")
    print("Saved", run / "board.png", "and", run / "preview.html")


if __name__ == "__main__":
    main()
