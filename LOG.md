# ChessVision Project Log

Chronological record of completed milestones:

1. **ChessReD2K Split Leakage Discovery & Fix**
   - Identified that random image-level splitting leaks near-identical frames from the same game across train/val/test.
   - Adopted the official `chessred2k` game-grouped split from `annotations.json` and saved the 2,078-image mapping to `data/split.json`.

2. **12-Class Cleanup (`configs/classes.json`)**
   - Verified that category id `12` (`empty`) has `0` annotations in `chessred2k_annotations.json`.
   - Standardized on the 12 active piece classes (`0..11`: `white_pawn`..`black_king`) in `configs/classes.json`.

3. **YOLO Dataset Generation & Verification**
   - Resized all 2,078 images to max side 1280 px and generated normalized YOLO labels for `yolo_pieces` and `yolo_corners`.
   - Verified 1-to-1 image/label pairing, bounding boxes within `[0, 1]`, one king per color, and <= 32 pieces per board.

4. **Legality Engine & Unit Tests (`code/legality.py`, `code/test_legality.py`)**
   - Implemented `check_legality`, `squares_to_fen`, and `render_board_svg` using `python-chess`.
   - Added 18 unit tests covering legal positions, king/pawn/promotion/check rules, warnings, and SVG highlighting; all 18 tests passing.

5. **Contact Sheets & SVG Outputs (`outputs/`)**
   - Generated `yolo_pieces_sheet.png` and `yolo_corners_sheet.png` visual sanity-check sheets.
   - Exported `example_1_start.svg`, `example_2_middlegame.svg`, and `example_3_illegal.svg`.

6. **End-to-End Visualization Pipeline**
   - Added consolidated visualization cell in `ChessVision_Amr.ipynb` showing Stage 1 (raw photo + GT boxes/corners), Stage 2 (mapped board coordinates), and Stage 3 (legality check, FEN, and SVG reconstruction).

7. **Adoption of the Final Plan**
   - Finalized architecture: `SP2 v2` (YOLOv8 Detect for pieces) + `Fenit` candidate (YOLOv8 Pose for 4 board corners) + perspective transform + FEN & PNG/interactive hover preview.

## What Amr Did (Completed Work)

- **Dataset Audit (ChessReD2K):** Audited the full ChessReD2K dataset (**2,078 images**, **43,149 piece annotations**, and **8,312 corner annotations**).
- **Fixed Train/Val/Test Split Leakage:** Identified and fixed `game_id` split leakage (`game_id=72` and `game_id=83`) present in the upstream `convert_to_yolo.py` by building `data/split.json` from the official 14/3/3 game split (**1,442 train / 330 val / 306 test**, **0 game overlaps**).
- **Corner Annotation Audit:** Verified board-canonical corner annotations covering the inner 8x8 playing grid (`top_left=a8`, `top_right=h8`, `bottom_left=a1`, `bottom_right=h1`).
- **Class Standardization:** Removed the unused 13th `"empty"` class and standardized the 12 piece classes in `configs/classes.json`.
- **Image Pre-Resizing & Visual Sanity Checks:** Pre-resized dataset images to 1280px on the long side and generated visual sanity contact sheets (`outputs/yolo_pieces_sheet.png`, `outputs/yolo_corners_sheet.png`).
- **Chess Legality & SVG Rendering Module:** Implemented `code/legality.py` (`squares_to_fen`, `check_legality`, `render_board_svg`) and `code/test_legality.py` (passing unit tests), plus 3 example board SVGs (`outputs/example_1_start.svg`, `outputs/example_2_middlegame.svg`, `outputs/example_3_illegal.svg`).
- **End-to-End Notebook & Visualization Pipeline:** Built `ChessVision_Amr.ipynb` including the consolidated end-to-end visualization pipeline (raw photo + ground-truth boxes/corners -> mapped board coordinates -> legality check, FEN, and SVG reconstruction).
