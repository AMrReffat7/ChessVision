# ChessVision

**ChessVision** is a computer vision pipeline that reconstructs a legal digital chessboard (FEN + rendered board) from a single camera photograph of a physical chess game.

## Objective
Given an angled or overhead photo of a physical chessboard, ChessVision detects the board corners and all chess pieces, maps each piece to its algebraic square (`a1`–`h8`), validates chess legality rules, and outputs a placement-only FEN string alongside a clean visual reconstruction.

## Final Plan (Architecture)
1. **Piece Detection (`SP2 v2`):** **YOLOv8 Detect** trained on 12 piece classes (`white_pawn`..`white_king`, `black_pawn`..`black_king`, `0–11`; the dataset's unused `empty` class is dropped).
2. **Board Keypoints (`Fenit` candidate):** **YOLOv8 Pose** predicting the 4 chessboard corners (`top_left`, `top_right`, `bottom_left`, `bottom_right`).
3. **Perspective Transform & Square Mapping:** Warp detected piece centers into canonical 8×8 board coordinates to assign algebraic squares (`a1`–`h8`).
4. **Legality Checks & Output:** Validate the reconstructed position with `code/legality.py`, export placement-only FEN (`... w - - 0 1`), and generate PNG/SVG/interactive hover previews.

## Team Roles
- **Amr** — Data preparation, official ChessReD2K split, legality engine & unit tests, end-to-end visualization pipeline, GitHub/Drive integration
- **Mina** — Piece detection modeling & evaluation
- **Mahmoud** — Board keypoint / corner detection & geometry
- **Hamada** — Perspective transform & square mapping
- **Nadia** — Dataset curation, annotation verification & augmentation
- **Mariam** — Pipeline integration, FEN export & preview rendering
- **Heba** — Testing, error analysis & documentation

## Repository Structure
```text
ChessVision/
├── code/
│   ├── legality.py          # Chess legality checks, FEN conversion, SVG rendering
│   └── test_legality.py     # Unit test suite (18 tests)
├── configs/
│   └── classes.json         # 12-class piece configuration (ids 0..11, 'empty' dropped)
├── data/
│   └── split.json           # Official ChessReD2K train/val/test split (2078 images)
├── outputs/
│   ├── example_1_start.svg
│   ├── example_2_middlegame.svg
│   ├── example_3_illegal.svg
│   ├── yolo_corners_sheet.png
│   └── yolo_pieces_sheet.png
├── .gitignore
├── LOG.md
└── README.md
```

## Running Unit Tests
```bash
pip install python-chess
cd code
python -m unittest -v test_legality
```

## Dataset & Google Drive Links
Large binary archives (`raw/chessred2k.zip` ~4.68 GB and `data/chessvision_data.zip`) exceed GitHub's 100 MB file limit and are excluded via `.gitignore`:
- **Google Drive Project Folder:** [ChessVision on Google Drive](https://drive.google.com/drive/folders/1wYw-7N0uOVuKEYaMYncwEekksHXYh0ho)
- **Source Dataset (ChessReD2K):** Available via [4TU.ResearchData](https://data.4tu.nl/) (`chessred2k.zip`) and [alpkirisci/chess_detection_computer_vision](https://github.com/alpkirisci/chess_detection_computer_vision).

## What Amr Did (Completed Work)

- **Dataset Audit (ChessReD2K):** Audited the full ChessReD2K dataset (**2,078 images**, **43,149 piece annotations**, and **8,312 corner annotations**).
- **Fixed Train/Val/Test Split Leakage:** Identified and fixed `game_id` split leakage (`game_id=72` and `game_id=83`) present in the upstream `convert_to_yolo.py` by building `data/split.json` from the official 14/3/3 game split (**1,442 train / 330 val / 306 test**, **0 game overlaps**).
- **Corner Annotation Audit:** Verified board-canonical corner annotations covering the inner 8x8 playing grid (`top_left=a8`, `top_right=h8`, `bottom_left=a1`, `bottom_right=h1`).
- **Class Standardization:** Removed the unused 13th `"empty"` class and standardized the 12 piece classes in `configs/classes.json`.
- **Image Pre-Resizing & Visual Sanity Checks:** Pre-resized dataset images to 1280px on the long side and generated visual sanity contact sheets (`outputs/yolo_pieces_sheet.png`, `outputs/yolo_corners_sheet.png`).
- **Chess Legality & SVG Rendering Module:** Implemented `code/legality.py` (`squares_to_fen`, `check_legality`, `render_board_svg`) and `code/test_legality.py` (passing unit tests), plus 3 example board SVGs (`outputs/example_1_start.svg`, `outputs/example_2_middlegame.svg`, `outputs/example_3_illegal.svg`).
- **End-to-End Notebook & Visualization Pipeline:** Built `ChessVision_Amr.ipynb` including the consolidated end-to-end visualization pipeline (raw photo + ground-truth boxes/corners -> mapped board coordinates -> legality check, FEN, and SVG reconstruction).
