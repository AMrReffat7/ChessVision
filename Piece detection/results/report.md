# Piece detector: pieces_m_1024

- Model: `yolov8m.pt`, image size 1024, weights `/content/drive/MyDrive/ChessVision/Piece detection/runs/pieces_m_1024/weights/best.pt`
- Split: by game (no game in two splits). Flips disabled.

| Split | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|
| val | 1.0 | 0.9276 | 0.9992 | 0.9997 |
| test | 0.9982 | 0.9106 | 0.9963 | 0.9977 |

## Test AP50 per class

| Class | AP50 |
|---|---|
| white_pawn | 0.9901 |
| white_rook | 1.0 |
| white_knight | 1.0 |
| white_bishop | 1.0 |
| white_queen | 0.9986 |
| white_king | 0.9999 |
| black_pawn | 0.9901 |
| black_rook | 1.0 |
| black_knight | 1.0 |
| black_bishop | 0.9998 |
| black_queen | 1.0 |
| black_king | 1.0 |

Training curves: `results.png`; confusion matrix: `eval_test/confusion_matrix.png`.
