# ChessVision ♟️

## AI-Based Chess Piece Detection and Recognition

ChessVision is a computer vision project focused on detecting and recognizing chess pieces from images using deep learning models.

The project combines YOLO-based object detection with a ResNet18 classification model to evaluate and compare different approaches for chess piece recognition.

## Project Objectives

- Detect chess pieces in images.
- Recognize the type and color of each chess piece.
- Evaluate detection and classification performance.
- Compare YOLO and ResNet18 results.
- Analyze prediction errors and model performance.

## Models

### 1. YOLO – Piece Detection

YOLO is used to detect chess pieces and identify their classes.

**Model file:** `pieces_m_1024_best.pt`

The model supports 12 classes:

- White Pawn, Rook, Knight, Bishop, Queen, King.
- Black Pawn, Rook, Knight, Bishop, Queen, King.

### 2. ResNet18 – Piece Refinement

ResNet18 is used as a separate classification model for chess piece crops.

**Model file:** `resnet18_piece_refinement_best.pth`

It was evaluated as a comparative classification approach alongside the YOLO results.

## Dataset

The dataset was divided into three subsets:

| Split | Images |
|---|---:|
| Training | 1,442 |
| Validation | 330 |
| Testing | 306 |
| **Total** | **2,078** |

The data split was performed using game prefixes to avoid overlap between training, validation, and testing sets.

The complete dataset is not included in this repository.

## Results

### YOLO Validation Results

| Metric | Score |
|---|---:|
| Precision | 99.97% |
| Recall | 99.98% |
| mAP@50 | 99.92% |
| mAP@50-95 | 92.70% |

### Test Set Comparison

| Model | Classification Accuracy |
|---|---:|
| YOLO | 99.92% |
| ResNet18 | 99.78% |

YOLO achieved slightly higher classification accuracy on the evaluated test set. ResNet18 was retained as a comparative model rather than an automatic correction stage.

## Project Structure

```text
Piece Detection & Piece Refinement/
│
├── README.md
│
├── models/
│   ├── yolo/
│   │   └── pieces_m_1024_best.pt
│   │
│   └── resnet18/
│       └── resnet18_piece_refinement_best.pth
│
├── results/
│   ├── test_predictions_comparison.csv
│   ├── Final_Test_Summary.csv
│   ├── YOLO_final_test_report.csv
│   └── ResNet_final_test_report.csv
│
├── configs/
│   ├── yolo_pieces_dataset.yaml
│   └── yolo_corners_dataset.yaml
│
└── notebooks/
    └── Piece Detection & Piece Refinement.ipynb
```

## Technologies Used

- Python
- PyTorch
- YOLO
- ResNet18
- Computer Vision
- Deep Learning
- Google Colab
- Pandas
- NumPy

## Team Contribution

This project was developed as a collaborative computer vision project.

My contribution focused on:

- Piece refinement using ResNet18.
- Supporting chess piece detection evaluation.
- Model testing and performance comparison.
- Analyzing prediction results.

## Future Improvements

- Improve piece recognition under different lighting conditions.
- Evaluate additional classification architectures.
- Integrate detection and classification into a complete chessboard analysis pipeline.

---

**ChessVision – Computer Vision for Chess Piece Recognition.**
