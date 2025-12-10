# Screw Anomaly Detection System

An end-to-end anomaly detection solution for quality control of screw images using deep learning.

## 🏗️ Architecture

This project follows the **MVC (Model-View-Controller)** architecture:

```
anomaly_detection/
├── config/              # Configuration settings
│   ├── __init__.py
│   └── settings.py
├── models/              # Data models and ML model management
│   ├── __init__.py
│   ├── data_model.py
│   └── anomaly_model.py
├── views/               # User interfaces (Streamlit UI)
│   ├── __init__.py
│   ├── streamlit_app.py
│   └── visualization.py
├── controllers/         # Business logic
│   ├── __init__.py
│   ├── training_controller.py
│   ├── inference_controller.py
│   └── evaluation_controller.py
├── utils/               # Utility functions
│   ├── __init__.py
│   └── helpers.py
├── saved_models/        # Trained model storage
├── results/             # Evaluation results and visualizations
├── simple_detector.py   # Standalone detector (Windows-compatible)
├── main.py             # CLI entry point
└── requirements.txt    # Dependencies
```

## 🚀 Quick Start

### Installation

1. Create a Python 3.10+ virtual environment:
```bash
py -3.10 -m venv .venv
.\.venv\Scripts\activate  # Windows
```

2. Install dependencies:
```bash
pip install -r anomaly_detection/requirements.txt
```

### Training

Train the anomaly detection model:
```bash
python anomaly_detection/main.py train
```

### Evaluation

Evaluate the model on the test set:
```bash
python anomaly_detection/main.py evaluate
```

### Single Image Prediction

Predict anomaly for a single image:
```bash
python anomaly_detection/main.py predict path/to/image.png
```

### Web Interface

Launch the Streamlit web application:
```bash
python anomaly_detection/main.py app
```

Then open http://localhost:8501 in your browser.

## 📊 Dataset

The system uses the MVTec Screw dataset:

- **Training**: 320 normal (good) screw images
- **Testing**: 160 images across 6 categories:
  - good (41 images)
  - manipulated_front (24 images)
  - scratch_head (24 images)
  - scratch_neck (25 images)
  - thread_side (23 images)
  - thread_top (23 images)

## 🔬 How It Works

The system uses a **Mahalanobis Distance-based anomaly detection** approach:

1. **Feature Extraction**: A pretrained ResNet-18 backbone extracts visual features from images
2. **Statistical Modeling**: The system learns the mean and covariance of feature distributions from normal samples using Ledoit-Wolf shrinkage
3. **Anomaly Scoring**: Test images are scored using Mahalanobis distance from the learned distribution
4. **Threshold-based Detection**: Images with scores above the adaptive threshold are classified as anomalous

## 📈 Performance

Current model performance on the test set:

| Category | Accuracy |
|----------|----------|
| **Overall** | **79.37%** |
| Good (Normal) | 65.85% |
| Manipulated Front | 83.33% |
| Scratch Head | 79.17% |
| Scratch Neck | 88.00% |
| Thread Side | 82.61% |
| Thread Top | 86.96% |

## 🛠️ Technologies Used

- **Python 3.10+**
- **PyTorch** - Deep learning framework
- **Anomalib** - Anomaly detection library (optional)
- **Streamlit** - Web interface
- **scikit-learn** - Statistical modeling
- **OpenCV/PIL** - Image processing

## 📝 License

This project is for educational and research purposes.

## 👤 Author

Built with ❤️ for quality control automation.
