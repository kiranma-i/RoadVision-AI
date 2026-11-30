
# 🛣️ RoadVision AI – Intelligent Road Damage Detection System

An AI-powered road damage detection system developed using Deep Learning and Computer Vision to identify potholes and different types of road cracks in images, videos and webcam feeds.

## 📌 Project Overview

RoadVision AI aims to explore how Artificial Intelligence can contribute to road infrastructure monitoring, road maintenance and transportation safety.

The project compares three deep learning approaches:

- Custom CNN-based Object Detection from Scratch
- Transfer Learning using MobileNetV2
- Fine-tuning Pretrained YOLO11 Models

An interactive Streamlit application provides an interface for road damage detection and model performance analysis.

## 🎯 Project Objectives

- Automatically detect different types of road damage.
- Develop a custom CNN-based object detection model.
- Implement transfer learning using MobileNetV2.
- Fine-tune pretrained YOLO11 models.
- Evaluate and compare model performance.
- Develop an interactive road damage detection application.

## 🔍 Road Damage Categories

| Class ID | Damage Type |
|----------|-------------|
| 0 | Longitudinal Crack |
| 1 | Transverse Crack |
| 2 | Alligator Crack |
| 3 | Pothole |

## ✨ Application Features

- Image-based road damage detection
- Video-based road damage detection
- Local webcam-based detection
- Bounding boxes and confidence scores
- Automatic object counting
- Adjustable confidence threshold
- YOLO11n and YOLO11s model selection
- Damage distribution visualization
- Processing time and FPS monitoring
- Downloadable detected images and videos
- Interactive model performance dashboard
- Downloadable model comparison report

## 🛠️ Technologies Used

| Category | Technologies |
|----------|-------------|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras, PyTorch |
| Object Detection | Custom CNN, MobileNetV2, YOLO11 |
| Computer Vision | OpenCV, Pillow |
| Data Analysis | NumPy, Pandas |
| Visualization | Matplotlib |
| Web Application | Streamlit |
| Training Environment | Google Colab |
| Development Environment | VS Code, Jupyter Notebook |
| Version Control | Git, GitHub |

## 📂 Dataset

The project uses the Indian road damage dataset from RDD2022.

Dataset:
[India Road Damage Dataset](https://www.kaggle.com/datasets/musfequa/india-road-damage)

### Dataset Preparation

- Dataset exploration and analysis
- Image and annotation validation
- Duplicate and near-duplicate analysis
- XML to YOLO annotation conversion
- Bounding box preprocessing
- Class distribution analysis
- Group-aware dataset splitting
- Image resizing and normalization
- Data augmentation

### Final Dataset Distribution

| Dataset Split | Images | Annotations |
|---------------|-------:|------------:|
| Training | 4,989 | 4,722 |
| Validation | 1,080 | 1,019 |
| Testing | 1,075 | 1,090 |
| Total | 7,144 | 6,831 |

Background images without target damage annotations were also retained.

## ⚙️ Project Workflow

```mermaid
flowchart TD
    A[Dataset Collection] --> B[Exploratory Data Analysis]
    B --> C[Data Cleaning and Validation]
    C --> D[Data Preprocessing]
    D --> E[Dataset Splitting]
    E --> F[Custom CNN]
    E --> G[MobileNetV2]
    E --> H[YOLO11]
    F --> I[Model Evaluation]
    G --> I
    H --> I
    I --> J[Model Comparison]
    J --> K[Model Selection]
    K --> L[Streamlit Application]
    L --> M[Image Detection]
    L --> N[Video Detection]
    L --> O[Webcam Detection]
    L --> P[Performance Dashboard]
```

## 🧠 Model Development

### 1. Custom CNN from Scratch

Developed a custom convolutional neural network for object detection.

- Convolutional layers
- Batch normalization
- Leaky ReLU activation
- Anchor-based bounding box prediction
- Objectness prediction
- Multi-class classification
- Loss function optimization

### 2. MobileNetV2 Transfer Learning

Implemented transfer learning using a pretrained MobileNetV2 backbone and a custom object detection head.

- Pretrained ImageNet weights
- Feature extraction
- Lightweight architecture
- Custom detection head

### 3. YOLO11 Object Detection

Fine-tuned pretrained YOLO11 models on the road damage dataset.

Models used:

- YOLO11n
- YOLO11s

YOLO11s achieved the highest observed validation mAP among the evaluated models.

## 📊 Model Performance Comparison

### Validation Results

| Model | Epochs | mAP50 | mAP50-95 | Model Size |
|-------|-------:|------:|---------:|-----------:|
| Scratch CNN V1 | 30 | N/A | N/A | 67.55 MB |
| Scratch CNN V2 | 35 | 1.03% | 0.28% | 67.55 MB |
| MobileNetV2 | 5 | 5.48% | 1.45% | 18.39 MB |
| YOLO11n | 5 | 18.60% | 7.74% | 5.22 MB |
| YOLO11s | 30 | 30.97% | 13.24% | 18.29 MB |

Scratch CNN V1 mAP values are unavailable.

Models were trained using different configurations and training budgets. Therefore, this comparison is not a controlled architecture benchmark.

### Model Comparison Visualization

![Model Comparison](evaluation/model_comparison.png)

## 🏆 Best Performing Model – YOLO11s

### Validation Performance

| Metric | Score |
|--------|------:|
| Precision | 64.00% |
| Recall | 29.50% |
| mAP50 | 30.97% |
| mAP50-95 | 13.24% |

### Test Performance

| Metric | Score |
|--------|------:|
| Precision | 60.60% |
| Recall | 30.66% |
| mAP50 | 33.74% |
| mAP50-95 | 14.89% |

### Class-wise Test Performance

| Damage Type | AP50 | AP50-95 |
|-------------|-----:|--------:|
| Longitudinal Crack | 26.40% | 11.70% |
| Transverse Crack | 14.80% | 6.15% |
| Alligator Crack | 58.20% | 27.40% |
| Pothole | 35.60% | 14.30% |

## 💻 Streamlit Application

The application provides five navigation sections.

### 🏠 Home

- Project overview
- Road damage categories
- Available models
- Application features

### 📷 Image Detection

- Upload road images
- Detect road damage
- Display original and annotated images
- Bounding boxes and confidence scores
- Damage distribution charts
- Detection statistics
- Download annotated images

### 🎥 Video Detection

- Upload road videos
- Frame-by-frame object detection
- Adjustable frame skipping
- Processing progress
- FPS monitoring
- Frame-level damage statistics
- Download processed videos

### 📹 Webcam Detection

- Local webcam access
- Near-real-time object detection
- Bounding boxes and confidence scores
- FPS monitoring

Webcam performance depends on available hardware.
The current implementation is intended for local execution.

### 📊 Model Performance Dashboard

- Model performance comparison
- mAP50 and mAP50-95 visualization
- Model size comparison
- Class-wise performance analysis
- Validation and test results
- Downloadable comparison report

## 📁 Project Structure

```text
RoadVision-AI/
│
├── config/
│   ├── mobilenet_v2.json
│   ├── scratch_cnn_v2.json
│   └── yolo11n.json
│
├── evaluation/
│   ├── model_comparison.csv
│   ├── model_comparison.png
│   ├── yolo11s_test.json
│   └── yolo11s_validation.json
│
├── saved_models/
│   ├── yolo11n.pt
│   └── yolo11s.pt
│
├── utils/
│   └── roadvision_utils.py
│
├── RoadVision_AI_RDD2022.ipynb
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 🚀 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/kiranma-i/RoadVision-AI.git
cd RoadVision-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

macOS/Linux:

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

The requirements file contains application dependencies.
Additional dependencies and dataset setup are required
to reproduce the training notebook.

## 📖 Key Learnings

Through this project, I gained practical experience in:

- Object detection fundamentals
- Custom CNN architecture development
- Transfer learning and fine-tuning
- YOLO-based object detection
- Dataset cleaning and annotation preprocessing
- Bounding box prediction
- Hyperparameter tuning
- Model evaluation and comparison
- Image and video processing
- Streamlit application development
- Git and GitHub version control

## ⚠️ Current Limitations

- Limited detection recall.
- Imbalanced road damage categories.
- Limited transverse crack training samples.
- Performance depends on lighting and image quality.
- CPU-based video processing may be slow.
- Video detection counts are frame-level counts,
  not unique road damage locations.
- Webcam access is currently designed for local execution.
- The system is a learning prototype and is not suitable
  for safety-critical road inspections.

## 🔮 Future Enhancements

- Improve detection accuracy using larger datasets.
- Address class imbalance through targeted augmentation.
- Experiment with additional object detection architectures.
- Road damage severity estimation.
- Object tracking and unique damage counting.
- GPS-based road damage mapping.
- Automated road inspection reports.
- Browser-based real-time webcam detection.
- Cloud deployment.
- Mobile application integration.

## 🌍 Potential Applications

- Road infrastructure monitoring
- Municipal road maintenance
- Smart city applications
- Highway inspection assistance
- Transportation infrastructure research

## 🙏 Acknowledgements

- RDD2022 Dataset Contributors
- Ultralytics
- TensorFlow and Keras
- PyTorch
- OpenCV
- Streamlit
- Google Colab

## 📜 Licensing

Third-party datasets, libraries and pretrained models
are subject to their respective licenses.

Review the applicable dataset and Ultralytics licensing
requirements before redistribution or commercial use.

---

⭐ If you find this project useful, consider giving
the repository a star!

**RoadVision AI – Exploring AI for Better Road Infrastructure**
