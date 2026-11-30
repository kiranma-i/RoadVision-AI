# 🛣️ RoadVision AI – Intelligent Road Damage Detection System

RoadVision AI is an AI-powered road damage detection system developed using Deep Learning and Computer Vision. The project aims to identify road surface defects from images and videos using custom CNN architectures, transfer learning and YOLO-based object detection models.

The project explores how Artificial Intelligence can support road infrastructure monitoring, maintenance planning and transportation safety.

## 🎯 Project Objectives

- Automatically detect and classify road surface damage.
- Develop a custom CNN-based object detection model from scratch.
- Implement transfer learning using MobileNetV2.
- Fine-tune pretrained YOLO11n and YOLO11s models.
- Compare different deep learning approaches using object detection metrics.
- Perform road damage detection on images and videos.
- Develop an interactive Streamlit application.

## 🔍 Damage Categories

| Class ID | Damage Type | Description |
|---|---|---|
| 0 | Longitudinal Crack | Cracks parallel to the road direction |
| 1 | Transverse Crack | Cracks across the road direction |
| 2 | Alligator Crack | Interconnected cracks resembling alligator skin |
| 3 | Pothole | Depressions or holes in the road surface |

## 📊 Dataset

The project uses the Indian subset of the Road Damage Dataset 2022 (RDD2022).

**Dataset Source:** [RDD2022 India – Kaggle](https://www.kaggle.com/datasets/musfequa/india-road-damage)

### Dataset Distribution

| Dataset Split | Images | Object Annotations |
|---|---:|---:|
| Training | 4,989 | 4,722 |
| Validation | 1,080 | 1,019 |
| Testing | 1,075 | 1,090 |
| **Total** | **7,144** | **6,831** |

### Data Preprocessing

- Image and annotation integrity verification
- Corrupted image detection
- Duplicate and near-duplicate analysis
- Cross-split data leakage prevention
- Class distribution analysis
- Bounding box validation
- Pascal VOC XML to YOLO annotation conversion
- Bounding box normalization
- Image resizing and normalization
- Data augmentation
- Group-aware dataset splitting

## 🧠 Model Architectures

### 1. Custom CNN – Version 1

A custom object detection architecture developed from scratch using TensorFlow and Keras.

- Convolutional layers
- Batch normalization
- Leaky ReLU activation
- Anchor-based bounding box prediction
- Complete IoU loss
- Focal loss
- Non-Maximum Suppression

### 2. Custom CNN – Version 2

An experimental improvement of the original CNN model.

- Modified objectness loss weighting
- Learning rate adjustment
- Additional fine-tuning
- Confidence threshold analysis

### 3. MobileNetV2 – Transfer Learning

A pretrained MobileNetV2 backbone combined with a custom object detection head.

- ImageNet pretrained weights
- Frozen feature extraction backbone
- Custom bounding box regression
- Object classification
- Lightweight architecture

### 4. YOLO11n

A lightweight pretrained object detection model fine-tuned on the road damage dataset.

- Transfer learning
- Low model size
- Faster inference
- Suitable for resource-constrained environments

### 5. YOLO11s

The primary object detection model selected for the application based on its observed validation performance.

- Pretrained weights
- 640 × 640 input resolution
- AdamW optimizer
- Cosine learning rate scheduling
- Automatic mixed precision training
- Confidence threshold optimization

## 📈 Model Performance Comparison

| Model | Training Epochs | mAP@50 | mAP@50–95 | Model Size |
|---|---:|---:|---:|---:|
| Custom CNN V1 | 30 | N/A | N/A | 67.55 MB |
| Custom CNN V2 | 35 | 1.03% | 0.28% | 67.55 MB |
| MobileNetV2 | 5 | 5.48% | 1.45% | 18.39 MB |
| YOLO11n | 5 | 18.60% | 7.74% | 5.22 MB |
| **YOLO11s** | **30** | **30.97%** | **13.24%** | **18.29 MB** |

### Performance Visualization

![Model Performance Comparison](evaluation/model_comparison.png)

YOLO11s achieved the highest observed validation mAP, while YOLO11n provided the smallest checkpoint size.

The models were trained using different configurations, training durations and evaluation implementations. Therefore, these results represent an experimental comparison rather than a controlled architectural benchmark.

## 🏆 YOLO11s Final Evaluation

| Evaluation Metric | Validation | Test |
|---|---:|---:|
| Precision | 64.00% | 60.60% |
| Recall | 29.50% | 30.66% |
| mAP@50 | 30.97% | 33.74% |
| mAP@50–95 | 13.24% | 14.89% |
| CPU Inference Time | 629.7 ms | 588.3 ms |

### Class-wise Test Performance

| Damage Category | AP@50 | AP@50–95 |
|---|---:|---:|
| Longitudinal Crack | 26.40% | 11.70% |
| Transverse Crack | 14.80% | 6.15% |
| Alligator Crack | 58.20% | 27.40% |
| Pothole | 35.60% | 14.30% |

### Confidence Threshold Optimization

- Optimal validation confidence threshold: 0.1962
- Best mean validation F1-score: 0.328
- Default application confidence threshold: 0.20

## 💻 Streamlit Application

The Streamlit application is being developed to provide an interactive interface for road damage detection.

### Implemented Model Capabilities

- Image-based road damage detection
- Video-based road damage detection
- Bounding box visualization
- Class labels and confidence scores
- Automatic object counting in images
- CPU-based inference
- Configurable confidence threshold

### Application Features Under Development

- Interactive image and video uploads
- YOLO11n and YOLO11s model selection
- Webcam-based detection
- Processing time and FPS monitoring
- Downloadable detection results
- Model performance dashboard

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras, PyTorch |
| Object Detection | Ultralytics YOLO11 |
| Transfer Learning | MobileNetV2 |
| Computer Vision | OpenCV, Pillow |
| Data Analysis | NumPy, Pandas |
| Data Visualization | Matplotlib |
| Machine Learning | Scikit-learn |
| Web Application | Streamlit |
| Development Environment | VS Code, Google Colab, Jupyter Notebook |
| Version Control | Git, GitHub |

## 📂 Project Structure

```text
RoadVision-AI/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
├── RoadVision_AI_RDD2022.ipynb
│
├── config/
├── models/
├── utils/
│
├── saved_models/
│   ├── yolo11n.pt
│   └── yolo11s.pt
│
└── evaluation/
    ├── model_comparison.csv
    ├── model_comparison.png
    ├── yolo11s_validation.json
    └── yolo11s_test.json
```

## 🚀 Installation and Usage

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/RoadVision-AI.git
cd RoadVision-AI
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

Activate the environment on macOS or Linux:

```bash
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Streamlit Application

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

## 🌍 Potential Real-World Applications

- Road infrastructure monitoring
- Smart city development
- Road maintenance planning
- Automated road condition assessment
- Municipal infrastructure management
- Transportation research
- Road damage inspection systems

## ⚠️ Project Limitations

- Limited training samples for transverse cracks.
- Class imbalance across damage categories.
- Low recall may result in missed road defects.
- Detection performance may vary with lighting, weather and camera angles.
- CPU-based video inference may not achieve real-time processing speeds.
- Additional training and validation are required before real-world deployment.

This project is an educational and experimental prototype and should not be used as a standalone safety-critical road monitoring system.

## 🔮 Future Enhancements

- Improve detection performance using larger and more balanced datasets.
- Implement advanced data augmentation techniques.
- Introduce road damage severity estimation.
- Integrate GPS-based damage location mapping.
- Implement object tracking across video frames.
- Optimize models using ONNX or TensorRT.
- Deploy the application on cloud platforms.
- Develop a mobile-based road inspection application.

## 📚 Key Learnings

- End-to-end computer vision project development
- Object detection dataset preparation
- Custom CNN architecture design
- Transfer learning and model fine-tuning
- Bounding box regression and classification
- Model optimization and evaluation
- Precision, recall, IoU and mAP
- Image and video inference
- Model checkpoint management
- Streamlit application development

## 🙏 Acknowledgements

- Road Damage Dataset 2022 (RDD2022)
- Ultralytics YOLO
- TensorFlow and Keras
- PyTorch
- OpenCV
- Streamlit
- Kaggle
- Google Colab

---

⭐ If you find this project interesting, consider starring the repository!