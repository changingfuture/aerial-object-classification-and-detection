# Aerial Object Classification & Detection

A deep learning project exploring the classification and detection of birds and drones in aerial imagery using Convolutional Neural Networks (CNNs), transfer learning, and YOLOv8 object detection.

The project combines image classification and object detection to explore different approaches to aerial object recognition.

---

## 🚀 Live Application

Explore the live application and test bird and drone classification and detection:

🔗 [Launch Aerial Object Classification & Detection](https://aerial-object-classification-and-detection-7ucknozrjrllf5qzusy.streamlit.app/)

## 🖥️ Streamlit Application Preview

The project includes an interactive Streamlit application that allows users to upload images and perform bird and drone classification and object detection.

### Initial Application

The application's initial interface before an image is uploaded.

![Initial Application](7.%20screenshots/app_initial_state.png)

### Bird Classification

Examples of bird classification with different prediction confidence levels.

| High Confidence | Low Confidence |
|---|---|
| ![Bird - High Confidence](7.%20screenshots/bird_high_confidence.png) | ![Bird - Low Confidence](7.%20screenshots/bird_low_confidence.png) |

### Drone Classification

Examples of drone classification with different prediction confidence levels.

| High Confidence | Low Confidence |
|---|---|
| ![Drone - High Confidence](7.%20screenshots/drone_high_confidence.png) | ![Drone - Low Confidence](7.%20screenshots/drone_low_confidence.png) |

These examples demonstrate how the application presents predictions and their corresponding confidence scores for different input images.

## Overview

Aerial imagery can contain objects that are difficult to distinguish depending on their size, appearance, viewing angle, and environment. This project focuses on identifying two classes of aerial objects: **Birds and Drones**.

Three deep learning approaches were implemented and evaluated:

- Custom Convolutional Neural Network (CNN)
- MobileNetV2 using Transfer Learning
- YOLOv8n for Object Detection

A Streamlit application was also developed to demonstrate classification and detection using the trained models.

## Features

- Binary image classification (Bird vs Drone)
- Custom CNN architecture
- MobileNetV2 transfer learning
- YOLOv8n object detection
- Model evaluation and comparison
- Confusion matrix and performance visualizations
- ONNX-based CNN inference
- Interactive Streamlit application
- Adjustable detection confidence threshold

## Models & Methodology

### 1. Custom CNN

A convolutional neural network developed from scratch for binary image classification.

**Architecture:**

- Input layer: 224 × 224 × 3
- Three convolutional layers with ReLU activation
- Max pooling layers
- Flatten layer
- Dense layer with 128 neurons
- Dropout (0.5)
- Sigmoid output layer

The model was trained to classify images into Bird or Drone categories.

### 2. MobileNetV2

MobileNetV2 was used as a transfer learning approach for the same binary classification task.

The model was evaluated against the custom CNN to compare the performance of a custom architecture with a pretrained architecture.

### 3. YOLOv8n

YOLOv8n was trained for bird and drone object detection.

Unlike image classification, object detection identifies objects within an image and predicts their locations using bounding boxes. This allows the model to detect and localize objects within the same image.

## Results

### Image Classification

Both classification models were evaluated on the test dataset containing 215 images.

| Metric | Custom CNN | MobileNetV2 |
|---|---:|---:|
| Accuracy | 89.30% | 76.74% |
| Macro Precision | 89.05% | 76.37% |
| Macro Recall | 89.43% | 76.37% |
| Macro F1-score | 89.19% | 76.37% |

The Custom CNN achieved higher test performance than MobileNetV2 across the evaluated metrics.

### Custom CNN — Confusion Matrix

| | Predicted Bird | Predicted Drone |
|---|---:|---:|
| Actual Bird | 107 | 14 |
| Actual Drone | 9 | 85 |

### MobileNetV2 — Confusion Matrix

| | Predicted Bird | Predicted Drone |
|---|---:|---:|
| Actual Bird | 96 | 25 |
| Actual Drone | 25 | 69 |

### Object Detection — YOLOv8n

| Metric | Result |
|---|---:|
| Precision | 97.40% |
| Recall | 97.90% |
| mAP@50 | 98.80% |
| mAP@50–95 | 76.80% |

YOLOv8n achieved strong detection results on the evaluated test dataset. The difference between mAP@50 and mAP@50–95 reflects the increased difficulty of achieving accurate bounding-box localization under stricter IoU thresholds.

## Model Comparison

The classification models were evaluated on the same test dataset.

The Custom CNN outperformed MobileNetV2 in accuracy, macro precision, macro recall, and macro F1-score in this experiment.

The results demonstrate that a custom architecture can perform competitively against a transfer learning approach on a particular dataset. However, these results do not establish that the custom CNN will generalize better to all aerial imagery.

## Application

A Streamlit-based application was developed to demonstrate the models.

The application provides:

- Image upload
- CNN-based image classification
- YOLOv8-based object detection
- Prediction confidence display
- Bounding-box visualization
- Adjustable detection confidence threshold

The classification and detection models run independently. As a result, their predictions may differ because they perform different tasks and use different model architectures.

## Visual Results

### Classification

#### Custom CNN

![CNN Accuracy](5.%20results/plots/cnn_accuracy.png)

![CNN Loss](5.%20results/plots/cnn_loss.png)

![CNN Confusion Matrix](5.%20results/plots/cnn_cm.png)

#### MobileNetV2

![MobileNet Accuracy](5.%20results/plots/mobilenet_accuracy.png)

![MobileNet Loss](5.%20results/plots/mobilenet_loss.png)

![MobileNet Confusion Matrix](5.%20results/plots/mobilenet_cm.png)

### Model Comparison

![Model Comparison](5.%20results/plots/model_comparison.png)

### YOLOv8n

![YOLOv8 Performance](5.%20results/plots/yolo_performance.png)

## Project Structure

aerial-object-classification-and-detection/
│
├── 1. dataset/                         [Not included in GitHub]
│
├── 2. notebooks/
│   └── 1. augmentation_testing.ipynb
│
├── 3. src/
│   ├── detection/
│   │   ├── dataset_check.py
│   │   ├── evaluate_yolo.py
│   │   ├── predict.py
│   │   ├── train_yolo.py
│   │   └── yolo_result_visualization.py
│   │
│   ├── models/
│   │   ├── cnn_model.py
│   │   ├── mobilenet_model.py
│   │   ├── predict_cnn.py
│   │   └── test_onnx_cnn.py
│   │
│   ├── preprocessing/
│   │   ├── dataset_augmentation.py
│   │   └── dataset_loader.py
│   │
│   ├── dataset_exploration.py
│   ├── detection_preview.py
│   ├── evaluation_cnn.py
│   ├── evaluation_mobilenet.py
│   ├── inference.py
│   ├── misclassified_analysis.py
│   ├── model_comparison.py
│   ├── results_visualization.py
│   ├── train_cnn.py
│   └── train_mobilenet.py
│
├── 4. models/
│   ├── best_mobilenet.keras
│   │
│   ├── classification/
│   │   └── bird_drone_cnn.onnx
│   │
│   └── detection/
│       ├── best.pt
│       └── yolov8n.pt
│
├── 5. results/
│   ├── detection/
│   │   └── predictions/
│   │       └── 0a7e246b483ed57b_jpg.rf.446903614d856f120545c0fc350c2209.jpg
│   │
│   ├── metrics/
│   │   ├── cnn_classification_report.txt
│   │   └── mobilenet_classification_report.txt
│   │
│   ├── plots/
│   │   ├── cnn_accuracy.png
│   │   ├── cnn_cm.png
│   │   ├── cnn_loss.png
│   │   ├── mobilenet_accuracy.png
│   │   ├── mobilenet_cm.png
│   │   ├── mobilenet_loss.png
│   │   ├── model_comparison.png
│   │   └── yolo_performance.png
│   │
│   ├── cnn_history.pkl
│   └── mobilenet_history.pkl
│
├── 6. app/
│   └── app.py
│
├── 7. screenshots/      
│   ├── app_initial_state.png   
│   ├── bird_high_confidence.png
│   ├── bird_low_confidence.png
│   ├── drone_high_confidence.png
│   └── drone_low_confidence.png    
│
├── .gitignore
├── packages.txt
├── requirements.txt
└── README.md

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/changingfuture/aerial-object-classification-and-detection.git
```

### 2. Navigate to the project directory

```bash
cd aerial-object-classification-and-detection
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

Activate it on Linux/macOS:

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

## Running the Application

Launch the Streamlit application from the project root:

```bash
python -m streamlit run "6. app/app.py"
```

Once launched, open the local URL displayed in the terminal, upload an image, and explore the classification and object detection results.

## Dataset

The project uses image datasets containing birds and drones for classification and object detection.

The classification dataset is organized into training, validation, and testing splits.

The object detection dataset contains images with bounding-box annotations for the Bird and Drone classes.

Datasets are not included in this repository.

To reproduce training and evaluation, download the corresponding datasets from their original sources and arrange them according to the directory structure expected by the project scripts.

Dataset sources and licensing information should be retained with the original dataset documentation.

## Limitations

- Model performance depends on the quality and diversity of the datasets.
- Performance on unseen environments may differ from the reported test results.
- Image classification produces an image-level prediction and does not localize objects.
- Object detection performance can be affected by object size, image quality, environmental conditions, and confidence thresholds.
- High evaluation scores do not guarantee reliable real-world performance.

## Future Improvements

- Expand the dataset with more diverse aerial imagery.
- Improve performance on difficult and ambiguous images.
- Explore additional architectures and training strategies.
- Optimize models for real-time and edge-device deployment.
- Improve robustness across different lighting, backgrounds, distances, and viewing angles.

## Acknowledgements

This project was developed as a learning experience in machine learning, computer vision, image classification, transfer learning, and object detection.

Special thanks to the developers and contributors of TensorFlow, Keras, Ultralytics, ONNX Runtime, Streamlit, and the dataset providers whose resources supported this project.

## Author

**Adil Ali**

B.S. Artificial Intelligence & Cybersecurity  
Indian Institute of Technology Patna

[GitHub](https://github.com/changingfuture) · [LinkedIn](https://linkedin.com/in/adilcodes)