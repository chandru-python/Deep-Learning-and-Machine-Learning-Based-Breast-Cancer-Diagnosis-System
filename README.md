# 🧠 Hybrid Breast Cancer Detection and Prediction System

This project implements a hybrid Artificial Intelligence system for breast cancer detection using both Deep Learning (CNN) and Machine Learning (Random Forest). The CNN model analyzes breast cancer medical images to classify them as benign or malignant, while the Random Forest model predicts cancer status using structured clinical data. This hybrid approach improves prediction accuracy, reliability, and overall performance by combining image-based and clinical data-based analysis.

---

## 📌 Features

- 🧬 Image-based breast cancer classification using CNN  
- 📊 Clinical data prediction using Random Forest  
- 🔄 Automatic data preprocessing and normalization  
- 💾 Model checkpoint saving and loading  
- 📈 Training accuracy and loss visualization  
- ⚡ Early stopping to prevent overfitting  
- 🧾 Saves trained model, scaler, and encoders  
- 🧠 Hybrid AI system combining Deep Learning and Machine Learning  

---

## 🏗️ Project Structure

```
project/
│
├── Malignant/                  # Image dataset folder
│   ├── benign/
│   └── malignant/
│
├── data/
│   └── breast-cancer-5000.csv # Clinical dataset
│
├── best_cnn_model.h5          # Saved CNN model
├── breast_cancer_rf.pkl       # Saved Random Forest model
├── scaler.pkl                 # Feature scaler
├── encoders.pkl               # Feature encoders
├── target_encoder.pkl         # Target encoder
│
├── cnn_train.py               # CNN training script
├── rf_train.py                # Random Forest training script
│
└── README.md                  # Project documentation
```

---

## ⚙️ Technologies Used

- Python 3.8+
- TensorFlow / Keras
- Scikit-learn
- NumPy
- Pandas
- Matplotlib
- Joblib

---

## 🧬 CNN Model – Image Classification

The Convolutional Neural Network (CNN) model is used to classify breast cancer images into benign or malignant categories. CNN automatically extracts important features from medical images and learns patterns that indicate cancer presence.

### CNN Architecture

- Conv2D Layer (32 filters, ReLU activation)
- MaxPooling Layer
- Conv2D Layer (64 filters, ReLU activation)
- MaxPooling Layer
- Conv2D Layer (128 filters, ReLU activation)
- MaxPooling Layer
- Flatten Layer
- Dense Layer (256 neurons, ReLU activation)
- Dropout Layer (0.5)
- Output Layer (Softmax activation)

### CNN Features

- Image preprocessing and normalization
- Automatic feature extraction
- Early stopping to prevent overfitting
- Best model saving using checkpoint
- Training accuracy and loss visualization

---

## 🌲 Random Forest Model – Clinical Data Prediction

The Random Forest model predicts breast cancer status using structured clinical data. Random Forest is an ensemble machine learning algorithm that combines multiple decision trees to improve prediction accuracy and reduce overfitting.

### Random Forest Workflow

- Load clinical dataset
- Handle missing values
- Encode categorical features
- Normalize features using StandardScaler
- Train Random Forest classifier
- Evaluate model accuracy
- Save trained model and preprocessing tools

---

## 📊 Dataset

### Image Dataset

Location:
```
Malignant/
```

Structure:
```
Malignant/
├── benign/
└── malignant/
```

Contains breast cancer medical images used for CNN training.

---

### Clinical Dataset

File:
```
data/breast-cancer-5000.csv
```

Contains features such as:

- Age
- Tumor Size
- Medical Attributes
- Cancer_Status (Target Variable)

Used for training Random Forest model.

---

## 🚀 Installation

### Step 1: Clone Repository

```bash
git clone https://github.com/yourusername/breast-cancer-detection.git
cd breast-cancer-detection
```

### Step 2: Install Required Libraries

```bash
pip install tensorflow scikit-learn pandas numpy matplotlib joblib
```

---

## ▶️ How to Run

### Train CNN Model

```bash
python cnn_train.py
```

Output generated:

```
best_cnn_model.h5
```

---

### Train Random Forest Model

```bash
python rf_train.py
```

Output generated:

```
breast_cancer_rf.pkl
scaler.pkl
encoders.pkl
target_encoder.pkl
```

---

## 📈 Example Output

```
CNN Validation Accuracy: 87%

Random Forest Accuracy: 91%
```

---

## 🎯 Applications

- Breast cancer detection systems
- Medical diagnosis support tools
- Healthcare AI applications
- Clinical decision support systems
- Medical research and academic projects

---

## 🔮 Future Improvements

- Add graphical user interface using Flask or Streamlit
- Combine CNN and Random Forest predictions into hybrid output
- Use advanced models like ResNet, EfficientNet
- Deploy as web application
- Add real-time prediction functionality

---

## 👨‍💻 Author

Chandru  
AI & Machine Learning Developer  

GitHub: https://github.com/chandru-python

---

## 📜 License

This project is intended for educational and research purposes only.

---

## ⭐ Support

If you found this project useful, please consider giving it a star on GitHub.
