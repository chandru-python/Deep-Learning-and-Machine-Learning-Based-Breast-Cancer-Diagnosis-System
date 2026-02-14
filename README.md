🧠 Hybrid Breast Cancer Detection and Prediction System

This project implements a hybrid artificial intelligence system for breast cancer detection using both Deep Learning (CNN) and Machine Learning (Random Forest). The CNN model analyzes medical images to classify malignant cases, while the Random Forest model predicts cancer status using structured clinical data. This combination improves prediction accuracy and reliability.

📌 Features

🧬 Image-based breast cancer classification using CNN

📊 Clinical data prediction using Random Forest

🔄 Automatic data preprocessing and normalization

💾 Model checkpoint saving and loading

📈 Training accuracy and loss visualization

⚡ Early stopping when target accuracy is reached

🧾 Saves trained model, scaler, and encoders

🏗️ Project Structure
project/
│
├── Malignant/                     # Image dataset folder
│   ├── class1/
│   ├── class2/
│
├── data/
│   └── breast-cancer-5000.csv    # Clinical dataset
│
├── best_cnn_model.h5             # Saved CNN model
├── breast_cancer_rf.pkl          # Saved Random Forest model
├── scaler.pkl                    # Feature scaler
├── encoders.pkl                  # Feature encoders
├── target_encoder.pkl            # Target encoder
│
├── cnn_train.py                  # CNN training script
├── rf_train.py                   # Random Forest training script
│
└── README.md

⚙️ Technologies Used

Python 3.8

TensorFlow / Keras

Scikit-learn

NumPy

Pandas

Matplotlib

Joblib

🧬 CNN Model (Image Classification)

The CNN model is used to classify breast cancer images.

Architecture

Conv2D (32 filters)

MaxPooling

Conv2D (64 filters)

MaxPooling

Conv2D (128 filters)

MaxPooling

Flatten

Dense (256 neurons)

Dropout (0.5)

Output layer (Softmax)

Features

Data augmentation

Early stopping at 80% validation accuracy

Best model saving

Accuracy and loss plotting

🌲 Random Forest Model (Clinical Data Prediction)

The Random Forest model predicts cancer status using structured clinical data.

Steps

Load dataset

Encode categorical features

Standardize features

Train Random Forest classifier

Evaluate accuracy

Save trained model and preprocessing tools

📊 Dataset
Image Dataset

Structure:

Malignant/
   benign/
   malignant/

Clinical Dataset

File:

data/breast-cancer-5000.csv


Contains features such as:

Age

Tumor size

Medical attributes

Cancer_Status (Target)

🚀 Installation
Step 1: Clone repository
git clone https://github.com/yourusername/breast-cancer-detection.git
cd breast-cancer-detection

Step 2: Install dependencies
pip install tensorflow scikit-learn pandas matplotlib joblib

▶️ How to Run
Train CNN Model
python cnn_train.py


Output:

best_cnn_model.h5

Train Random Forest Model
python rf_train.py


Output:

breast_cancer_rf.pkl
scaler.pkl
encoders.pkl
target_encoder.pkl

📈 Output Example
Validation Accuracy: 0.87
Random Forest Accuracy: 0.91

🎯 Applications

Medical diagnosis support

Cancer detection systems

Healthcare AI systems

Clinical decision support systems

🔮 Future Improvements

Add GUI using Flask or Streamlit

Combine CNN and Random Forest predictions

Use transfer learning (ResNet, EfficientNet)

Deploy as web application

👨‍💻 Author

Chandru

📜 License

This project is for educational and research purposes.
