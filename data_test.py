import tkinter as tk
from tkinter import messagebox
import joblib
import pandas as pd

# Load trained Random Forest model, scaler, and encoders
model = joblib.load("breast_cancer_rf.pkl")
scaler = joblib.load("scaler.pkl")
encoders = joblib.load("encoders.pkl")
target_encoder = joblib.load("target_encoder.pkl")

# Features used
feature_names = ['Age', 'Menopause', 'Tumor Size (cm)', 'Inv-Nodes',
                 'Breast', 'Metastasis', 'Breast Quadrant', 'History']

# Predict function
def predict():
    try:
        # Collect user input
        data = {}
        for feature in feature_names:
            value = entries[feature].get()
            if value == "":
                messagebox.showerror("Error", f"Please enter {feature}")
                return
            data[feature] = value

        # Convert input to DataFrame
        df = pd.DataFrame([data])

        # Apply same encoders as training
        for col in df.columns:
            if col in encoders:
                df[col] = encoders[col].transform(df[col])
            else:
                df[col] = pd.to_numeric(df[col])

        # Scale features
        X_scaled = scaler.transform(df)

        # Predict
        prediction = model.predict(X_scaled)[0]
        result = target_encoder.inverse_transform([prediction])[0]

        messagebox.showinfo("Prediction Result", f"The patient is likely: {result}")

    except Exception as e:
        messagebox.showerror("Error", str(e))

# GUI window
root = tk.Tk()
root.title("Breast Cancer Prediction (Random Forest)")
root.geometry("450x550")

tk.Label(root, text="Enter Patient Details", font=("Arial", 14, "bold")).pack(pady=10)

# Input fields
entries = {}
for feature in feature_names:
    frame = tk.Frame(root)
    frame.pack(pady=5)
    tk.Label(frame, text=feature, width=20, anchor="w").pack(side="left")
    ent = tk.Entry(frame, width=20)
    ent.pack(side="left")
    entries[feature] = ent

# Predict button
tk.Button(root, text="Predict", command=predict,
          bg="green", fg="white", font=("Arial", 12)).pack(pady=20)

root.mainloop()
