import tkinter as tk
from tkinter import filedialog
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# ==========================
# Parameters
# ==========================
img_width, img_height = 224, 224
model_path = "best_cnn_model.h5"

# ==========================
# Load Best Model
# ==========================
model = load_model(model_path)

# Get class labels from training
# (ensure you save train_generator.class_indices during training)
class_labels = {0: "stage1", 1: "stage2", 2: "stage3"}

# ==========================
# File Dialog for User Input
# ==========================
root = tk.Tk()
root.withdraw()  # hide main window
file_path = filedialog.askopenfilename(
    title="Select an image to classify",
    filetypes=[("Image files", "*.jpg;*.jpeg;*.png")]
)

if file_path:
    print(f"\n📂 Selected file: {file_path}")

    # ==========================
    # Preprocess Image
    # ==========================
    img = image.load_img(file_path, target_size=(img_width, img_height))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0  # normalize like training

    # ==========================
    # Predict
    # ==========================
    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions, axis=1)[0]
    confidence = np.max(predictions)

    print(f"✅ Predicted class: {class_labels[predicted_class]}")
else:
    print("❌ No file selected.")
