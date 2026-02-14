from flask import Flask, render_template, request, redirect, url_for, flash, session
import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import joblib
import pandas as pd
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
import sqlite3

app = Flask(__name__)
app.secret_key = "supersecretkey"

# ---------------------- CONFIG ----------------------
# ---------------------- CONFIG ----------------------
UPLOAD_FOLDER = os.path.join("static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


# ---------- General CNN Prediction ----------
IMG_WIDTH, IMG_HEIGHT = 224, 224
CNN_MODEL_PATH = "cnn_model.h5"
dataset_dir = "./dataset"  # folder with subfolders as classes
cnn_model = load_model(CNN_MODEL_PATH)
# Get class labels automatically from dataset_dir
general_class_labels = sorted([f for f in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, f))])

# ---------- Stage Prediction CNN ----------
STAGE_MODEL_PATH = "best_cnn_model.h5"
stage_model = load_model(STAGE_MODEL_PATH)
stage_class_labels = {0: "stage1", 1: "stage2", 2: "stage3"}

# ---------- Random Forest Data Prediction ----------
rf_model = joblib.load("breast_cancer_rf.pkl")
scaler = joblib.load("scaler.pkl")
encoders = joblib.load("encoders.pkl")
target_encoder = joblib.load("target_encoder.pkl")
feature_names = ['Age', 'Menopause', 'Tumor Size (cm)', 'Inv-Nodes',
                 'Breast', 'Metastasis', 'Breast Quadrant', 'History']


# ==========================
# SQLite3 Database
# ==========================
DB_NAME = "users.db"

def get_db_connection():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    return conn

# Create table if not exists
with get_db_connection() as conn:
    conn.execute('''CREATE TABLE IF NOT EXISTS users (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT NOT NULL,
                        email TEXT UNIQUE NOT NULL,
                        phone TEXT,
                        password TEXT NOT NULL
                    )''')
    conn.commit()

# ==========================
# Routes
# ==========================
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form["name"]
        email = request.form["email"]
        phone = request.form["phone"]
        password = request.form["password"]
        hashed_password = generate_password_hash(password)

        try:
            conn = get_db_connection()
            conn.execute("INSERT INTO users (name, email, phone, password) VALUES (?, ?, ?, ?)",
                         (name, email, phone, hashed_password))
            conn.commit()
            conn.close()
            flash("Registration successful! Please login.", "success")
            return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            flash("Email already registered.", "danger")

    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form["email"]
        password = request.form["password"]

        conn = get_db_connection()
        user = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        conn.close()

        if user and check_password_hash(user["password"], password):
            session["user"] = {
                "id": user["id"],
                "name": user["name"],
                "email": user["email"]
            }
            flash("Login successful!", "success")
            return redirect(url_for("index"))
        else:
            flash("Invalid credentials.", "danger")
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    flash("Logged out successfully.", "info")
    return redirect(url_for("index"))

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/contact")
def contact():
    return render_template("contact.html")

@app.route("/checkhmt")
def checkhmt():
    return render_template("checkhmt.html")



# ---------- General Prediction ----------
@app.route("/predict", methods=["GET", "POST"])
def predict():
    general_class = None
    general_conf = None
    uploaded_image = None

    if request.method == "POST":
        if 'image' not in request.files:
            flash("No file part", "danger")
            return redirect(request.url)
        file = request.files['image']
        if file.filename == "":
            flash("No file selected", "danger")
            return redirect(request.url)
        if file:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            img = image.load_img(filepath, target_size=(IMG_WIDTH, IMG_HEIGHT))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = img_array / 255.0

            preds = cnn_model.predict(img_array)
            general_class = general_class_labels[np.argmax(preds)]
            general_conf = np.max(preds) * 100

            uploaded_image = filename   # Save filename to display

    return render_template(
        "predict.html",
        general_class=general_class,
        general_conf=general_conf,
        uploaded_image=uploaded_image
    )

# ---------- Stage Prediction ----------
@app.route("/stage", methods=["GET", "POST"])
def stage_check():
    stage_class = None
    stage_conf = None
    uploaded_image = None

    if request.method == "POST":
        if 'image' not in request.files:
            flash("No file part", "danger")
            return redirect(request.url)
        file = request.files['image']
        if file.filename == "":
            flash("No file selected", "danger")
            return redirect(request.url)
        if file:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            # Save filename for preview
            uploaded_image = filename

            img = image.load_img(filepath, target_size=(IMG_WIDTH, IMG_HEIGHT))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = img_array / 255.0

            preds = stage_model.predict(img_array)
            stage_class = stage_class_labels[np.argmax(preds)]
            stage_conf = round(np.max(preds) * 100, 2)

    return render_template(
        "stage.html",
        stage_class=stage_class,
        stage_conf=stage_conf,
        uploaded_image=uploaded_image
    )



# ---------- Data Prediction ----------
@app.route("/data", methods=["GET", "POST"])
def data_check():
    result = None
    if request.method == "POST":
        try:
            data_input = {}
            for feature in feature_names:
                value = request.form.get(feature)
                if value is None or value.strip() == "":
                    flash(f"Please enter {feature}", "danger")
                    return redirect(request.url)
                data_input[feature] = value

            df = pd.DataFrame([data_input])

            # Encode categorical features
            for col in df.columns:
                if col in encoders:
                    df[col] = encoders[col].transform(df[col])
                else:
                    df[col] = pd.to_numeric(df[col])

            # Scale
            X_scaled = scaler.transform(df)

            # Predict
            prediction = rf_model.predict(X_scaled)[0]
            result = target_encoder.inverse_transform([prediction])[0]

        except Exception as e:
            flash(str(e), "danger")

    return render_template("data.html", feature_names=feature_names, result=result)


# ---------------------- RUN APP ----------------------
if __name__ == "__main__":
    app.run(debug=True)
