#........................
# Python 3.8
#........................
import os
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, Callback

# ==========================
# Parameters
# ==========================
img_width, img_height = 224, 224
batch_size = 16   # since you have small dataset, use small batch size
epochs = 50
learning_rate = 0.0001
dataset_dir = "./Malignant"

# ==========================
# Custom EarlyStopping Callback (stop if val_acc >= 0.80)
# ==========================
class AccuracyThresholdCallback(Callback):
    def __init__(self, threshold=0.80):
        super().__init__()
        self.threshold = threshold

    def on_epoch_end(self, epoch, logs=None):
        val_acc = logs.get("val_accuracy")
        if val_acc is not None and val_acc >= self.threshold:
            print(f"\n✅ Validation accuracy {val_acc:.4f} reached threshold {self.threshold:.2f}, stopping training.")
            self.model.stop_training = True

# ==========================
# Data Generators
# ==========================
datagen = ImageDataGenerator(
    rescale=1.0/255,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    validation_split=0.2
)

train_generator = datagen.flow_from_directory(
    dataset_dir,
    target_size=(img_width, img_height),
    batch_size=batch_size,
    class_mode="categorical",
    subset="training"
)

val_generator = datagen.flow_from_directory(
    dataset_dir,
    target_size=(img_width, img_height),
    batch_size=batch_size,
    class_mode="categorical",
    subset="validation"
)

# ==========================
# CNN Model (from scratch)
# ==========================
model = Sequential([
    Conv2D(32, (3, 3), activation="relu", input_shape=(img_width, img_height, 3)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(256, activation="relu"),
    Dropout(0.5),
    Dense(train_generator.num_classes, activation="softmax")
])

model.compile(
    optimizer=Adam(learning_rate=learning_rate),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# ==========================
# Checkpoint (save best model)
# ==========================
checkpoint = ModelCheckpoint(
    "best_cnn_model.h5",
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

# ==========================
# Train Model (with EarlyStopping)
# ==========================
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=epochs,
    callbacks=[checkpoint, AccuracyThresholdCallback(threshold=0.80)],
    verbose=1
)

# ==========================
# Load and Display Best Model
# ==========================
best_model = load_model("best_cnn_model.h5")
loss, acc = best_model.evaluate(val_generator, verbose=0)
print(f"\n✅ Best saved model validation accuracy: {acc:.4f}")

# ==========================
# Plot Training Graphs
# ==========================
plt.plot(history.history["accuracy"], label="train_acc")
plt.plot(history.history["val_accuracy"], label="val_acc")
plt.legend()
plt.title("Model Accuracy")
plt.show()

plt.plot(history.history["loss"], label="train_loss")
plt.plot(history.history["val_loss"], label="val_loss")
plt.legend()
plt.title("Model Loss")
plt.show()
