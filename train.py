import os
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ==============================
# SETTINGS
# ==============================

DATASET_DIR = "dataset"
MODEL_DIR = "model"

IMG_SIZE = (224, 224)
BATCH_SIZE = 8
EPOCHS = 15

os.makedirs(MODEL_DIR, exist_ok=True)

# ==============================
# DATA GENERATOR
# ==============================

datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.2,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.15,
    horizontal_flip=True
)

train_data = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="training",
    shuffle=True
)

validation_data = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="validation",
    shuffle=False
)

print("\nClass mapping:")
print(train_data.class_indices)

# ==============================
# CNN MODEL
# ==============================

model = models.Sequential([
    layers.Input(shape=(224, 224, 3)),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D(),

    layers.Flatten(),

    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),

    layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ==============================
# CLASS WEIGHTS
# ==============================

fake_count = len(
    [f for f in os.listdir("dataset/Fake")
     if f.lower().endswith((".jpg", ".jpeg", ".png"))]
)

original_count = len(
    [f for f in os.listdir("dataset/Original")
     if f.lower().endswith((".jpg", ".jpeg", ".png"))]
)

total = fake_count + original_count

class_weight = {
    0: total / (2 * fake_count),
    1: total / (2 * original_count)
}

print("\nClass weights:")
print(class_weight)

# ==============================
# TRAIN
# ==============================

print("\nStarting AI training...\n")

history = model.fit(
    train_data,
    validation_data=validation_data,
    epochs=EPOCHS,
    class_weight=class_weight
)

# ==============================
# SAVE MODEL
# ==============================

model_path = os.path.join(
    MODEL_DIR,
    "fake_earbuds_model.keras"
)

model.save(model_path)

print("\n===================================")
print("AI TRAINING COMPLETE")
print("===================================")

print("\nModel saved at:")
print(model_path)

print("\nFinal training accuracy:",
      round(history.history["accuracy"][-1] * 100, 2), "%")

print("Final validation accuracy:",
      round(history.history["val_accuracy"][-1] * 100, 2), "%")