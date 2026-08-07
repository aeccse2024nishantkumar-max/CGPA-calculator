# ============================================================
# BRAIN TUMOR DETECTION - LIGHTWEIGHT ML PROJECT
# No TensorFlow required
# ============================================================

# Install only lightweight packages if missing
import sys
import subprocess
import importlib

packages = {
    "numpy": "numpy",
    "PIL": "pillow",
    "sklearn": "scikit-learn",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "joblib": "joblib"
}

for module, package in packages.items():
    try:
        importlib.import_module(module)
    except ImportError:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", package]
        )


# -----------------------------
# IMPORT LIBRARIES
# -----------------------------

import os
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from PIL import Image, ImageDraw, ImageFilter

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)


# -----------------------------
# SETTINGS
# -----------------------------

random.seed(42)
np.random.seed(42)

IMG_SIZE = 64
NUMBER_OF_IMAGES = 1000

MODEL_PATH = "brain_tumor_random_forest.pkl"


# -----------------------------
# SYNTHETIC MRI GENERATOR
# -----------------------------

def generate_brain_image(tumor=False):

    image = Image.new(
        "L",
        (IMG_SIZE, IMG_SIZE),
        10
    )

    draw = ImageDraw.Draw(image)

    # Brain shape
    draw.ellipse(
        [5, 5, IMG_SIZE - 5, IMG_SIZE - 5],
        fill=100
    )

    # Brain texture
    for _ in range(80):

        x = random.randint(10, 53)
        y = random.randint(10, 53)

        radius = random.randint(1, 3)

        brightness = random.randint(
            30,
            100
        )

        draw.ellipse(
            [
                x - radius,
                y - radius,
                x + radius,
                y + radius
            ],
            fill=brightness
        )

    # Brain center structure
    draw.line(
        [IMG_SIZE // 2, 10,
         IMG_SIZE // 2, IMG_SIZE - 10],
        fill=130,
        width=1
    )

    # Tumor
    if tumor:

        x = random.randint(
            18,
            45
        )

        y = random.randint(
            18,
            45
        )

        radius = random.randint(
            5,
            9
        )

        # Tumor outer region
        draw.ellipse(
            [
                x - radius,
                y - radius,
                x + radius,
                y + radius
            ],
            fill=210
        )

        # Tumor center
        draw.ellipse(
            [
                x - 3,
                y - 3,
                x + 3,
                y + 3
            ],
            fill=255
        )

    # Noise
    array = np.array(
        image
    ).astype(
        np.float32
    )

    noise = np.random.normal(
        0,
        10,
        array.shape
    )

    array = np.clip(
        array + noise,
        0,
        255
    )

    image = Image.fromarray(
        array.astype(
            np.uint8
        )
    )

    image = image.filter(
        ImageFilter.GaussianBlur(
            0.7
        )
    )

    return image


# -----------------------------
# GENERATE DATASET
# -----------------------------

print("=" * 60)
print("BRAIN TUMOR DETECTION PROJECT")
print("=" * 60)

print("\nGenerating synthetic MRI-like dataset...")

X = []
y = []

images_for_display = []
labels_for_display = []

for i in range(NUMBER_OF_IMAGES):

    # Balanced dataset
    tumor = i % 2 == 0

    image = generate_brain_image(
        tumor=tumor
    )

    array = np.array(
        image
    )

    # Normalize
    array = array / 255.0

    # Flatten image
    features = array.flatten()

    X.append(
        features
    )

    y.append(
        int(tumor)
    )

    # Save examples
    if i < 10:

        images_for_display.append(
            image
        )

        labels_for_display.append(
            "Tumor"
            if tumor
            else "No Tumor"
        )


X = np.array(X)

y = np.array(y)

print(
    "Dataset created successfully!"
)

print(
    "Total images:",
    len(X)
)

print(
    "Features per image:",
    X.shape[1]
)


# -----------------------------
# DISPLAY SAMPLE IMAGES
# -----------------------------

fig, axes = plt.subplots(
    2,
    5,
    figsize=(12, 5)
)

for i, ax in enumerate(
    axes.flat
):

    ax.imshow(
        images_for_display[i],
        cmap="gray"
    )

    ax.set_title(
        labels_for_display[i]
    )

    ax.axis("off")

plt.suptitle(
    "Synthetic Brain MRI-like Images",
    fontsize=15
)

plt.tight_layout()

plt.show()


# -----------------------------
# TRAIN TEST SPLIT
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42,

    stratify=y
)


print(
    "\nTraining samples:",
    len(X_train)
)

print(
    "Testing samples:",
    len(X_test)
)


# -----------------------------
# MACHINE LEARNING MODEL
# -----------------------------

print(
    "\nTraining Random Forest model..."
)

model = RandomForestClassifier(

    n_estimators=150,

    max_depth=20,

    random_state=42,

    n_jobs=-1
)

model.fit(
    X_train,
    y_train
)

print(
    "Training completed!"
)


# -----------------------------
# PREDICTION
# -----------------------------

y_pred = model.predict(
    X_test
)


# -----------------------------
# ACCURACY
# -----------------------------

accuracy = accuracy_score(
    y_test,
    y_pred
)

print(
    "\nModel Accuracy:",
    f"{accuracy * 100:.2f}%"
)


# -----------------------------
# CLASSIFICATION REPORT
# -----------------------------

print(
    "\nClassification Report:"
)

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "No Tumor",
            "Tumor"
        ]
    )
)


# -----------------------------
# CONFUSION MATRIX
# -----------------------------

cm = confusion_matrix(
    y_test,
    y_pred
)

plt.figure(
    figsize=(7, 6)
)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=[
        "No Tumor",
        "Tumor"
    ],
    yticklabels=[
        "No Tumor",
        "Tumor"
    ]
)

plt.xlabel(
    "Predicted"
)

plt.ylabel(
    "Actual"
)

plt.title(
    "Brain Tumor Detection - Confusion Matrix"
)

plt.show()


# -----------------------------
# RANDOM NEW SCAN
# -----------------------------

def predict_random_scan():

    actual_tumor = random.choice(
        [True, False]
    )

    image = generate_brain_image(
        tumor=actual_tumor
    )

    array = np.array(
        image
    ) / 255.0

    features = array.flatten()

    features = features.reshape(
        1,
        -1
    )

    prediction = model.predict(
        features
    )[0]

    probability = model.predict_proba(
        features
    )[0]

    if prediction == 1:

        result = "TUMOR"

        confidence = (
            probability[1] * 100
        )

    else:

        result = "NO TUMOR"

        confidence = (
            probability[0] * 100
        )

    plt.figure(
        figsize=(6, 6)
    )

    plt.imshow(
        image,
        cmap="gray"
    )

    plt.axis("off")

    plt.title(
        "Prediction: "
        + result
        + "\nConfidence: "
        + f"{confidence:.2f}%"
    )

    plt.show()

    print(
        "\nSynthetic actual class:",
        "TUMOR"
        if actual_tumor
        else "NO TUMOR"
    )

    print(
        "Model prediction:",
        result
    )

    print(
        f"Confidence: {confidence:.2f}%"
    )


print(
    "\nGenerating random scan..."
)

predict_random_scan()


# -----------------------------
# SAVE MODEL
# -----------------------------

joblib.dump(
    model,
    MODEL_PATH
)

print(
    "\nModel saved successfully!"
)

print(
    "File:",
    MODEL_PATH
)


# -----------------------------
# PROJECT SUMMARY
# -----------------------------

print("\n" + "=" * 60)

print(
    "PROJECT COMPLETED SUCCESSFULLY"
)

print("=" * 60)

print(
    "Project       : Brain Tumor Detection"
)

print(
    "Algorithm     : Random Forest"
)

print(
    "Dataset       : Synthetic MRI-like images"
)

print(
    "Classes       : No Tumor / Tumor"
)

print(
    "Accuracy      :",
    f"{accuracy * 100:.2f}%"
)

print(
    "Model File    :",
    MODEL_PATH
)

print("=" * 60)

print(
    "\nNOTE:"
)

print(
    "The generated images are artificial."
)

print(
    "This project is for educational/demo purposes"
)

print(
    "and must NOT be used for medical diagnosis."
)
