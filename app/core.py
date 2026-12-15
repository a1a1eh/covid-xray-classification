"""Shared paths, data loading, model loading and Grad-CAM for the Streamlit app.

The image loading follows load_region() in the notebooks exactly, so the app feeds the
models the same inputs they were trained and tested on. Nothing is trained here.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "COVID-19_Radiography_Dataset"
MODELS_DIR = ROOT / "models"
ASSETS = Path(__file__).resolve().parent / "assets"

CLASS_NAMES = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]
GROUPS = [
    "COVID sources (mixed) | COVID",
    "RSNA | Lung_Opacity",
    "RSNA | Normal",
    "Kermany | Normal",
    "Kermany | Viral Pneumonia",
]
IMAGE_SIZE = 224

# Demo models: label -> (file, input region)
DEMO_MODELS = {
    "Box (main model)": ("densenet_box_full_phase2_best.keras", "box"),
    "Lungs only": ("densenet_lungs_full_phase2_best.keras", "lungs"),
    "Whole image": ("densenet_whole_full_phase2_best.keras", "whole"),
    "No lungs (control)": ("densenet_no_lungs_full_phase2_best.keras", "no_lungs"),
    "No box (control)": ("densenet_no_box_full_phase2_best.keras", "no_box"),
}

# Training histories: label -> list of history files (phase 1, phase 2)
HISTORIES = {
    "Small CNN (box)": ["small_cnn_history.json"],
    "DenseNet, box (main)": ["densenet_box_phase1_history.json", "densenet_box_full_phase2_history.json"],
    "DenseNet, lungs only": ["densenet_lungs_phase1_history.json", "densenet_lungs_full_phase2_history.json"],
    "DenseNet, whole image": ["densenet_whole_phase1_history.json", "densenet_whole_full_phase2_history.json"],
    "DenseNet, no lungs": ["densenet_no_lungs_phase1_history.json", "densenet_no_lungs_full_phase2_history.json"],
    "DenseNet, no box": ["densenet_no_box_phase1_history.json", "densenet_no_box_full_phase2_history.json"],
}


def asset(name):
    """Path of a figure in app/assets."""
    return str(ASSETS / name)


@st.cache_data
def load_splits():
    """splits.csv with image and mask paths and the class number."""
    df = pd.read_csv(ROOT / "splits.csv")
    df["path"] = [str(DATA_DIR / c / "images" / f"{n}.png") for c, n in zip(df["class"], df["image_name"])]
    df["mask_path"] = [str(DATA_DIR / c / "masks" / f"{n}.png") for c, n in zip(df["class"], df["image_name"])]
    df["label"] = df["class"].map({name: i for i, name in enumerate(CLASS_NAMES)})
    return df


def data_available():
    """True when the dataset folder and splits.csv are present."""
    return DATA_DIR.is_dir() and (ROOT / "splits.csv").exists()


@st.cache_data
def load_history(label):
    """Training history of one model, phases joined, with the epoch where phase 2 starts (or None)."""
    parts = [json.loads((MODELS_DIR / f).read_text()) for f in HISTORIES[label]]
    joined = {k: sum((p[k] for p in parts), []) for k in parts[0]}
    phase2_start = len(parts[0]["loss"]) + 1 if len(parts) > 1 else None
    return joined, phase2_start


def read_gray(path):
    """An image file as a 2D uint8 array."""
    return np.array(Image.open(path).convert("L"))


# ---------- TensorFlow part (imported only when needed) ----------

def _tf():
    import tensorflow as tf
    return tf


def load_region(path, mask_path, region):
    """Same as load_region() in the notebooks: grayscale, region, 224x224, values 0 to 1. Returns (224, 224, 1)."""
    tf = _tf()
    image = tf.io.decode_png(tf.io.read_file(path), channels=1)
    image = tf.cast(image, tf.float32) / 255.0
    mask = tf.io.decode_png(tf.io.read_file(mask_path), channels=1)
    mask = tf.image.resize(mask, tf.shape(image)[:2], method="nearest")[:, :, 0] > 127

    if region == "lungs":
        image = image * tf.cast(mask, tf.float32)[:, :, None]
    if region == "no_lungs":
        image = image * tf.cast(tf.logical_not(mask), tf.float32)[:, :, None]
    if region in ("lungs", "box", "no_box"):
        rows = tf.where(tf.reduce_any(mask, axis=1))[:, 0]
        cols = tf.where(tf.reduce_any(mask, axis=0))[:, 0]
        r0, r1 = tf.reduce_min(rows), tf.reduce_max(rows) + 1
        c0, c1 = tf.reduce_min(cols), tf.reduce_max(cols) + 1
        if region == "no_box":
            r = tf.range(tf.shape(image)[0], dtype=r0.dtype)
            c = tf.range(tf.shape(image)[1], dtype=c0.dtype)
            in_box = tf.logical_and(((r >= r0) & (r < r1))[:, None], ((c >= c0) & (c < c1))[None, :])
            image = image * tf.cast(tf.logical_not(in_box), tf.float32)[:, :, None]
        else:
            image = image[r0:r1, c0:c1]

    image = tf.image.resize(image, (IMAGE_SIZE, IMAGE_SIZE), method="bilinear", antialias=True)
    return image.numpy()


def lung_mask_in_input(path, mask_path, region):
    """Lung mask (224x224, 0/1) in the frame of the model input, and the lung-box mask for whole-image inputs."""
    image = read_gray(path)
    mask = np.array(Image.open(mask_path).convert("L").resize(image.shape[::-1], Image.NEAREST)) > 127
    rows, cols = np.where(mask.any(axis=1))[0], np.where(mask.any(axis=0))[0]
    box = np.zeros_like(mask)
    box[rows.min():rows.max() + 1, cols.min():cols.max() + 1] = True
    if region in ("lungs", "box"):
        mask = mask[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
        box = np.ones_like(mask)

    def resize(m):
        return np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((IMAGE_SIZE, IMAGE_SIZE), Image.NEAREST)) > 127

    return resize(mask), resize(box)


def build_densenet():
    """Same architecture as build_model() in 05_transfer to 08b_no_box_control (no ImageNet download needed)."""
    import keras
    from keras import layers
    augment = keras.Sequential(
        [
            layers.RandomRotation(factor=5 / 360, fill_mode="constant", fill_value=0.0),
            layers.RandomZoom(height_factor=(0.0, 0.05), fill_mode="constant", fill_value=0.0),
            layers.RandomBrightness(factor=0.1, value_range=(0.0, 1.0)),
        ],
        name="augmentation",
    )
    base = keras.applications.DenseNet121(include_top=False, weights=None, input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
    inputs = keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 1))
    x = augment(inputs)
    x = layers.Concatenate(axis=-1)([x, x, x])
    x = layers.Normalization(mean=[0.485, 0.456, 0.406], variance=[0.229**2, 0.224**2, 0.225**2])(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(len(CLASS_NAMES), activation="softmax")(x)
    return keras.Model(inputs, outputs)


@st.cache_resource(show_spinner="Loading model ...")
def load_model(file):
    """A trained model and a second model that returns DenseNet121's last feature maps (for Grad-CAM)."""
    import keras
    try:
        model = keras.models.load_model(MODELS_DIR / file, compile=False)
    except (TypeError, ValueError):
        # Older Keras versions cannot read the config saved by Keras 3.13 on Kaggle:
        # rebuild the same architecture and read only the weights from the file
        model = build_densenet()
        model.load_weights(MODELS_DIR / file)
    concat = next(layer for layer in model.layers if isinstance(layer, keras.layers.Concatenate))
    norm = next(layer for layer in model.layers if isinstance(layer, keras.layers.Normalization))
    base = next(layer for layer in model.layers if layer.name.startswith("densenet121"))
    inputs = keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 1))
    feature_model = keras.Model(inputs, base(norm(concat([inputs, inputs, inputs])), training=False))
    return model, feature_model


@st.cache_data(show_spinner=False, max_entries=200)
def predict_with_gradcam(model_label, path, mask_path):
    """Class probabilities, model input and Grad-CAM heatmap (for the predicted class) of one image."""
    tf = _tf()
    file, region = DEMO_MODELS[model_label]
    model, feature_model = load_model(file)
    image = load_region(path, mask_path, region)
    probs = model(image[None], training=False).numpy()[0]
    pred = int(probs.argmax())

    dense = model.layers[-1]
    with tf.GradientTape() as tape:
        maps = feature_model(image[None], training=False)
        tape.watch(maps)
        logits = tf.reduce_mean(maps, axis=(1, 2)) @ dense.kernel + dense.bias
        score = logits[0, pred]
    grads = tape.gradient(score, maps)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(maps * weights, axis=-1))[0]
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    cam = tf.image.resize(cam[..., None], (IMAGE_SIZE, IMAGE_SIZE), method="bilinear")[..., 0].numpy()
    return probs, image[:, :, 0], cam


def overlay_figure(image, cam, lungs, box=None, title=None):
    """Matplotlib figure: input image, Grad-CAM heat, lung outline (white) and box (cyan)."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.2, 3.2))
    ax.imshow(image, cmap="gray", vmin=0, vmax=1)
    if cam is not None:
        ax.imshow(cam, cmap="jet", alpha=0.4, vmin=0, vmax=1)
    ax.contour(lungs.astype(float), levels=[0.5], colors="white", linewidths=0.8)
    if box is not None and not box.all():
        ax.contour(box.astype(float), levels=[0.5], colors="cyan", linewidths=0.8)
    if title:
        ax.set_title(title, fontsize=9)
    ax.axis("off")
    fig.tight_layout(pad=0.2)
    return fig
