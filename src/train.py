"""Facial emotion recognition on FER-2013 with a VGG-style CNN trained from scratch.

Splits follow the official protocol: Training (28,709) -> train, PublicTest (3,589) -> validation,
PrivateTest (3,589) -> final test.
usage: python src/train.py --data path/to/fer2013_parquets --out results
"""
import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

from evaluate_utils import save_confusion_matrix, save_history_plot, save_metrics, save_sample_predictions

CLASSES = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
SEED = 42


def load_split(path: Path):
    df = pd.read_parquet(path)
    x = np.stack([np.array(Image.open(io.BytesIO(r["bytes"])).convert("L").resize((48, 48))) for r in df["image"]])
    return x[..., None].astype("float32") / 255.0, df["label"].to_numpy()


def conv_block(x, filters, drop):
    for _ in range(2):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    return tf.keras.layers.Dropout(drop)(x)


def build_model():
    inputs = tf.keras.Input((48, 48, 1))
    x = tf.keras.layers.RandomFlip("horizontal")(inputs)
    x = tf.keras.layers.RandomRotation(0.06)(x)
    x = tf.keras.layers.RandomZoom(0.1)(x)
    x = tf.keras.layers.RandomTranslation(0.08, 0.08)(x)
    for f, d in [(64, 0.25), (128, 0.25), (256, 0.3), (512, 0.35)]:
        x = conv_block(x, f, d)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    outputs = tf.keras.layers.Dense(len(CLASSES), activation="softmax")(x)
    return tf.keras.Model(inputs, outputs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()
    tf.keras.utils.set_random_seed(SEED)
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    x_tr, y_tr = load_split(data / "train.parquet")
    x_va, y_va = load_split(data / "publicTest.parquet")
    x_te, y_te = load_split(data / "privateTest.parquet")
    print("train/val/test:", len(x_tr), len(x_va), len(x_te))

    # Class weights counter the heavy imbalance (e.g. Disgust is ~1.5% of training data).
    counts = np.bincount(y_tr, minlength=len(CLASSES))
    class_weight = {i: float(len(y_tr) / (len(CLASSES) * c)) for i, c in enumerate(counts)}

    model = build_model()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=8, restore_best_weights=True),
    ]
    t0 = time.time()
    hist = model.fit(x_tr, y_tr, validation_data=(x_va, y_va), epochs=args.epochs, batch_size=args.batch,
                     class_weight=class_weight, callbacks=callbacks, verbose=2)
    train_minutes = round((time.time() - t0) / 60, 1)

    y_pred = model.predict(x_te, verbose=0).argmax(1)
    save_history_plot(hist, out / "training_curves.png")
    save_confusion_matrix(y_te, y_pred, CLASSES, out / "confusion_matrix.png", normalize=True)
    save_sample_predictions(x_te, y_te, y_pred, CLASSES, out / "sample_predictions.png", gray=True)
    save_metrics(y_te, y_pred, CLASSES, out / "metrics.json", extra={
        "model": "VGG-style CNN (4 conv blocks 64-512, BatchNorm, Dropout, GAP) trained from scratch",
        "test_split": "FER-2013 PrivateTest", "validation_split": "FER-2013 PublicTest",
        "epochs_run": len(hist.history["loss"]),
        "best_val_accuracy": round(max(hist.history["val_accuracy"]), 4),
        "class_weighting": True, "train_minutes_cpu": train_minutes,
    })
    model.save(out / "fer2013_cnn.keras")
    (out / "class_names.json").write_text(json.dumps(CLASSES))


if __name__ == "__main__":
    main()
