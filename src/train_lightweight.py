from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import certifi
import numpy as np
import pandas as pd

os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())

import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "tpu-getting-started"
MODEL_DIR = PROJECT_ROOT / "models"
SUBMISSION_DIR = PROJECT_ROOT / "submissions"

IMAGE_SIZE = 192
NUM_CLASSES = 104


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a lightweight flower classifier and create a Kaggle submission."
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--max-train-steps",
        type=int,
        default=120,
        help="Limit training steps for a quick local baseline. Use 0 for all data.",
    )
    parser.add_argument(
        "--max-val-steps",
        type=int,
        default=40,
        help="Limit validation steps for a quick local baseline. Use 0 for all data.",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--weights",
        choices=("imagenet", "none"),
        default="imagenet",
        help="Use pretrained ImageNet weights, or 'none' to avoid downloading weights.",
    )
    parser.add_argument(
        "--create-submission",
        action="store_true",
        help="Predict the test set and write submissions/submission.csv after training.",
    )
    return parser.parse_args()


def list_tfrecords(split: str) -> list[str]:
    paths = sorted((DATA_ROOT / f"tfrecords-jpeg-{IMAGE_SIZE}x{IMAGE_SIZE}" / split).glob("*.tfrec"))
    if not paths:
        raise FileNotFoundError(f"No TFRecords found for split '{split}' under {DATA_ROOT}")
    return [str(path) for path in paths]


def count_examples(paths: list[str]) -> int:
    total = 0
    for path in paths:
        # Kaggle filenames look like 00-192x192-798.tfrec, where the last number is count.
        total += int(Path(path).stem.split("-")[-1])
    return total


def decode_train_example(example: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    features = {
        "image": tf.io.FixedLenFeature([], tf.string),
        "class": tf.io.FixedLenFeature([], tf.int64),
    }
    parsed = tf.io.parse_single_example(example, features)
    image = tf.image.decode_jpeg(parsed["image"], channels=3)
    image = tf.image.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
    image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
    label = tf.one_hot(parsed["class"], NUM_CLASSES)
    return image, label


def decode_test_example(example: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    features = {
        "image": tf.io.FixedLenFeature([], tf.string),
        "id": tf.io.FixedLenFeature([], tf.string),
    }
    parsed = tf.io.parse_single_example(example, features)
    image = tf.image.decode_jpeg(parsed["image"], channels=3)
    image = tf.image.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
    image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
    return image, parsed["id"]


def make_train_dataset(paths: list[str], batch_size: int, shuffle: bool) -> tf.data.Dataset:
    dataset = tf.data.TFRecordDataset(paths, num_parallel_reads=tf.data.AUTOTUNE)
    if shuffle:
        dataset = dataset.shuffle(2048, reshuffle_each_iteration=True)
    return (
        dataset.map(decode_train_example, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )


def make_labeled_dataset(split: str, batch_size: int, shuffle: bool = False) -> tf.data.Dataset:
    return make_train_dataset(list_tfrecords(split), batch_size, shuffle=shuffle)


def make_test_dataset(paths: list[str], batch_size: int) -> tf.data.Dataset:
    return (
        tf.data.TFRecordDataset(paths, num_parallel_reads=tf.data.AUTOTUNE)
        .map(decode_test_example, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )


def build_model(learning_rate: float, weights: str) -> tf.keras.Model:
    keras_weights = None if weights == "none" else weights
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
        include_top=False,
        weights=keras_weights,
        pooling="avg",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
    x = base_model(inputs, training=False)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def limit_steps(requested_steps: int, total_examples: int, batch_size: int) -> int | None:
    all_steps = math.ceil(total_examples / batch_size)
    if requested_steps <= 0:
        return all_steps
    return min(requested_steps, all_steps)


def create_submission(model: tf.keras.Model, batch_size: int) -> Path:
    test_paths = list_tfrecords("test")
    test_dataset = make_test_dataset(test_paths, batch_size)

    ids: list[str] = []
    labels: list[int] = []
    for images, batch_ids in test_dataset:
        probabilities = model.predict(images, verbose=0)
        labels.extend(np.argmax(probabilities, axis=1).astype(int).tolist())
        ids.extend(batch_ids.numpy().astype(str).tolist())

    submission = pd.DataFrame({"id": ids, "label": labels})
    SUBMISSION_DIR.mkdir(exist_ok=True)
    path = SUBMISSION_DIR / "submission.csv"
    submission.to_csv(path, index=False)
    return path


def main() -> None:
    args = parse_args()
    tf.keras.utils.set_random_seed(42)

    MODEL_DIR.mkdir(exist_ok=True)
    SUBMISSION_DIR.mkdir(exist_ok=True)

    train_paths = list_tfrecords("train")
    val_paths = list_tfrecords("val")
    train_count = count_examples(train_paths)
    val_count = count_examples(val_paths)

    print(f"Train examples: {train_count}")
    print(f"Validation examples: {val_count}")

    train_dataset = make_train_dataset(train_paths, args.batch_size, shuffle=True)
    val_dataset = make_train_dataset(val_paths, args.batch_size, shuffle=False)

    train_steps = limit_steps(args.max_train_steps, train_count, args.batch_size)
    val_steps = limit_steps(args.max_val_steps, val_count, args.batch_size)

    model = build_model(args.learning_rate, args.weights)
    model.summary()

    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=args.epochs,
        steps_per_epoch=train_steps,
        validation_steps=val_steps,
    )

    model_path = MODEL_DIR / "lightweight_mobilenetv2.keras"
    model.save(model_path)
    print(f"Saved model to: {model_path}")

    history_path = MODEL_DIR / "lightweight_training_history.csv"
    pd.DataFrame(history.history).to_csv(history_path, index=False)
    print(f"Saved training history to: {history_path}")

    if args.create_submission:
        submission_path = create_submission(model, args.batch_size)
        print(f"Saved submission to: {submission_path}")
    else:
        print("Skipped submission creation. Pass --create-submission to write a CSV.")


if __name__ == "__main__":
    main()
