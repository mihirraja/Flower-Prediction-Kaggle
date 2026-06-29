from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import tensorflow as tf

from train_improved import (
    DATA_ROOT,
    MODEL_DIR,
    NUM_CLASSES,
    SUBMISSION_DIR,
    count_examples,
    list_tfrecords_for_size,
    tta_probabilities,
)


IMAGE_SIZE = 224


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate or submit an ensemble by averaging model probabilities."
    )
    parser.add_argument(
        "--models",
        required=True,
        help="Comma-separated .keras model paths.",
    )
    parser.add_argument(
        "--weights",
        default="",
        help="Optional comma-separated model weights. Defaults to equal weights.",
    )
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--tta", type=int, default=1)
    parser.add_argument(
        "--split",
        choices=("val", "test"),
        default="val",
        help="Use val to measure macro F1, or test to create a submission.",
    )
    parser.add_argument(
        "--output-name",
        default="ensemble_submission.csv",
        help="Submission filename under submissions/ when --split test.",
    )
    return parser.parse_args()


def resolve_project_path(path: str) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return Path(__file__).resolve().parents[1] / candidate


def parse_models(value: str) -> list[Path]:
    paths = [resolve_project_path(item.strip()) for item in value.split(",") if item.strip()]
    if not paths:
        raise ValueError("Pass at least one model path with --models.")
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing model(s): " + ", ".join(str(path) for path in missing))
    return paths


def parse_weights(value: str, count: int) -> np.ndarray:
    if not value.strip():
        return np.ones(count, dtype=np.float32) / count
    weights = np.array([float(item.strip()) for item in value.split(",")], dtype=np.float32)
    if len(weights) != count:
        raise ValueError(f"Got {len(weights)} weights for {count} models.")
    if np.any(weights < 0) or float(weights.sum()) <= 0:
        raise ValueError("Weights must be non-negative and sum to more than zero.")
    return weights / weights.sum()


def decode_labeled_example(example: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    features = {
        "image": tf.io.FixedLenFeature([], tf.string),
        "id": tf.io.FixedLenFeature([], tf.string),
        "class": tf.io.FixedLenFeature([], tf.int64),
    }
    parsed = tf.io.parse_single_example(example, features)
    image = tf.image.decode_jpeg(parsed["image"], channels=3)
    image = tf.image.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
    image = tf.cast(image, tf.float32)
    return image, parsed["class"], parsed["id"]


def decode_test_example(example: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    features = {
        "image": tf.io.FixedLenFeature([], tf.string),
        "id": tf.io.FixedLenFeature([], tf.string),
    }
    parsed = tf.io.parse_single_example(example, features)
    image = tf.image.decode_jpeg(parsed["image"], channels=3)
    image = tf.image.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
    image = tf.cast(image, tf.float32)
    return image, parsed["id"]


def make_dataset(split: str, batch_size: int) -> tf.data.Dataset:
    paths = list_tfrecords_for_size(split, IMAGE_SIZE)
    decoder = decode_test_example if split == "test" else decode_labeled_example
    return (
        tf.data.TFRecordDataset(paths, num_parallel_reads=tf.data.AUTOTUNE)
        .map(decoder, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )


def weighted_average_probabilities(
    models: list[tf.keras.Model],
    weights: np.ndarray,
    images: tf.Tensor,
    tta: int,
) -> np.ndarray:
    probabilities = [
        model_weight * tta_probabilities(model, images, tta)
        for model, model_weight in zip(models, weights)
    ]
    return np.sum(probabilities, axis=0)


def evaluate_ensemble(
    models: list[tf.keras.Model],
    weights: np.ndarray,
    batch_size: int,
    tta: int,
) -> None:
    paths = list_tfrecords_for_size("val", IMAGE_SIZE)
    example_count = count_examples(paths)
    dataset = make_dataset("val", batch_size)
    y_true: list[int] = []
    y_pred: list[int] = []
    rows: list[dict[str, int | str | float | bool]] = []

    for images, labels, ids in dataset:
        probabilities = weighted_average_probabilities(models, weights, images, tta)
        predictions = np.argmax(probabilities, axis=1).astype(int)
        confidences = np.max(probabilities, axis=1)
        labels_np = labels.numpy().astype(int)
        ids_np = ids.numpy().astype(str)
        y_true.extend(labels_np.tolist())
        y_pred.extend(predictions.tolist())
        for flower_id, true_label, pred_label, confidence in zip(
            ids_np, labels_np, predictions, confidences
        ):
            rows.append(
                {
                    "id": flower_id,
                    "true": int(true_label),
                    "pred": int(pred_label),
                    "confidence": float(confidence),
                    "correct": bool(true_label == pred_label),
                }
            )

    accuracy = float(np.mean(np.array(y_true) == np.array(y_pred)))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    print(f"Examples evaluated: {example_count}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    MODEL_DIR.mkdir(exist_ok=True)
    path = MODEL_DIR / "ensemble_val_predictions.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Saved validation predictions to: {path}")


def create_submission(
    models: list[tf.keras.Model],
    weights: np.ndarray,
    batch_size: int,
    tta: int,
    output_name: str,
) -> None:
    dataset = make_dataset("test", batch_size)
    ids: list[str] = []
    labels: list[int] = []
    for images, batch_ids in dataset:
        probabilities = weighted_average_probabilities(models, weights, images, tta)
        labels.extend(np.argmax(probabilities, axis=1).astype(int).tolist())
        ids.extend(batch_ids.numpy().astype(str).tolist())

    SUBMISSION_DIR.mkdir(exist_ok=True)
    path = SUBMISSION_DIR / output_name
    pd.DataFrame({"id": ids, "label": labels}).to_csv(path, index=False)
    print(f"Saved submission to: {path}")


def main() -> None:
    args = parse_args()
    global IMAGE_SIZE
    IMAGE_SIZE = args.image_size

    model_paths = parse_models(args.models)
    weights = parse_weights(args.weights, len(model_paths))
    print("Ensembling models:")
    for path, weight in zip(model_paths, weights):
        print(f"  {weight:.3f} x {path}")
    print(f"Image size: {IMAGE_SIZE}x{IMAGE_SIZE}, TTA views: {args.tta}")

    models = [tf.keras.models.load_model(path) for path in model_paths]
    if args.split == "val":
        evaluate_ensemble(models, weights, args.batch_size, args.tta)
    else:
        create_submission(models, weights, args.batch_size, args.tta, args.output_name)


if __name__ == "__main__":
    main()
