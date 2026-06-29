from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, f1_score
import tensorflow as tf

from train_lightweight import (
    DATA_ROOT,
    MODEL_DIR,
    NUM_CLASSES,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a saved model on train or validation data.")
    parser.add_argument(
        "--model",
        default=str(MODEL_DIR / "lightweight_mobilenetv2.keras"),
        help="Path to a saved .keras model.",
    )
    parser.add_argument("--image-size", type=int, default=192)
    parser.add_argument(
        "--preprocess",
        choices=("mobilenetv2", "efficientnet", "none"),
        default="mobilenetv2",
        help="Preprocessing to apply before evaluation.",
    )
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Limit evaluation batches. Use 0 for the whole split.",
    )
    parser.add_argument(
        "--top-mistakes",
        type=int,
        default=10,
        help="Show the most common true/predicted class mistakes.",
    )
    parser.add_argument(
        "--save-details",
        action="store_true",
        help="Save per-example predictions and mistakes CSV files.",
    )
    return parser.parse_args()


def load_class_names() -> pd.DataFrame:
    path = DATA_ROOT.parent / "class_names.csv"
    if not path.exists():
        return pd.DataFrame(
            {
                "class": list(range(NUM_CLASSES)),
                "name": [f"class {label}" for label in range(NUM_CLASSES)],
            }
        )
    return pd.read_csv(path)


def list_tfrecords(split: str, image_size: int) -> list[str]:
    paths = sorted((DATA_ROOT / f"tfrecords-jpeg-{image_size}x{image_size}" / split).glob("*.tfrec"))
    if not paths:
        raise FileNotFoundError(f"No {image_size}x{image_size} TFRecords found for split '{split}'.")
    return [str(path) for path in paths]


def count_examples(paths: list[str]) -> int:
    return sum(int(Path(path).stem.split("-")[-1]) for path in paths)


def preprocess_image(image: tf.Tensor, preprocess: str) -> tf.Tensor:
    image = tf.cast(image, tf.float32)
    if preprocess == "mobilenetv2":
        return tf.keras.applications.mobilenet_v2.preprocess_input(image)
    if preprocess == "efficientnet":
        return tf.keras.applications.efficientnet.preprocess_input(image)
    return image


def decode_eval_example(
    example: tf.Tensor, image_size: int, preprocess: str
) -> tuple[tf.Tensor, dict[str, tf.Tensor]]:
    features = {
        "image": tf.io.FixedLenFeature([], tf.string),
        "id": tf.io.FixedLenFeature([], tf.string),
        "class": tf.io.FixedLenFeature([], tf.int64),
    }
    parsed = tf.io.parse_single_example(example, features)
    image = tf.image.decode_jpeg(parsed["image"], channels=3)
    image = tf.image.resize(image, (image_size, image_size))
    image = preprocess_image(image, preprocess)
    metadata = {
        "id": parsed["id"],
        "label": parsed["class"],
    }
    return image, metadata


def make_eval_dataset(split: str, batch_size: int, image_size: int, preprocess: str) -> tf.data.Dataset:
    paths = list_tfrecords(split, image_size)
    return (
        tf.data.TFRecordDataset(paths, num_parallel_reads=tf.data.AUTOTUNE)
        .map(
            lambda example: decode_eval_example(example, image_size, preprocess),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )


def main() -> None:
    args = parse_args()
    model_path = Path(args.model)
    if not model_path.exists():
        raise SystemExit(f"No model found at {model_path}. Train first with src/train_lightweight.py.")

    paths = list_tfrecords(args.split, args.image_size)
    example_count = count_examples(paths)
    dataset = make_eval_dataset(args.split, args.batch_size, args.image_size, args.preprocess)

    steps = None if args.max_steps <= 0 else args.max_steps
    evaluated_examples = example_count if steps is None else min(example_count, steps * args.batch_size)

    model = tf.keras.models.load_model(model_path)
    class_names = load_class_names()
    name_lookup = class_names.set_index("class")["name"].to_dict()

    rows: list[dict[str, int | float | str | bool]] = []
    for i, (images, metadata) in enumerate(dataset):
        if steps is not None and i >= steps:
            break
        probabilities = model.predict(images, verbose=0)
        predictions = np.argmax(probabilities, axis=1).astype(int)
        confidences = np.max(probabilities, axis=1)
        labels = metadata["label"].numpy().astype(int)
        ids = metadata["id"].numpy().astype(str)

        for flower_id, true_label, pred_label, confidence in zip(
            ids, labels, predictions, confidences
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

    results = pd.DataFrame(rows)
    if results.empty:
        raise SystemExit("No examples were evaluated.")
    results["true_name"] = results["true"].map(name_lookup)
    results["pred_name"] = results["pred"].map(name_lookup)

    accuracy = float(results["correct"].mean())
    macro_f1 = float(f1_score(results["true"], results["pred"], average="macro", zero_division=0))
    weighted_f1 = float(
        f1_score(results["true"], results["pred"], average="weighted", zero_division=0)
    )
    # Categorical cross-entropy is easier to get from evaluate, so run it after details.
    labeled_dataset = dataset.map(
        lambda image, metadata: (image, tf.one_hot(metadata["label"], NUM_CLASSES))
    )
    loss = float(model.evaluate(labeled_dataset, steps=steps, verbose=1)[0])

    print()
    print(f"Split: {args.split}")
    print(f"Examples evaluated: {evaluated_examples}")
    print(f"Loss: {loss:.4f}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    mistakes = results[results["true"] != results["pred"]]

    class_summary = (
        results.groupby("true")
        .agg(
            examples=("correct", "size"),
            accuracy=("correct", "mean"),
            avg_confidence=("confidence", "mean"),
        )
        .reset_index()
        .rename(columns={"true": "class"})
    )
    class_summary["name"] = class_summary["class"].map(name_lookup)
    mistake_summary = (
        mistakes.value_counts(["true", "pred"])
        .reset_index(name="confusion_count")
        .sort_values("confusion_count", ascending=False)
    )
    top_confusions = mistake_summary.drop_duplicates("true").rename(
        columns={"true": "class", "pred": "most_confused_with"}
    )
    class_summary = class_summary.merge(
        top_confusions[["class", "most_confused_with", "confusion_count"]],
        on="class",
        how="left",
    )
    class_summary["most_confused_with"] = class_summary["most_confused_with"].fillna(-1).astype(int)
    class_summary["confusion_count"] = class_summary["confusion_count"].fillna(0).astype(int)
    class_summary["most_confused_with_name"] = class_summary["most_confused_with"].map(name_lookup)
    class_summary["most_confused_with_name"] = class_summary["most_confused_with_name"].fillna("")

    weakest = class_summary.sort_values(
        ["accuracy", "examples"], ascending=[True, False]
    ).head(args.top_mistakes)
    strongest = class_summary.sort_values(
        ["accuracy", "examples"], ascending=[False, False]
    ).head(args.top_mistakes)

    print()
    print("Weakest true-label classes:")
    print(weakest.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    print()
    print("Strongest true-label classes:")
    print(strongest.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    if args.save_details:
        output_dir = MODEL_DIR
        output_dir.mkdir(exist_ok=True)
        predictions_path = output_dir / f"evaluation_{args.split}_predictions.csv"
        mistakes_path = output_dir / f"evaluation_{args.split}_mistakes.csv"
        class_summary_path = output_dir / f"evaluation_{args.split}_class_summary.csv"
        report_path = output_dir / f"evaluation_{args.split}_classification_report.csv"
        results.to_csv(predictions_path, index=False)
        mistakes.to_csv(mistakes_path, index=False)
        class_summary.sort_values("accuracy").to_csv(class_summary_path, index=False)

        labels = list(range(NUM_CLASSES))
        report = classification_report(
            results["true"],
            results["pred"],
            labels=labels,
            output_dict=True,
            zero_division=0,
        )
        report_df = pd.DataFrame(report).transpose().reset_index(names="class")
        report_df.to_csv(report_path, index=False)
        print()
        print(f"Saved predictions to: {predictions_path}")
        print(f"Saved mistakes to: {mistakes_path}")
        print(f"Saved class summary to: {class_summary_path}")
        print(f"Saved classification report to: {report_path}")

    if args.top_mistakes <= 0:
        return

    if mistakes.empty:
        print("No mistakes found in the evaluated slice.")
        return

    summary = (
        mistakes.value_counts(["true", "pred"])
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(args.top_mistakes)
    )
    summary["true_name"] = summary["true"].map(name_lookup)
    summary["pred_name"] = summary["pred"].map(name_lookup)
    print()
    print("Most common mistakes:")
    print(summary.to_string(index=False))
    print(f"\nClasses: 0 through {NUM_CLASSES - 1}")


if __name__ == "__main__":
    main()
