from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf

from train_lightweight import DATA_ROOT, IMAGE_SIZE, list_tfrecords


REPORT_DIR = Path(__file__).resolve().parents[1] / "reports" / "class_examples"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Save image grids for selected flower classes.")
    parser.add_argument("classes", nargs="+", type=int, help="Numeric class IDs to inspect.")
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--max-per-class", type=int, default=12)
    parser.add_argument("--output-dir", default=str(REPORT_DIR))
    return parser.parse_args()


def load_class_names() -> dict[int, str]:
    path = DATA_ROOT.parent / "class_names.csv"
    if not path.exists():
        return {}
    rows = pd.read_csv(path)
    return dict(zip(rows["class"].astype(int), rows["name"]))


def decode_example(example: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    features = {
        "image": tf.io.FixedLenFeature([], tf.string),
        "id": tf.io.FixedLenFeature([], tf.string),
        "class": tf.io.FixedLenFeature([], tf.int64),
    }
    parsed = tf.io.parse_single_example(example, features)
    image = tf.image.decode_jpeg(parsed["image"], channels=3)
    return image, parsed["id"], parsed["class"]


def save_grid(images: list, ids: list[str], label: int, name: str, output_dir: Path) -> Path:
    cols = 4
    rows = math.ceil(len(images) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = list(axes.flat) if hasattr(axes, "flat") else [axes]

    for ax in axes:
        ax.axis("off")

    for ax, image, flower_id in zip(axes, images, ids):
        ax.imshow(image)
        ax.set_title(flower_id, fontsize=8)

    title = f"class {label}: {name}" if name else f"class {label}"
    fig.suptitle(title)
    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    safe_name = name.replace(" ", "_").replace("/", "_") if name else "unknown"
    path = output_dir / f"class_{label:03d}_{safe_name}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    args = parse_args()
    wanted = set(args.classes)
    names = load_class_names()
    output_dir = Path(args.output_dir)

    collected: dict[int, list] = {label: [] for label in wanted}
    collected_ids: dict[int, list[str]] = {label: [] for label in wanted}

    dataset = (
        tf.data.TFRecordDataset(list_tfrecords(args.split), num_parallel_reads=tf.data.AUTOTUNE)
        .map(decode_example, num_parallel_calls=tf.data.AUTOTUNE)
    )

    for image, flower_id, label in dataset:
        label_int = int(label.numpy())
        if label_int not in wanted:
            continue
        if len(collected[label_int]) >= args.max_per_class:
            continue
        collected[label_int].append(image.numpy())
        collected_ids[label_int].append(flower_id.numpy().decode("utf-8"))
        if all(len(images) >= args.max_per_class for images in collected.values()):
            break

    for label in sorted(wanted):
        if not collected[label]:
            print(f"No examples found for class {label}")
            continue
        path = save_grid(
            collected[label],
            collected_ids[label],
            label,
            names.get(label, ""),
            output_dir,
        )
        print(f"Saved {names.get(label, f'class {label}')}: {path}")


if __name__ == "__main__":
    main()
