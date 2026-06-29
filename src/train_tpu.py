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
from tensorflow.keras import mixed_precision


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "tpu-getting-started"
MODEL_DIR = PROJECT_ROOT / "models"
SUBMISSION_DIR = PROJECT_ROOT / "submissions"

IMAGE_SIZE = 224
NUM_CLASSES = 104


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a flower classifier on TPU.")
    parser.add_argument(
        "--model-name",
        choices=("efficientnetb0", "efficientnetb3", "efficientnetv2b2", "efficientnetv2b3"),
        default="efficientnetv2b3",
    )
    parser.add_argument("--image-size", type=int, default=224, choices=(192, 224, 331, 512))
    parser.add_argument("--head-epochs", type=int, default=3)
    parser.add_argument("--fine-tune-epochs", type=int, default=8)
    parser.add_argument(
        "--per-replica-batch-size",
        type=int,
        default=16,
        help="Batch size per TPU core. Effective batch is this times TPU replicas.",
    )
    parser.add_argument("--head-learning-rate", type=float, default=3e-4)
    parser.add_argument("--fine-tune-learning-rate", type=float, default=3e-6)
    parser.add_argument("--label-smoothing", type=float, default=0.08)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--fine-tune-layers", type=int, default=120)
    parser.add_argument("--class-weight-power", type=float, default=0.35)
    parser.add_argument("--focus-classes", default="")
    parser.add_argument("--focus-weight", type=float, default=1.0)
    parser.add_argument("--random-crop-min-scale", type=float, default=0.9)
    parser.add_argument("--shift-fraction", type=float, default=0.05)
    parser.add_argument("--brightness-delta", type=float, default=8.0)
    parser.add_argument("--contrast-lower", type=float, default=0.92)
    parser.add_argument("--contrast-upper", type=float, default=1.08)
    parser.add_argument("--saturation-lower", type=float, default=0.92)
    parser.add_argument("--saturation-upper", type=float, default=1.08)
    parser.add_argument("--hue-delta", type=float, default=0.008)
    parser.add_argument("--max-train-steps", type=int, default=0)
    parser.add_argument("--max-val-steps", type=int, default=0)
    parser.add_argument("--checkpoint-name", default="tpu_best_efficientnetv2b3.keras")
    parser.add_argument("--output-name", default="tpu_final_efficientnetv2b3.keras")
    parser.add_argument("--history-name", default="tpu_efficientnetv2b3_history.csv")
    parser.add_argument("--resume-from", default="")
    parser.add_argument("--initial-best-macro-f1", type=float, default=0.0)
    parser.add_argument("--weights", choices=("imagenet", "none"), default="imagenet")
    parser.add_argument("--create-submission", action="store_true")
    parser.add_argument("--tta", type=int, default=1)
    parser.add_argument(
        "--no-tpu",
        action="store_true",
        help="Debug on GPU/CPU while keeping the TPU-compatible data/model code.",
    )
    return parser.parse_args()


def init_strategy(use_tpu: bool) -> tf.distribute.Strategy:
    if not use_tpu:
        print("Using default TensorFlow strategy, not TPU.")
        return tf.distribute.get_strategy()

    errors: list[str] = []
    for tpu_name in (None, "local", os.environ.get("COLAB_TPU_ADDR")):
        if tpu_name == "":
            continue
        try:
            if tpu_name is None:
                resolver = tf.distribute.cluster_resolver.TPUClusterResolver()
                label = "auto"
            else:
                resolver = tf.distribute.cluster_resolver.TPUClusterResolver(tpu=tpu_name)
                label = str(tpu_name)
            print("TPU resolver:", label)
            print("TPU master:", resolver.master())
            tf.config.experimental_connect_to_cluster(resolver)
            tf.tpu.experimental.initialize_tpu_system(resolver)
            strategy = tf.distribute.TPUStrategy(resolver)
            print("TPU replicas:", strategy.num_replicas_in_sync)
            return strategy
        except Exception as exc:
            errors.append(f"{tpu_name or 'auto'}: {exc!r}")

    raise RuntimeError(
        "Could not initialize TPU. Colab may say TPU while TensorFlow needs the local TPU "
        "resolver path. Tried auto, local, and COLAB_TPU_ADDR.\n"
        + "\n".join(errors)
    )


def list_tfrecords(split: str, image_size: int) -> list[str]:
    paths = sorted((DATA_ROOT / f"tfrecords-jpeg-{image_size}x{image_size}" / split).glob("*.tfrec"))
    if not paths:
        raise FileNotFoundError(f"No {image_size}x{image_size} TFRecords found for split '{split}'.")
    return [str(path) for path in paths]


def count_examples(paths: list[str]) -> int:
    return sum(int(Path(path).stem.split("-")[-1]) for path in paths)


def parse_focus_classes(value: str) -> list[int]:
    if not value.strip():
        return []
    labels = [int(item.strip()) for item in value.split(",") if item.strip()]
    for label in labels:
        if label < 0 or label >= NUM_CLASSES:
            raise ValueError(f"Focus class {label} is outside 0-{NUM_CLASSES - 1}.")
    return labels


def count_labels(paths: list[str]) -> np.ndarray:
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    features = {"class": tf.io.FixedLenFeature([], tf.int64)}
    for example in tf.data.TFRecordDataset(paths, num_parallel_reads=tf.data.AUTOTUNE):
        label = int(tf.io.parse_single_example(example, features)["class"].numpy())
        counts[label] += 1
    return counts


def sample_weight_lookup(args: argparse.Namespace, train_paths: list[str]) -> tf.Tensor:
    counts = count_labels(train_paths)
    nonzero = np.maximum(counts, 1)
    balanced = nonzero.sum() / (NUM_CLASSES * nonzero)
    weights = np.power(balanced, args.class_weight_power).astype(np.float32)
    focus_classes = parse_focus_classes(args.focus_classes)
    if focus_classes:
        weights[focus_classes] *= args.focus_weight
    weights = weights / weights.mean()
    return tf.constant(weights, dtype=tf.float32)


def maybe_shift(image: tf.Tensor, shift_fraction: float) -> tf.Tensor:
    pad = int(round(IMAGE_SIZE * shift_fraction))
    if pad <= 0:
        return image
    image = tf.pad(image, [[pad, pad], [pad, pad], [0, 0]], mode="REFLECT")
    return tf.image.random_crop(image, (IMAGE_SIZE, IMAGE_SIZE, 3))


def augment(image: tf.Tensor, args: argparse.Namespace) -> tf.Tensor:
    image = tf.image.random_flip_left_right(image)
    min_scale = min(max(args.random_crop_min_scale, 0.1), 1.0)
    if min_scale < 1.0:
        crop_size = tf.random.uniform(
            (),
            minval=tf.cast(round(IMAGE_SIZE * min_scale), tf.int32),
            maxval=IMAGE_SIZE + 1,
            dtype=tf.int32,
        )
        image = tf.image.random_crop(image, (crop_size, crop_size, 3))
        image = tf.image.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
    image = maybe_shift(image, args.shift_fraction)
    image = tf.image.random_brightness(image, args.brightness_delta)
    image = tf.image.random_contrast(image, args.contrast_lower, args.contrast_upper)
    image = tf.image.random_saturation(image, args.saturation_lower, args.saturation_upper)
    image = tf.image.random_hue(image, args.hue_delta)
    return tf.clip_by_value(image, 0.0, 255.0)


def decode_labeled(
    example: tf.Tensor,
    args: argparse.Namespace,
    is_training: bool,
) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    features = {
        "image": tf.io.FixedLenFeature([], tf.string),
        "class": tf.io.FixedLenFeature([], tf.int64),
    }
    parsed = tf.io.parse_single_example(example, features)
    image = tf.image.decode_jpeg(parsed["image"], channels=3)
    image = tf.image.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
    image = tf.cast(image, tf.float32)
    if is_training:
        image = augment(image, args)
    return image, tf.one_hot(parsed["class"], NUM_CLASSES), parsed["class"]


def decode_test(example: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    features = {
        "image": tf.io.FixedLenFeature([], tf.string),
        "id": tf.io.FixedLenFeature([], tf.string),
    }
    parsed = tf.io.parse_single_example(example, features)
    image = tf.image.decode_jpeg(parsed["image"], channels=3)
    image = tf.image.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
    image = tf.cast(image, tf.float32)
    return image, parsed["id"]


def dataset_options() -> tf.data.Options:
    options = tf.data.Options()
    options.experimental_distribute.auto_shard_policy = tf.data.experimental.AutoShardPolicy.DATA
    return options


def make_train_dataset(
    paths: list[str],
    batch_size: int,
    args: argparse.Namespace,
    weights: tf.Tensor,
) -> tf.data.Dataset:
    dataset = tf.data.TFRecordDataset(paths, num_parallel_reads=tf.data.AUTOTUNE)
    dataset = dataset.shuffle(8192, reshuffle_each_iteration=True).repeat()
    dataset = dataset.map(
        lambda example: decode_labeled(example, args, True),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    dataset = dataset.map(
        lambda image, label, class_id: (image, label, tf.gather(weights, class_id)),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    return dataset.batch(batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE).with_options(dataset_options())


def make_val_dataset(paths: list[str], batch_size: int, args: argparse.Namespace) -> tf.data.Dataset:
    dataset = tf.data.TFRecordDataset(paths, num_parallel_reads=tf.data.AUTOTUNE)
    dataset = dataset.map(
        lambda example: decode_labeled(example, args, False),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    dataset = dataset.map(lambda image, label, class_id: (image, label), num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.batch(batch_size, drop_remainder=False).prefetch(tf.data.AUTOTUNE).with_options(dataset_options())


def make_test_dataset(paths: list[str], batch_size: int) -> tf.data.Dataset:
    return (
        tf.data.TFRecordDataset(paths, num_parallel_reads=tf.data.AUTOTUNE)
        .map(decode_test, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size, drop_remainder=False)
        .prefetch(tf.data.AUTOTUNE)
        .with_options(dataset_options())
    )


def compile_model(model: tf.keras.Model, learning_rate: float, label_smoothing: float) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing),
        metrics=["accuracy"],
    )


def build_model(args: argparse.Namespace) -> tuple[tf.keras.Model, tf.keras.Model]:
    backbones = {
        "efficientnetb0": tf.keras.applications.EfficientNetB0,
        "efficientnetb3": tf.keras.applications.EfficientNetB3,
        "efficientnetv2b2": tf.keras.applications.EfficientNetV2B2,
        "efficientnetv2b3": tf.keras.applications.EfficientNetV2B3,
    }
    weights = None if args.weights == "none" else args.weights
    base_model = backbones[args.model_name](
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
        include_top=False,
        weights=weights,
        pooling="avg",
    )
    base_model.trainable = False
    inputs = tf.keras.Input((IMAGE_SIZE, IMAGE_SIZE, 3))
    x = base_model(inputs, training=False)
    x = tf.keras.layers.Dropout(args.dropout)(x)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax", dtype="float32")(x)
    model = tf.keras.Model(inputs, outputs)
    compile_model(model, args.head_learning_rate, args.label_smoothing)
    return model, base_model


def load_or_build_model(args: argparse.Namespace) -> tuple[tf.keras.Model, tf.keras.Model]:
    if not args.resume_from:
        return build_model(args)
    path = Path(args.resume_from)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"No model found at {path}")
    model = tf.keras.models.load_model(path)
    nested = [layer for layer in model.layers if isinstance(layer, tf.keras.Model)]
    if not nested:
        raise ValueError(f"Could not find backbone in {path}.")
    return model, nested[0]


def unfreeze_tail(base_model: tf.keras.Model, layers_to_unfreeze: int) -> None:
    base_model.trainable = True
    freeze_until = max(0, len(base_model.layers) - layers_to_unfreeze)
    for layer in base_model.layers[:freeze_until]:
        layer.trainable = False
    for layer in base_model.layers[freeze_until:]:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False


class MacroF1Checkpoint(tf.keras.callbacks.Callback):
    def __init__(self, dataset: tf.data.Dataset, checkpoint_path: Path, initial_best: float) -> None:
        super().__init__()
        self.dataset = dataset
        self.checkpoint_path = checkpoint_path
        self.best = initial_best
        self.history: list[dict[str, float | int]] = []

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        from sklearn.metrics import f1_score

        y_true: list[int] = []
        y_pred: list[int] = []
        for images, labels in self.dataset:
            probs = self.model.predict(images, verbose=0)
            y_true.extend(np.argmax(labels.numpy(), axis=1).astype(int).tolist())
            y_pred.extend(np.argmax(probs, axis=1).astype(int).tolist())
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
        print(f"\nval_macro_f1: {macro_f1:.4f} - val_weighted_f1: {weighted_f1:.4f}")
        self.history.append(
            {
                "epoch": epoch + 1,
                "val_macro_f1": macro_f1,
                "val_weighted_f1": weighted_f1,
            }
        )
        if logs is not None:
            logs["val_macro_f1"] = macro_f1
            logs["val_weighted_f1"] = weighted_f1
        if macro_f1 > self.best:
            self.best = macro_f1
            self.model.save(self.checkpoint_path)
            print(f"Saved new best macro-F1 model to: {self.checkpoint_path}")


def callbacks(macro_callback: MacroF1Checkpoint) -> list[tf.keras.callbacks.Callback]:
    return [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.4, patience=2, min_lr=1e-7),
        macro_callback,
    ]


def limit_steps(requested: int, examples: int, batch_size: int) -> int:
    steps = examples // batch_size
    if requested <= 0:
        return max(1, steps)
    return min(requested, max(1, steps))


def tta_probabilities(model: tf.keras.Model, images: tf.Tensor, tta: int) -> np.ndarray:
    views = [images]
    if tta >= 2:
        views.append(tf.image.flip_left_right(images))
    if tta >= 3:
        views.append(tf.image.adjust_brightness(images, 8.0))
    if tta >= 4:
        views.append(tf.image.adjust_contrast(images, 1.08))
    probs = [model.predict(tf.clip_by_value(view, 0.0, 255.0), verbose=0) for view in views[:tta]]
    return np.mean(probs, axis=0)


def create_submission(model: tf.keras.Model, batch_size: int, tta: int) -> Path:
    ids: list[str] = []
    labels: list[int] = []
    for images, batch_ids in make_test_dataset(list_tfrecords("test", IMAGE_SIZE), batch_size):
        probs = tta_probabilities(model, images, tta)
        labels.extend(np.argmax(probs, axis=1).astype(int).tolist())
        ids.extend([item.decode("utf-8") for item in batch_ids.numpy()])
    SUBMISSION_DIR.mkdir(exist_ok=True)
    path = SUBMISSION_DIR / "tpu_submission.csv"
    pd.DataFrame({"id": ids, "label": labels}).to_csv(path, index=False)
    return path


def main() -> None:
    args = parse_args()
    global IMAGE_SIZE
    IMAGE_SIZE = args.image_size

    MODEL_DIR.mkdir(exist_ok=True)
    SUBMISSION_DIR.mkdir(exist_ok=True)
    tf.keras.utils.set_random_seed(42)

    strategy = init_strategy(not args.no_tpu)
    mixed_precision.set_global_policy("mixed_bfloat16" if not args.no_tpu else "mixed_float16")
    print("Mixed precision policy:", mixed_precision.global_policy())

    global_batch_size = args.per_replica_batch_size * strategy.num_replicas_in_sync
    train_paths = list_tfrecords("train", IMAGE_SIZE)
    val_paths = list_tfrecords("val", IMAGE_SIZE)
    train_count = count_examples(train_paths)
    val_count = count_examples(val_paths)
    weights = sample_weight_lookup(args, train_paths)
    train_steps = limit_steps(args.max_train_steps, train_count, global_batch_size)
    val_steps = math.ceil(val_count / global_batch_size)
    if args.max_val_steps > 0:
        val_steps = min(args.max_val_steps, val_steps)

    print(f"Model: {args.model_name}")
    print(f"Image size: {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"TPU/GPU replicas: {strategy.num_replicas_in_sync}")
    print(f"Per-replica batch size: {args.per_replica_batch_size}")
    print(f"Effective global batch size: {global_batch_size}")
    print(f"Train examples: {train_count}; validation examples: {val_count}")
    print(f"Train steps/epoch: {train_steps}; val steps: {val_steps}")

    train_ds = make_train_dataset(train_paths, global_batch_size, args, weights)
    val_ds = make_val_dataset(val_paths, global_batch_size, args)
    f1_ds = make_val_dataset(val_paths, global_batch_size, args)

    with strategy.scope():
        model, base_model = load_or_build_model(args)

    model.summary()
    macro_callback = MacroF1Checkpoint(
        f1_ds,
        MODEL_DIR / args.checkpoint_name,
        args.initial_best_macro_f1,
    )
    histories: list[pd.DataFrame] = []

    if args.head_epochs > 0:
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.head_epochs,
            steps_per_epoch=train_steps,
            validation_steps=val_steps,
            callbacks=callbacks(macro_callback),
        )
        histories.append(pd.DataFrame(history.history).assign(stage="head"))

    if args.fine_tune_epochs > 0:
        with strategy.scope():
            unfreeze_tail(base_model, args.fine_tune_layers)
            compile_model(model, args.fine_tune_learning_rate, args.label_smoothing)
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.fine_tune_epochs,
            steps_per_epoch=train_steps,
            validation_steps=val_steps,
            callbacks=callbacks(macro_callback),
        )
        histories.append(pd.DataFrame(history.history).assign(stage="fine_tune"))

    final_path = MODEL_DIR / args.output_name
    model.save(final_path)
    print(f"Saved final model to: {final_path}")

    if histories:
        history_df = pd.concat(histories, ignore_index=True)
        if macro_callback.history:
            f1_df = pd.DataFrame(macro_callback.history)
            f1_df["row"] = range(len(f1_df))
            history_df["row"] = range(len(history_df))
            history_df = history_df.merge(
                f1_df.drop(columns=["epoch"]),
                on="row",
                how="left",
            ).drop(columns=["row"])
        history_path = MODEL_DIR / args.history_name
        history_df.to_csv(history_path, index=False)
        print(f"Saved history to: {history_path}")

    if args.create_submission:
        submission = create_submission(model, global_batch_size, args.tta)
        print(f"Saved submission to: {submission}")


if __name__ == "__main__":
    main()
