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

IMAGE_SIZE = 224
NUM_CLASSES = 104


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an improved flower classifier."
    )
    parser.add_argument(
        "--model-name",
        choices=("efficientnetb0", "efficientnetb3", "efficientnetv2b2", "efficientnetv2b3"),
        default="efficientnetb0",
        help="Backbone to train. Bigger models are slower but can learn finer flower details.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
        choices=(192, 224, 331, 512),
        help="TFRecord image size to train from.",
    )
    parser.add_argument(
        "--extra-train-image-sizes",
        default="",
        help=(
            "Comma-separated additional TFRecord image sizes to include for training only, "
            "e.g. 224 when --image-size 331. Images are resized to --image-size."
        ),
    )
    parser.add_argument("--head-epochs", type=int, default=3)
    parser.add_argument("--fine-tune-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--max-train-steps",
        type=int,
        default=0,
        help="Limit training batches per epoch. Use 0 for all data.",
    )
    parser.add_argument(
        "--max-val-steps",
        type=int,
        default=0,
        help="Limit validation batches. Use 0 for all data.",
    )
    parser.add_argument("--head-learning-rate", type=float, default=1e-3)
    parser.add_argument("--fine-tune-learning-rate", type=float, default=1e-5)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument(
        "--color-augment",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use color jitter during training.",
    )
    parser.add_argument("--brightness-delta", type=float, default=18.0)
    parser.add_argument("--contrast-lower", type=float, default=0.8)
    parser.add_argument("--contrast-upper", type=float, default=1.2)
    parser.add_argument("--saturation-lower", type=float, default=0.85)
    parser.add_argument("--saturation-upper", type=float, default=1.15)
    parser.add_argument("--hue-delta", type=float, default=0.03)
    parser.add_argument(
        "--geometric-augment",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use random crop/shift geometric augmentation during training.",
    )
    parser.add_argument(
        "--random-crop-min-scale",
        type=float,
        default=0.9,
        help="Minimum random crop size as a fraction of the image. Use 1.0 to disable zoom-like crops.",
    )
    parser.add_argument(
        "--shift-fraction",
        type=float,
        default=0.06,
        help="Pad then random-crop by this fraction to simulate small translations.",
    )
    parser.add_argument(
        "--random-rot90-probability",
        type=float,
        default=0.0,
        help="Chance of rotating an image by 0/90/180/270 degrees. Keep low for natural photos.",
    )
    parser.add_argument(
        "--grayscale-probability",
        type=float,
        default=0.0,
        help="Chance of converting a training image to grayscale. Useful for color-ablation experiments.",
    )
    parser.add_argument(
        "--class-weighting",
        choices=("none", "balanced"),
        default="none",
        help="Weight rare classes more heavily during training.",
    )
    parser.add_argument(
        "--class-weight-power",
        type=float,
        default=0.5,
        help="How strongly to apply balanced class weights. 0.5 is gentler than full inverse frequency.",
    )
    parser.add_argument(
        "--focus-classes",
        default="",
        help="Comma-separated class ids to upweight further, e.g. 3,33,66.",
    )
    parser.add_argument(
        "--focus-weight",
        type=float,
        default=1.0,
        help="Multiplier for --focus-classes. Try 1.5-3.0 before going higher.",
    )
    parser.add_argument(
        "--fine-tune-layers",
        type=int,
        default=30,
        help="Unfreeze this many layers at the end of EfficientNetB0.",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.3,
        help="Dropout before the classifier head.",
    )
    parser.add_argument(
        "--monitor-macro-f1",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compute validation macro F1 after each epoch and checkpoint the best model.",
    )
    parser.add_argument(
        "--checkpoint-name",
        default="improved_best_macro_f1.keras",
        help="Filename under models/ for the best validation macro-F1 checkpoint.",
    )
    parser.add_argument(
        "--resume-from",
        default="",
        help="Path to a saved .keras model to continue fine-tuning.",
    )
    parser.add_argument(
        "--initial-best-macro-f1",
        type=float,
        default=0.0,
        help="Only checkpoint resumed models when validation macro F1 beats this value.",
    )
    parser.add_argument(
        "--output-name",
        default="improved_efficientnetb0.keras",
        help="Filename under models/ for the final saved model.",
    )
    parser.add_argument(
        "--history-name",
        default="improved_training_history.csv",
        help="Filename under models/ for training history.",
    )
    parser.add_argument(
        "--weights",
        choices=("imagenet", "none"),
        default="imagenet",
        help="Use pretrained ImageNet weights, or 'none' to avoid downloading weights.",
    )
    parser.add_argument(
        "--create-submission",
        action="store_true",
        help="Predict the test set and write submissions/improved_submission.csv.",
    )
    parser.add_argument(
        "--tta",
        type=int,
        default=1,
        help="Number of test-time augmentation views for submission predictions. 1 disables TTA.",
    )
    return parser.parse_args()


def parse_extra_image_sizes(value: str) -> list[int]:
    if not value.strip():
        return []
    sizes = []
    for raw_size in value.split(","):
        size = int(raw_size.strip())
        if size not in (192, 224, 331, 512):
            raise ValueError(f"Unsupported image size {size}.")
        if size != IMAGE_SIZE and size not in sizes:
            sizes.append(size)
    return sizes


def list_tfrecords_for_size(split: str, image_size: int) -> list[str]:
    paths = sorted((DATA_ROOT / f"tfrecords-jpeg-{image_size}x{image_size}" / split).glob("*.tfrec"))
    if not paths:
        raise FileNotFoundError(f"No {image_size}x{image_size} TFRecords found for split '{split}'.")
    return [str(path) for path in paths]


def list_tfrecords(split: str) -> list[str]:
    return list_tfrecords_for_size(split, IMAGE_SIZE)


def count_examples(paths: list[str]) -> int:
    return sum(int(Path(path).stem.split("-")[-1]) for path in paths)


def count_labels(paths: list[str]) -> np.ndarray:
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    features = {"class": tf.io.FixedLenFeature([], tf.int64)}
    dataset = tf.data.TFRecordDataset(paths, num_parallel_reads=tf.data.AUTOTUNE)
    for example in dataset:
        label = int(tf.io.parse_single_example(example, features)["class"].numpy())
        counts[label] += 1
    return counts


def parse_focus_classes(value: str) -> list[int]:
    if not value.strip():
        return []
    classes = []
    for raw_label in value.split(","):
        label = int(raw_label.strip())
        if label < 0 or label >= NUM_CLASSES:
            raise ValueError(f"Focus class {label} is outside 0-{NUM_CLASSES - 1}.")
        classes.append(label)
    return classes


def build_sample_weight_lookup(args: argparse.Namespace, train_paths: list[str]) -> tf.Tensor:
    weights = np.ones(NUM_CLASSES, dtype=np.float32)

    if args.class_weighting == "balanced":
        counts = count_labels(train_paths)
        nonzero = np.maximum(counts, 1)
        balanced = nonzero.sum() / (NUM_CLASSES * nonzero)
        weights *= np.power(balanced, args.class_weight_power).astype(np.float32)

    focus_classes = parse_focus_classes(args.focus_classes)
    if focus_classes:
        weights[focus_classes] *= args.focus_weight

    weights = weights / weights.mean()
    return tf.constant(weights, dtype=tf.float32)


def maybe_grayscale(image: tf.Tensor, probability: float) -> tf.Tensor:
    if probability <= 0:
        return image

    probability = min(max(probability, 0.0), 1.0)

    def to_grayscale() -> tf.Tensor:
        gray = tf.image.rgb_to_grayscale(image)
        return tf.image.grayscale_to_rgb(gray)

    return tf.cond(tf.random.uniform(()) < probability, to_grayscale, lambda: image)


def maybe_rot90(image: tf.Tensor, probability: float) -> tf.Tensor:
    if probability <= 0:
        return image

    probability = min(max(probability, 0.0), 1.0)

    def rotate() -> tf.Tensor:
        k = tf.random.uniform((), minval=0, maxval=4, dtype=tf.int32)
        return tf.image.rot90(image, k=k)

    return tf.cond(tf.random.uniform(()) < probability, rotate, lambda: image)


def random_resized_crop(image: tf.Tensor, min_scale: float) -> tf.Tensor:
    min_scale = min(max(min_scale, 0.1), 1.0)
    if min_scale >= 1.0:
        return image

    crop_size = tf.random.uniform(
        (),
        minval=tf.cast(round(IMAGE_SIZE * min_scale), tf.int32),
        maxval=IMAGE_SIZE + 1,
        dtype=tf.int32,
    )
    image = tf.image.random_crop(image, size=(crop_size, crop_size, 3))
    return tf.image.resize(image, (IMAGE_SIZE, IMAGE_SIZE))


def random_shift_crop(image: tf.Tensor, shift_fraction: float) -> tf.Tensor:
    if shift_fraction <= 0:
        return image

    pad = int(round(IMAGE_SIZE * shift_fraction))
    if pad <= 0:
        return image

    image = tf.pad(image, [[pad, pad], [pad, pad], [0, 0]], mode="REFLECT")
    return tf.image.random_crop(image, size=(IMAGE_SIZE, IMAGE_SIZE, 3))


def augment_image(image: tf.Tensor, args: argparse.Namespace) -> tf.Tensor:
    image = tf.image.random_flip_left_right(image)

    if args.geometric_augment:
        image = random_resized_crop(image, args.random_crop_min_scale)
        image = random_shift_crop(image, args.shift_fraction)
        image = maybe_rot90(image, args.random_rot90_probability)

    if args.color_augment:
        image = tf.image.random_brightness(image, max_delta=args.brightness_delta)
        image = tf.image.random_contrast(
            image,
            lower=args.contrast_lower,
            upper=args.contrast_upper,
        )
        image = tf.image.random_saturation(
            image,
            lower=args.saturation_lower,
            upper=args.saturation_upper,
        )
        image = tf.image.random_hue(image, max_delta=args.hue_delta)
        image = maybe_grayscale(image, args.grayscale_probability)

    return tf.clip_by_value(image, 0.0, 255.0)


def decode_labeled_example(
    example: tf.Tensor, augment: bool, args: argparse.Namespace
) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    features = {
        "image": tf.io.FixedLenFeature([], tf.string),
        "class": tf.io.FixedLenFeature([], tf.int64),
    }
    parsed = tf.io.parse_single_example(example, features)
    image = tf.image.decode_jpeg(parsed["image"], channels=3)
    image = tf.image.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
    image = tf.cast(image, tf.float32)
    if augment:
        image = augment_image(image, args)
    label = tf.one_hot(parsed["class"], NUM_CLASSES)
    return image, label, parsed["class"]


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


def make_labeled_dataset(
    paths: list[str],
    batch_size: int,
    shuffle: bool,
    augment: bool,
    args: argparse.Namespace,
    repeat: bool,
    sample_weight_lookup: tf.Tensor | None = None,
) -> tf.data.Dataset:
    dataset = tf.data.TFRecordDataset(paths, num_parallel_reads=tf.data.AUTOTUNE)
    if shuffle:
        dataset = dataset.shuffle(4096, reshuffle_each_iteration=True)
    if repeat:
        dataset = dataset.repeat()
    dataset = dataset.map(
        lambda example: decode_labeled_example(example, augment, args),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    if sample_weight_lookup is None:
        dataset = dataset.map(lambda image, label, class_id: (image, label))
    else:
        dataset = dataset.map(
            lambda image, label, class_id: (
                image,
                label,
                tf.gather(sample_weight_lookup, class_id),
            )
        )
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def make_test_dataset(paths: list[str], batch_size: int) -> tf.data.Dataset:
    return (
        tf.data.TFRecordDataset(paths, num_parallel_reads=tf.data.AUTOTUNE)
        .map(decode_test_example, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )


def build_model(args: argparse.Namespace) -> tuple[tf.keras.Model, tf.keras.Model]:
    keras_weights = None if args.weights == "none" else args.weights
    backbones = {
        "efficientnetb0": tf.keras.applications.EfficientNetB0,
        "efficientnetb3": tf.keras.applications.EfficientNetB3,
        "efficientnetv2b2": tf.keras.applications.EfficientNetV2B2,
        "efficientnetv2b3": tf.keras.applications.EfficientNetV2B3,
    }
    base_model = backbones[args.model_name](
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
        include_top=False,
        weights=keras_weights,
        pooling="avg",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
    x = base_model(inputs, training=False)
    x = tf.keras.layers.Dropout(args.dropout)(x)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    compile_model(model, args.head_learning_rate, args.label_smoothing)
    return model, base_model


def load_or_build_model(args: argparse.Namespace) -> tuple[tf.keras.Model, tf.keras.Model]:
    if not args.resume_from:
        return build_model(args)

    model_path = Path(args.resume_from)
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    if not model_path.exists():
        raise FileNotFoundError(f"No model found at {model_path}")

    model = tf.keras.models.load_model(model_path)
    expected_name = "".join(ch for ch in args.model_name.lower() if ch.isalnum())
    base_model = next(
        (
            layer
            for layer in model.layers
            if isinstance(layer, tf.keras.Model)
            and "".join(ch for ch in layer.name.lower() if ch.isalnum()).startswith(
                expected_name
            )
        ),
        None,
    )
    if base_model is None:
        nested_models = [layer for layer in model.layers if isinstance(layer, tf.keras.Model)]
        if len(nested_models) == 1:
            base_model = nested_models[0]
    if base_model is None:
        raise ValueError(
            f"Could not find a nested {args.model_name} backbone in {model_path}."
        )

    return model, base_model


def compile_model(model: tf.keras.Model, learning_rate: float, label_smoothing: float) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing),
        metrics=["accuracy"],
    )


def limit_steps(requested_steps: int, total_examples: int, batch_size: int) -> int | None:
    all_steps = math.ceil(total_examples / batch_size)
    if requested_steps <= 0:
        return all_steps
    return min(requested_steps, all_steps)


def unfreeze_tail(base_model: tf.keras.Model, layers_to_unfreeze: int) -> None:
    base_model.trainable = True
    freeze_until = max(0, len(base_model.layers) - layers_to_unfreeze)
    for layer in base_model.layers[:freeze_until]:
        layer.trainable = False
    for layer in base_model.layers[freeze_until:]:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False


def tta_probabilities(model: tf.keras.Model, images: tf.Tensor, tta: int) -> np.ndarray:
    views = [images]
    if tta >= 2:
        views.append(tf.image.flip_left_right(images))
    if tta >= 3:
        views.append(tf.image.resize_with_crop_or_pad(images, IMAGE_SIZE + 16, IMAGE_SIZE + 16))
        views[-1] = tf.image.resize(views[-1], (IMAGE_SIZE, IMAGE_SIZE))
    if tta >= 4:
        views.append(tf.image.adjust_brightness(images, 8.0))
    if tta >= 5:
        views.append(tf.image.adjust_contrast(images, 1.08))

    probabilities = [model.predict(tf.clip_by_value(view, 0.0, 255.0), verbose=0) for view in views[:tta]]
    return np.mean(probabilities, axis=0)


def create_submission(model: tf.keras.Model, batch_size: int, tta: int) -> Path:
    test_dataset = make_test_dataset(list_tfrecords("test"), batch_size)
    ids: list[str] = []
    labels: list[int] = []
    for images, batch_ids in test_dataset:
        probabilities = tta_probabilities(model, images, tta)
        labels.extend(np.argmax(probabilities, axis=1).astype(int).tolist())
        ids.extend(batch_ids.numpy().astype(str).tolist())

    SUBMISSION_DIR.mkdir(exist_ok=True)
    path = SUBMISSION_DIR / "improved_submission.csv"
    pd.DataFrame({"id": ids, "label": labels}).to_csv(path, index=False)
    return path


def make_macro_f1_dataset(paths: list[str], batch_size: int, args: argparse.Namespace) -> tf.data.Dataset:
    return make_labeled_dataset(
        paths,
        batch_size=batch_size,
        shuffle=False,
        augment=False,
        args=args,
        repeat=False,
        sample_weight_lookup=None,
    )


class MacroF1Checkpoint(tf.keras.callbacks.Callback):
    def __init__(
        self,
        dataset: tf.data.Dataset,
        checkpoint_path: Path,
        initial_best_macro_f1: float = 0.0,
    ) -> None:
        super().__init__()
        self.dataset = dataset
        self.checkpoint_path = checkpoint_path
        self.best_macro_f1 = initial_best_macro_f1
        self.history: list[dict[str, float | int]] = []

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        y_true: list[int] = []
        y_pred: list[int] = []

        for batch in self.dataset:
            images, labels = batch[:2]
            probabilities = self.model.predict(images, verbose=0)
            y_true.extend(np.argmax(labels.numpy(), axis=1).astype(int).tolist())
            y_pred.extend(np.argmax(probabilities, axis=1).astype(int).tolist())

        from sklearn.metrics import f1_score

        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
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

        print(f"\nval_macro_f1: {macro_f1:.4f} - val_weighted_f1: {weighted_f1:.4f}")
        if macro_f1 > self.best_macro_f1:
            self.best_macro_f1 = macro_f1
            self.model.save(self.checkpoint_path)
            print(f"Saved new best macro-F1 model to: {self.checkpoint_path}")


def training_callbacks(
    macro_f1_callback: MacroF1Checkpoint | None,
) -> list[tf.keras.callbacks.Callback]:
    callbacks: list[tf.keras.callbacks.Callback] = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.4,
            patience=2,
            min_lr=1e-7,
            verbose=1,
        ),
    ]
    if macro_f1_callback is not None:
        callbacks.append(macro_f1_callback)
    return callbacks


def main() -> None:
    args = parse_args()
    global IMAGE_SIZE
    IMAGE_SIZE = args.image_size
    tf.keras.utils.set_random_seed(42)

    MODEL_DIR.mkdir(exist_ok=True)
    SUBMISSION_DIR.mkdir(exist_ok=True)

    train_paths = list_tfrecords("train")
    extra_train_sizes = parse_extra_image_sizes(args.extra_train_image_sizes)
    for extra_size in extra_train_sizes:
        train_paths.extend(list_tfrecords_for_size("train", extra_size))
    val_paths = list_tfrecords("val")
    train_count = count_examples(train_paths)
    val_count = count_examples(val_paths)

    print(f"Model: {args.model_name}")
    print(f"Image size: {IMAGE_SIZE}x{IMAGE_SIZE}")
    if extra_train_sizes:
        print(
            "Extra train image sizes: "
            + ", ".join(f"{size}x{size}" for size in extra_train_sizes)
        )
    print(f"Train examples: {train_count}")
    print(f"Validation examples: {val_count}")
    print(
        "Color augmentation: "
        f"{args.color_augment}, brightness +/-{args.brightness_delta}, "
        f"contrast {args.contrast_lower}-{args.contrast_upper}, "
        f"saturation {args.saturation_lower}-{args.saturation_upper}, "
        f"hue +/-{args.hue_delta}, grayscale p={args.grayscale_probability}"
    )
    print(
        "Geometric augmentation: "
        f"{args.geometric_augment}, crop min scale {args.random_crop_min_scale}, "
        f"shift fraction {args.shift_fraction}, rot90 p={args.random_rot90_probability}"
    )
    print(
        "Class weighting: "
        f"{args.class_weighting}, power {args.class_weight_power}, "
        f"focus classes '{args.focus_classes or 'none'}' x{args.focus_weight}"
    )

    sample_weight_lookup = build_sample_weight_lookup(args, train_paths)
    use_sample_weights = bool(
        args.class_weighting != "none" or parse_focus_classes(args.focus_classes)
    )
    if use_sample_weights:
        weights = sample_weight_lookup.numpy()
        heaviest = np.argsort(weights)[-10:][::-1]
        print("Highest training weights:")
        for label in heaviest:
            print(f"  class {label}: {weights[label]:.3f}")

    train_dataset = make_labeled_dataset(
        train_paths,
        args.batch_size,
        shuffle=True,
        augment=True,
        args=args,
        repeat=True,
        sample_weight_lookup=sample_weight_lookup if use_sample_weights else None,
    )
    val_dataset = make_labeled_dataset(
        val_paths,
        args.batch_size,
        shuffle=False,
        augment=False,
        args=args,
        repeat=True,
        sample_weight_lookup=None,
    )
    train_steps = limit_steps(args.max_train_steps, train_count, args.batch_size)
    val_steps = limit_steps(args.max_val_steps, val_count, args.batch_size)

    model, base_model = load_or_build_model(args)
    model.summary()

    histories: list[pd.DataFrame] = []
    macro_f1_callback: MacroF1Checkpoint | None = None
    if args.monitor_macro_f1:
        macro_f1_callback = MacroF1Checkpoint(
            make_macro_f1_dataset(val_paths, args.batch_size, args),
            MODEL_DIR / args.checkpoint_name,
            initial_best_macro_f1=args.initial_best_macro_f1,
        )

    if args.head_epochs > 0:
        head_history = model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=args.head_epochs,
            steps_per_epoch=train_steps,
            validation_steps=val_steps,
            callbacks=training_callbacks(macro_f1_callback),
        )
        histories.append(pd.DataFrame(head_history.history).assign(stage="head"))

    if args.fine_tune_epochs > 0:
        unfreeze_tail(base_model, args.fine_tune_layers)
        compile_model(model, args.fine_tune_learning_rate, args.label_smoothing)
        fine_history = model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=args.fine_tune_epochs,
            steps_per_epoch=train_steps,
            validation_steps=val_steps,
            callbacks=training_callbacks(macro_f1_callback),
        )
        histories.append(pd.DataFrame(fine_history.history).assign(stage="fine_tune"))

    model_path = MODEL_DIR / args.output_name
    model.save(model_path)
    print(f"Saved model to: {model_path}")

    if histories:
        history = pd.concat(histories, ignore_index=True)
        if macro_f1_callback is not None and macro_f1_callback.history:
            f1_history = pd.DataFrame(macro_f1_callback.history)
            f1_history["stage_epoch"] = range(len(f1_history))
            history["stage_epoch"] = range(len(history))
            history = history.merge(
                f1_history.drop(columns=["epoch"]),
                on="stage_epoch",
                how="left",
            ).drop(columns=["stage_epoch"])
        history_path = MODEL_DIR / args.history_name
        history.to_csv(history_path, index=False)
        print(f"Saved training history to: {history_path}")

    if args.create_submission:
        submission_path = create_submission(model, args.batch_size, args.tta)
        print(f"Saved submission to: {submission_path}")
    else:
        print("Skipped submission creation. Pass --create-submission to write a CSV.")


if __name__ == "__main__":
    main()
