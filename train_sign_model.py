import argparse
import json
import math
import os
import tempfile
from pathlib import Path


TRAIN_CLASSES = list("abc")
MODEL_CLASSES = [*TRAIN_CLASSES, "nothing"]
PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = PROJECT_DIR / "dataset - Gesture Speech"
DEFAULT_MODEL_PATH = PROJECT_DIR / "models" / "sign_model.keras"
DEFAULT_WEBCAM_PATH = Path(
    os.environ.get(
        "CHATBOT_DATA_DIR",
        os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"),
    )
) / "ChatbotGesture" / "webcam-dataset"


def find_training_directory(data_path, required_classes):
    data_path = data_path.resolve()
    candidates = [data_path]
    if data_path.is_dir():
        candidates.extend(path for path in data_path.iterdir() if path.is_dir())
    for candidate in candidates:
        if not candidate.is_dir():
            continue
        class_directories = {path.name for path in candidate.iterdir() if path.is_dir()}
        if set(required_classes).issubset(class_directories):
            return candidate
    raise FileNotFoundError(
        f"Could not find class folders {', '.join(required_classes)} under {data_path}."
    )


def build_model(tf, class_count, image_size):
    layers = tf.keras.layers
    inputs = layers.Input(shape=(image_size, image_size, 3), name="camera_image")
    augmentation = tf.keras.Sequential(
        [
            layers.RandomRotation(0.02),
            layers.RandomTranslation(0.04, 0.04),
            layers.RandomZoom(0.05),
            layers.RandomContrast(0.1),
        ],
        name="training_augmentation",
    )
    x = augmentation(inputs)
    x = layers.Rescaling(1.0 / 127.5, offset=-1, name="normalize")(x)
    base = tf.keras.applications.MobileNetV2(
        input_shape=(image_size, image_size, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(class_count, activation="softmax", name="sign_probabilities")(x)
    return tf.keras.Model(inputs, outputs), base


def main():
    parser = argparse.ArgumentParser(
        description="Train the Gesture Speech classifier, including no-hand rejection."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Gesture Speech dataset folder (defaults to the project dataset).",
    )
    parser.add_argument(
        "--webcam-dir",
        type=Path,
        default=DEFAULT_WEBCAM_PATH,
        help=(
            "Webcam samples with a, b, c, and nothing folders "
            f"(defaults to {DEFAULT_WEBCAM_PATH})."
        ),
    )
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--head-epochs", type=int, default=5)
    parser.add_argument("--fine-tune-epochs", type=int, default=3)
    args = parser.parse_args()

    training_path = find_training_directory(args.dataset_dir, TRAIN_CLASSES)
    webcam_training_path = find_training_directory(args.webcam_dir, MODEL_CLASSES)
    webcam_counts = {
        label: sum(
            1
            for path in (webcam_training_path / label).iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        for label in MODEL_CLASSES
    }
    insufficient_labels = [
        label for label, count in webcam_counts.items() if count < 30
    ]
    if insufficient_labels:
        raise ValueError(
            "Capture at least 30 webcam samples for every letter and for "
            "nothing before training. Too few samples for: "
            + ", ".join(insufficient_labels)
        )

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    batch_size = args.batch_size
    train_dataset = tf.keras.utils.image_dataset_from_directory(
        training_path,
        validation_split=0.1,
        subset="training",
        seed=2026,
        image_size=(args.image_size, args.image_size),
        batch_size=batch_size,
        label_mode="int",
        class_names=TRAIN_CLASSES,
    )
    validation_dataset = tf.keras.utils.image_dataset_from_directory(
        training_path,
        validation_split=0.1,
        subset="validation",
        seed=2026,
        image_size=(args.image_size, args.image_size),
        batch_size=batch_size,
        label_mode="int",
        class_names=TRAIN_CLASSES,
        shuffle=False,
    )
    labels = MODEL_CLASSES
    print(f"Training letters {', '.join(TRAIN_CLASSES)} from {training_path}.")
    validation_dataset = validation_dataset.prefetch(tf.data.AUTOTUNE)

    webcam_validation_dataset = None
    steps_per_epoch = None
    if args.webcam_dir:
        webcam_train_dataset = tf.keras.utils.image_dataset_from_directory(
            webcam_training_path,
            validation_split=0.2,
            subset="training",
            seed=2026,
            image_size=(args.image_size, args.image_size),
            batch_size=batch_size,
            label_mode="int",
            class_names=MODEL_CLASSES,
        )
        webcam_validation_dataset = tf.keras.utils.image_dataset_from_directory(
            webcam_training_path,
            validation_split=0.2,
            subset="validation",
            seed=2026,
            image_size=(args.image_size, args.image_size),
            batch_size=batch_size,
            label_mode="int",
            class_names=MODEL_CLASSES,
            shuffle=False,
        ).prefetch(tf.data.AUTOTUNE)
        train_count = sum(
            int(count * 0.8)
            for count in webcam_counts.values()
        )
        webcam_unbatched = webcam_train_dataset.unbatch()
        webcam_class_datasets = [
            webcam_unbatched.filter(
                lambda image, label, class_index=class_index: label == class_index
            ).repeat()
            for class_index in range(len(MODEL_CLASSES))
        ]
        balanced_webcam_batches = tf.data.Dataset.sample_from_datasets(
            webcam_class_datasets,
            weights=[1 / len(MODEL_CLASSES)] * len(MODEL_CLASSES),
            seed=2026,
        )
        gesture_batches = train_dataset.unbatch().repeat()
        train_dataset = tf.data.Dataset.sample_from_datasets(
            [gesture_batches, balanced_webcam_batches],
            weights=[0.5, 0.5],
            seed=2026,
        ).batch(batch_size).prefetch(tf.data.AUTOTUNE)
        gesture_train_count = sum(
            1
            for label in TRAIN_CLASSES
            for path in (training_path / label).iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        steps_per_epoch = math.ceil(
            (gesture_train_count + train_count) / batch_size
        )
        print(
            f"Fine-tuning with {sum(webcam_counts.values())} balanced webcam "
            f"images for {', '.join(MODEL_CLASSES)} from {webcam_training_path}; "
            "reserving 20% for webcam validation."
        )
    else:
        train_dataset = train_dataset.prefetch(tf.data.AUTOTUNE)
    training_validation_dataset = (
        webcam_validation_dataset
        if webcam_validation_dataset is not None
        else validation_dataset
    )

    model, base = build_model(tf, len(MODEL_CLASSES), args.image_size)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    def early_stopping():
        return [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                patience=2,
                mode="max",
                restore_best_weights=True,
            ),
        ]

    model.fit(
        train_dataset,
        validation_data=training_validation_dataset,
        epochs=args.head_epochs,
        callbacks=early_stopping(),
        shuffle=False,
        steps_per_epoch=steps_per_epoch,
    )

    fine_tune_epochs = max(args.fine_tune_epochs, 0)
    if fine_tune_epochs:
        base.trainable = True
        for layer in base.layers[:-30]:
            layer.trainable = False
        for layer in base.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        model.fit(
            train_dataset,
            validation_data=training_validation_dataset,
            epochs=fine_tune_epochs,
            callbacks=early_stopping(),
            shuffle=False,
            steps_per_epoch=steps_per_epoch,
        )

    metrics = model.evaluate(validation_dataset, return_dict=True, verbose=1)
    webcam_metrics = None
    if webcam_validation_dataset is not None:
        webcam_metrics = model.evaluate(
            webcam_validation_dataset,
            return_dict=True,
            verbose=1,
        )
    model_path = args.model_out.expanduser().resolve()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="chatbot-sign-model-",
        dir=model_path.parent,
    ) as temporary_directory:
        temporary_path = Path(temporary_directory)
        candidate_model = temporary_path / model_path.name
        candidate_labels = candidate_model.with_suffix(".labels.json")
        model.save(candidate_model)
        candidate_labels.write_text(
            json.dumps(labels, indent=2) + "\n",
            encoding="utf-8",
        )
        labels_path = model_path.with_suffix(".labels.json")
        candidate_labels.replace(labels_path)
        candidate_model.replace(model_path)

    report = {
        "model": str(model_path),
        "classes": labels,
        "validation": {key: float(value) for key, value in metrics.items()},
        "training_directory": str(training_path),
        "webcam_validation": (
            {key: float(value) for key, value in webcam_metrics.items()}
            if webcam_metrics is not None
            else None
        ),
        "webcam_training_directory": (
            str(webcam_training_path) if webcam_training_path is not None else None
        ),
    }
    report_path = model_path.with_suffix(".training.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved model: {model_path}")
    print(f"Saved labels: {model_path.with_suffix('.labels.json')}")
    print(f"Validation metrics: {json.dumps(report['validation'])}")
    print(
        "Restart sign_server.py to use the trained model. "
        "Validation accuracy is not a guarantee of camera accuracy."
    )


if __name__ == "__main__":
    main()
