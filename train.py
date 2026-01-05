import argparse
import datetime
import logging
import os
from typing import Tuple

import numpy as np
import tensorflow as tf

import data_loader
import model as model_lib
from utils import (
    ensure_dir,
    parse_float_list,
    parse_int_list,
    save_json,
    set_global_determinism,
    setup_logging,
)

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CIFAR-10 classifier.")
    parser.add_argument(
        "--model",
        choices=["custom", "mobilenet", "resnet"],
        default="custom",
        help="Model type to train.",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--image-size",
        type=int,
        default=None,
        help="Input size after resizing. Defaults depend on model.",
    )
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--dropout-rate", type=float, default=0.3)
    parser.add_argument("--l2-reg", type=float, default=1e-4)
    parser.add_argument("--fine-tune", action="store_true")
    parser.add_argument(
        "--fine-tune-at",
        type=int,
        default=None,
        help="Layer index to start fine-tuning from.",
    )
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--tune-lrs", type=str, default="1e-3,3e-4")
    parser.add_argument("--tune-batch-sizes", type=str, default="32,64")
    parser.add_argument("--tune-epochs", type=int, default=3)
    parser.add_argument("--log-level", type=str, default="INFO")
    return parser.parse_args()


def resolve_image_size(args: argparse.Namespace) -> int:
    if args.image_size:
        return args.image_size
    if args.model in {"mobilenet", "resnet"}:
        return 224
    return 32


def build_and_compile_model(
    args: argparse.Namespace,
    normalizer: tf.keras.layers.Normalization,
    image_size: int,
    num_classes: int,
    learning_rate: float,
) -> tf.keras.Model:
    model = model_lib.build_model(
        model_type=args.model,
        normalizer=model_lib.clone_normalizer(normalizer),
        image_size=image_size,
        num_classes=num_classes,
        dropout_rate=args.dropout_rate,
        l2_reg=args.l2_reg,
        base_trainable=args.fine_tune,
        fine_tune_at=args.fine_tune_at,
        seed=args.seed,
    )
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_callbacks(output_dir: str) -> list:
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(output_dir, "best_model.keras"),
            monitor="val_loss",
            save_best_only=True,
        ),
        tf.keras.callbacks.CSVLogger(os.path.join(output_dir, "training_log.csv")),
    ]


def train_once(
    model: tf.keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    epochs: int,
    callbacks: list,
) -> Tuple[tf.keras.Model, float]:
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )
    val_acc = max(history.history.get("val_accuracy", [0.0]))
    return model, float(val_acc)


def run_tuning(
    args: argparse.Namespace,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    normalizer: tf.keras.layers.Normalization,
    class_names: list,
    image_size: int,
    output_dir: str,
) -> Tuple[float, int]:
    lrs = parse_float_list(args.tune_lrs)
    batch_sizes = parse_int_list(args.tune_batch_sizes)
    best_score = -1.0
    best_lr = args.learning_rate
    best_bs = args.batch_size

    for lr in lrs:
        for bs in batch_sizes:
            trial_dir = os.path.join(output_dir, f"tune_lr{lr}_bs{bs}")
            ensure_dir(trial_dir)
            train_ds, val_ds, _ = data_loader.build_tf_datasets(
                x_train, y_train, x_val, y_val, x_test, y_test, bs, args.seed
            )
            model = build_and_compile_model(
                args, normalizer, image_size, len(class_names), lr
            )
            callbacks = build_callbacks(trial_dir)
            logger.info("Tuning trial lr=%s batch_size=%s", lr, bs)
            _, val_acc = train_once(model, train_ds, val_ds, args.tune_epochs, callbacks)
            if val_acc > best_score:
                best_score = val_acc
                best_lr = lr
                best_bs = bs
            tf.keras.backend.clear_session()

    logger.info("Best tuning result: val_acc=%.4f lr=%s batch_size=%s", best_score, best_lr, best_bs)
    return best_lr, best_bs


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    set_global_determinism(args.seed)

    image_size = resolve_image_size(args)

    if args.output_dir:
        output_dir = args.output_dir
    else:
        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        output_dir = os.path.join("outputs", f"{args.model}-{timestamp}")
    ensure_dir(output_dir)

    if args.fine_tune_at and not args.fine_tune:
        logger.warning("--fine-tune-at ignored unless --fine-tune is set.")

    logger.info("Loading data...")
    x_train, y_train, x_val, y_val, x_test, y_test, class_names = (
        data_loader.load_data_splits(args.data_dir, args.val_split, args.seed)
    )
    logger.info(
        "Dataset sizes - train: %s val: %s test: %s",
        len(x_train),
        len(x_val),
        len(x_test),
    )
    normalizer = data_loader.build_normalizer(x_train)

    if args.tune:
        args.learning_rate, args.batch_size = run_tuning(
            args,
            x_train,
            y_train,
            x_val,
            y_val,
            x_test,
            y_test,
            normalizer,
            class_names,
            image_size,
            output_dir,
        )

    train_ds, val_ds, _ = data_loader.build_tf_datasets(
        x_train,
        y_train,
        x_val,
        y_val,
        x_test,
        y_test,
        args.batch_size,
        args.seed,
    )

    model = build_and_compile_model(
        args, normalizer, image_size, len(class_names), args.learning_rate
    )

    logger.info("Starting training with batch_size=%s lr=%s", args.batch_size, args.learning_rate)
    callbacks = build_callbacks(output_dir)
    model, best_val = train_once(model, train_ds, val_ds, args.epochs, callbacks)
    logger.info("Best val accuracy: %.4f", best_val)

    model.save(os.path.join(output_dir, "final_model.keras"))
    save_json(os.path.join(output_dir, "class_names.json"), {"class_names": class_names})
    save_json(
        os.path.join(output_dir, "hparams.json"),
        {
            "model": args.model,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "val_split": args.val_split,
            "seed": args.seed,
            "image_size": image_size,
            "dropout_rate": args.dropout_rate,
            "l2_reg": args.l2_reg,
            "fine_tune": args.fine_tune,
            "fine_tune_at": args.fine_tune_at,
        },
    )
    logger.info("Saved model and metadata to %s", output_dir)


if __name__ == "__main__":
    main()
