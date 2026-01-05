import argparse
import logging
import os

import numpy as np
import tensorflow as tf

import data_loader
from utils import (
    compute_metrics,
    ensure_dir,
    load_json,
    save_confusion_matrix_plot,
    save_json,
    save_misclassified_grid,
    set_global_determinism,
    setup_logging,
)

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate saved models on CIFAR-10.")
    parser.add_argument("--model-path", nargs="+", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="outputs/eval")
    parser.add_argument("--max-misclassified", type=int, default=25)
    parser.add_argument("--log-level", type=str, default="INFO")
    return parser.parse_args()


def load_class_names(model_path: str, fallback: list) -> list:
    metadata_path = os.path.join(os.path.dirname(model_path), "class_names.json")
    if os.path.exists(metadata_path):
        payload = load_json(metadata_path)
        class_names = payload.get("class_names")
        if class_names:
            return class_names
    return fallback


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    set_global_determinism(args.seed)

    ensure_dir(args.output_dir)

    (_, _), (x_test, y_test), class_names = data_loader.load_cifar10_arrays(
        args.data_dir
    )
    options = tf.data.Options()
    options.experimental_deterministic = True
    test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test))
    test_ds = test_ds.batch(args.batch_size).prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.with_options(options)

    for model_path in args.model_path:
        model_id = os.path.splitext(os.path.basename(model_path))[0]
        model_out_dir = os.path.join(args.output_dir, model_id)
        ensure_dir(model_out_dir)

        logger.info("Evaluating %s", model_path)
        model = tf.keras.models.load_model(model_path)
        preds = model.predict(test_ds, verbose=0)
        y_pred = np.argmax(preds, axis=1)

        current_class_names = load_class_names(model_path, class_names)
        metrics, cm = compute_metrics(y_test, y_pred, len(current_class_names))

        logger.info(
            "Metrics for %s - acc: %.4f precision: %.4f recall: %.4f",
            model_id,
            metrics["accuracy"],
            metrics["precision_macro"],
            metrics["recall_macro"],
        )

        save_confusion_matrix_plot(
            cm, current_class_names, os.path.join(model_out_dir, "confusion_matrix.png")
        )
        save_json(os.path.join(model_out_dir, "metrics.json"), metrics)
        save_misclassified_grid(
            x_test,
            y_test,
            y_pred,
            current_class_names,
            os.path.join(model_out_dir, "misclassified.png"),
            max_images=args.max_misclassified,
        )


if __name__ == "__main__":
    main()
