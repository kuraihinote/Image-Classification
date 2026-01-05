import json
import logging
import os
import random
from typing import Iterable, List, Tuple

import numpy as np
import tensorflow as tf


def setup_logging(log_level: str = "INFO") -> None:
    if logging.getLogger().handlers:
        return
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def set_global_determinism(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        # Not available on older TF versions.
        pass


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_json(path: str, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def parse_float_list(values: str) -> List[float]:
    return [float(v.strip()) for v in values.split(",") if v.strip()]


def parse_int_list(values: str) -> List[int]:
    return [int(v.strip()) for v in values.split(",") if v.strip()]


def compute_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int
) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true_label, pred_label in zip(y_true, y_pred):
        cm[true_label, pred_label] += 1
    return cm


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int
) -> Tuple[dict, np.ndarray]:
    cm = compute_confusion_matrix(y_true, y_pred, num_classes)
    total = cm.sum()
    accuracy = float(np.trace(cm) / total) if total else 0.0
    tp = np.diag(cm).astype(np.float64)
    precision = np.divide(
        tp,
        cm.sum(axis=0),
        out=np.zeros_like(tp, dtype=np.float64),
        where=cm.sum(axis=0) != 0,
    )
    recall = np.divide(
        tp,
        cm.sum(axis=1),
        out=np.zeros_like(tp, dtype=np.float64),
        where=cm.sum(axis=1) != 0,
    )
    metrics = {
        "accuracy": accuracy,
        "precision_macro": float(np.mean(precision)),
        "recall_macro": float(np.mean(recall)),
    }
    return metrics, cm


def save_confusion_matrix_plot(
    cm: np.ndarray, class_names: Iterable[str], path: str
) -> None:
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(1, 1, 1)
    ax.imshow(cm, cmap="Blues")
    ax.set_title("Confusion Matrix")
    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_misclassified_grid(
    images: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Iterable[str],
    path: str,
    max_images: int = 25,
) -> None:
    import matplotlib.pyplot as plt

    indices = np.where(y_true != y_pred)[0]
    if len(indices) == 0:
        return
    num_images = min(max_images, len(indices))
    selected = indices[:num_images]
    grid_size = int(np.ceil(np.sqrt(num_images)))
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(10, 10))
    axes = np.array(axes).reshape(grid_size, grid_size)
    for i, ax in enumerate(axes.flat):
        if i >= num_images:
            ax.axis("off")
            continue
        idx = selected[i]
        ax.imshow(images[idx].astype(np.uint8))
        title = f"T:{class_names[y_true[idx]]} P:{class_names[y_pred[idx]]}"
        ax.set_title(title, fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
