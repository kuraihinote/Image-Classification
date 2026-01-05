import argparse
import logging
import os

from typing import Optional

import numpy as np
import tensorflow as tf
from PIL import Image

import data_loader
from utils import load_json, set_global_determinism, setup_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference on a single image.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--class-names", type=str, default=None)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-level", type=str, default="INFO")
    return parser.parse_args()


def load_class_names(model_path: str, override_path: Optional[str]) -> list:
    if override_path and not os.path.exists(override_path):
        logger.warning("Class names file not found: %s", override_path)
    if override_path and os.path.exists(override_path):
        payload = load_json(override_path)
        class_names = payload.get("class_names")
        if class_names:
            return class_names
    metadata_path = os.path.join(os.path.dirname(model_path), "class_names.json")
    if os.path.exists(metadata_path):
        payload = load_json(metadata_path)
        class_names = payload.get("class_names")
        if class_names:
            return class_names
    return data_loader.CIFAR10_CLASS_NAMES


def load_image(path: str) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    return np.array(image)


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    set_global_determinism(args.seed)

    model = tf.keras.models.load_model(args.model_path)
    class_names = load_class_names(args.model_path, args.class_names)

    image = load_image(args.image)
    logits = model.predict(np.expand_dims(image, axis=0), verbose=0)[0]
    top_indices = np.argsort(logits)[::-1][: args.top_k]

    for idx in top_indices:
        logger.info("Prediction: %s (%.2f%%)", class_names[idx], logits[idx] * 100)


if __name__ == "__main__":
    main()
