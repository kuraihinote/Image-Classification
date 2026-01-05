import logging
import os
import pickle
from typing import List, Tuple

import numpy as np
import tensorflow as tf

CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR10_CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

logger = logging.getLogger(__name__)


def _load_batch(path: str) -> Tuple[np.ndarray, np.ndarray]:
    with open(path, "rb") as handle:
        batch = pickle.load(handle, encoding="bytes")
    data = batch[b"data"]
    labels = batch[b"labels"]
    images = data.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return images, np.array(labels, dtype=np.int64)


def _load_cifar10_from_dir(dir_path: str) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], List[str]]:
    train_images = []
    train_labels = []
    for idx in range(1, 6):
        batch_path = os.path.join(dir_path, f"data_batch_{idx}")
        images, labels = _load_batch(batch_path)
        train_images.append(images)
        train_labels.append(labels)
    x_train = np.concatenate(train_images, axis=0)
    y_train = np.concatenate(train_labels, axis=0)
    x_test, y_test = _load_batch(os.path.join(dir_path, "test_batch"))

    class_names = CIFAR10_CLASS_NAMES
    meta_path = os.path.join(dir_path, "batches.meta")
    if os.path.exists(meta_path):
        with open(meta_path, "rb") as handle:
            meta = pickle.load(handle, encoding="bytes")
        if b"label_names" in meta:
            class_names = [name.decode("utf-8") for name in meta[b"label_names"]]

    return (x_train, y_train), (x_test, y_test), class_names


def _download_and_extract(data_dir: str) -> str:
    os.makedirs(data_dir, exist_ok=True)
    try:
        file_path = tf.keras.utils.get_file(
            fname="cifar-10-python.tar.gz",
            origin=CIFAR10_URL,
            cache_dir=data_dir,
            cache_subdir="cifar10",
            extract=True,
        )
    except Exception as exc:
        raise RuntimeError(
            "Failed to download CIFAR-10. Check network access or dataset URL."
        ) from exc

    extracted_dir = os.path.join(os.path.dirname(file_path), "cifar-10-batches-py")
    if not os.path.isdir(extracted_dir):
        raise RuntimeError(
            "CIFAR-10 archive extracted, but expected folder not found: "
            f"{extracted_dir}"
        )
    return extracted_dir


def load_cifar10_arrays(
    data_dir: str,
) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], List[str]]:
    try:
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
        class_names = CIFAR10_CLASS_NAMES
        y_train = y_train.reshape(-1)
        y_test = y_test.reshape(-1)
        return (x_train, y_train), (x_test, y_test), class_names
    except Exception:
        logger.warning(
            "Keras CIFAR-10 loader failed. Falling back to manual download.",
            exc_info=True,
        )

    try:
        extracted_dir = _download_and_extract(data_dir)
        (x_train, y_train), (x_test, y_test), class_names = _load_cifar10_from_dir(
            extracted_dir
        )
        logger.info("Loaded CIFAR-10 from fallback download: %s", extracted_dir)
        return (x_train, y_train), (x_test, y_test), class_names
    except Exception as exc:
        logger.error("CIFAR-10 fallback download failed: %s", exc)
        raise RuntimeError(
            "CIFAR-10 download or extraction failed. Check network access or remove "
            "the corrupted cache directory."
        ) from exc


def split_train_val(
    x_train: np.ndarray,
    y_train: np.ndarray,
    val_split: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not 0.0 < val_split < 1.0:
        raise ValueError("val_split must be between 0 and 1")
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(x_train))
    val_size = int(len(x_train) * val_split)
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]
    return (
        x_train[train_indices],
        y_train[train_indices],
        x_train[val_indices],
        y_train[val_indices],
    )


def build_normalizer(x_train: np.ndarray) -> tf.keras.layers.Normalization:
    normalizer = tf.keras.layers.Normalization(axis=-1)
    # Normalizer expects inputs scaled to [0, 1].
    normalizer.adapt(x_train.astype("float32") / 255.0)
    return normalizer


def build_tf_datasets(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    batch_size: int,
    seed: int,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    options = tf.data.Options()
    options.experimental_deterministic = True

    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train))
    train_ds = train_ds.shuffle(
        buffer_size=len(x_train), seed=seed, reshuffle_each_iteration=True
    )
    train_ds = train_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    train_ds = train_ds.with_options(options)

    val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val))
    val_ds = val_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.with_options(options)

    test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test))
    test_ds = test_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.with_options(options)

    return train_ds, val_ds, test_ds


def load_data_splits(
    data_dir: str,
    val_split: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    (x_train, y_train), (x_test, y_test), class_names = load_cifar10_arrays(data_dir)
    x_train, y_train, x_val, y_val = split_train_val(x_train, y_train, val_split, seed)
    return x_train, y_train, x_val, y_val, x_test, y_test, class_names
