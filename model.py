from typing import Optional

import tensorflow as tf
from tensorflow.keras import layers, regularizers


def clone_normalizer(normalizer: tf.keras.layers.Normalization) -> tf.keras.layers.Normalization:
    new_layer = tf.keras.layers.Normalization(axis=-1)
    new_layer.build((None, None, None, 3))
    new_layer.set_weights(normalizer.get_weights())
    return new_layer


def build_preprocessing(
    normalizer: tf.keras.layers.Normalization,
    image_size: int,
    augment: bool = True,
    seed: Optional[int] = None,
) -> tf.keras.Sequential:
    # Preprocessing lives in the model so inference matches training exactly.
    layer_list = [layers.Resizing(image_size, image_size)]
    if augment:
        layer_list.extend(
            [
                layers.RandomFlip("horizontal", seed=seed),
                layers.RandomRotation(0.1, seed=seed),
                layers.RandomZoom(0.1, seed=seed),
            ]
        )
    layer_list.extend([layers.Rescaling(1.0 / 255.0), normalizer])
    return tf.keras.Sequential(layer_list, name="preprocess")


def build_custom_cnn(
    normalizer: tf.keras.layers.Normalization,
    image_size: int,
    num_classes: int,
    dropout_rate: float,
    l2_reg: float,
    seed: Optional[int],
) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(None, None, 3), name="image")
    x = build_preprocessing(normalizer, image_size, augment=True, seed=seed)(inputs)

    for filters in [32, 64, 128]:
        x = layers.Conv2D(
            filters,
            kernel_size=3,
            padding="same",
            kernel_regularizer=regularizers.l2(l2_reg),
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv2D(
            filters,
            kernel_size=3,
            padding="same",
            kernel_regularizer=regularizers.l2(l2_reg),
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(dropout_rate)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu", kernel_regularizer=regularizers.l2(l2_reg))(
        x
    )
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="custom_cnn")


def _build_transfer_base(model_name: str, image_size: int) -> tf.keras.Model:
    if model_name == "mobilenet":
        return tf.keras.applications.MobileNetV2(
            include_top=False,
            weights="imagenet",
            input_shape=(image_size, image_size, 3),
        )
    if model_name == "resnet":
        return tf.keras.applications.ResNet50(
            include_top=False,
            weights="imagenet",
            input_shape=(image_size, image_size, 3),
        )
    raise ValueError(f"Unsupported transfer model: {model_name}")


def build_transfer_model(
    normalizer: tf.keras.layers.Normalization,
    image_size: int,
    num_classes: int,
    model_name: str,
    base_trainable: bool,
    dropout_rate: float,
    fine_tune_at: Optional[int],
    seed: Optional[int],
) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(None, None, 3), name="image")
    x = build_preprocessing(normalizer, image_size, augment=True, seed=seed)(inputs)

    base_model = _build_transfer_base(model_name, image_size)
    base_model.trainable = base_trainable
    if base_trainable and fine_tune_at is not None:
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False

    x = base_model(x, training=base_trainable)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name=f"{model_name}_transfer")


def build_model(
    model_type: str,
    normalizer: tf.keras.layers.Normalization,
    image_size: int,
    num_classes: int,
    dropout_rate: float = 0.3,
    l2_reg: float = 1e-4,
    base_trainable: bool = False,
    fine_tune_at: Optional[int] = None,
    seed: Optional[int] = None,
) -> tf.keras.Model:
    if model_type == "custom":
        return build_custom_cnn(
            normalizer, image_size, num_classes, dropout_rate, l2_reg, seed
        )
    if model_type in {"mobilenet", "resnet"}:
        return build_transfer_model(
            normalizer,
            image_size,
            num_classes,
            model_type,
            base_trainable,
            dropout_rate,
            fine_tune_at,
            seed,
        )
    raise ValueError(f"Unknown model type: {model_type}")
