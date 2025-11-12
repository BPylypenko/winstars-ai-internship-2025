"""
Model architecture for NER.

Defines functions to build and configure
DistilBERT-based token classification models
for named entity recognition.
"""

import tensorflow as tf
from keras_hub.models import DistilBertBackbone
from tensorflow.keras.regularizers import L2

from named_entity_recognition.config import NER_DROPOUT_RATE, NER_L2_REG, NER_SEQUENCE_MAX_LENGTH


def create_ner_model(
    num_labels,
    *,
    max_len=NER_SEQUENCE_MAX_LENGTH,
    dropout_rate=NER_DROPOUT_RATE,
    l2_reg=NER_L2_REG,
    logger
):
    """
    Create a DistilBERT-based token classification model for NER.

    Args:
        num_labels (int): Number of NER labels (output classes).
        max_len (int): Maximum sequence length.
        dropout_rate (float): Dropout rate before the classifier.
        l2_reg (float): L2 regularization for the classifier dense layer.
        logger (logging.Logger): Logger instance for logging model details.

    Returns:
        model (tf.keras.Model): Token classification model.
        backbone (DistilBertBackbone): The DistilBERT backbone.
    """
    logger.debug(
        "Initializing DistilBERT NER model with %d labels, max_len=%d, dropout=%.3f, l2_reg=%.5f",
        num_labels,
        max_len,
        dropout_rate,
        l2_reg,
    )

    # Load DistilBERT backbone
    backbone = DistilBertBackbone.from_preset("distil_bert_base_en_uncased")
    logger.debug("Loaded DistilBERT backbone.")

    # Model inputs
    input_ids = tf.keras.Input(shape=(max_len,), dtype=tf.int32, name="input_ids")
    attention_mask = tf.keras.Input(
        shape=(max_len,), dtype=tf.int32, name="attention_mask"
    )

    # Backbone output
    token_embeddings = backbone({"token_ids": input_ids, "padding_mask": attention_mask})
    logger.debug("Obtained token embeddings from backbone.")

    # Classifier head
    classifier_head = tf.keras.Sequential(
        [
            tf.keras.layers.Dropout(dropout_rate, name="classifier_dropout"),
            tf.keras.layers.Dense(
                num_labels,
                activation=None,
                kernel_regularizer=L2(l2_reg),
                name="classifier_dense",
            ),
        ],
        name="classifier",
    )
    logger.debug("Created classifier head.")

    logits = classifier_head(token_embeddings)

    # Build model
    model = tf.keras.Model(
        inputs=[input_ids, attention_mask],
        outputs=logits,
        name="DistilBERT_TokenClassifier",
    )

    logger.debug("Model built.")
    model.summary(print_fn=logger.debug)

    return model


def freeze_distilbert_layers(model, *, layer_names=None, freeze_backbone=False, logger):
    """
    Freeze selected layers of the DistilBERT backbone inside a Keras model.

    Args:
        model (tf.keras.Model): The Keras model containing a DistilBERT backbone.
        layer_names (list[str] or None): List of layer names to freeze. If None, freezes nothing.
        freeze_backbone (bool): If True, freezes all backbone layers.
        logger: Logger instance for logging messages.

    Returns:
        tf.keras.Model: The model with frozen layers.
    """
    logger.debug(
        "Freezing layers - specific layers: %s, freeze_backbone: %s",
        bool(layer_names),
        freeze_backbone,
    )

    # Get the DistilBERT backbone
    try:
        backbone = model.get_layer("distil_bert_backbone")
        logger.debug("Found DistilBERT backbone with %d layers", len(backbone.layers))
    except ValueError as e:
        logger.error("Failed to find DistilBERT backbone: %s", str(e))
        raise ValueError("Model does not contain a layer named 'distil_bert_backbone'.")

    # Freeze specific layers
    if layer_names:
        frozen_count = 0
        not_found_count = 0
        for name in layer_names:
            try:
                layer = backbone.get_layer(name)
                layer.trainable = False
                frozen_count += 1
                logger.debug("Froze layer: %s", name)
            except ValueError:
                not_found_count += 1
                logger.warning("Layer %s not found in backbone", name)

        logger.debug(
            "Froze %d specific layers, %d layers not found",
            frozen_count,
            not_found_count,
        )

    # Freeze the entire backbone if requested
    if freeze_backbone:
        backbone.trainable = False
        trainable_params = sum(tf.size(var) for var in backbone.trainable_variables)
        total_params = sum(tf.size(var) for var in backbone.variables)
        logger.debug(
            "Froze entire backbone. Trainable parameters: %d -> 0 (total: %d)",
            trainable_params,
            total_params,
        )

    # Log final trainable status
    trainable_count = len(model.trainable_variables)
    total_count = len(model.variables)
    logger.debug(
        "Model trainable status - Trainable vars: %d/%d (%.1f%%)",
        trainable_count,
        total_count,
        100.0 * trainable_count / total_count,
    )

    return model


def unfreeze_distilbert_top_layers(model, *, train_layers_from=0, logger):
    """
    Unfreeze the top N transformer layers of a DistilBERT backbone inside a model.

    Args:
        model (tf.keras.Model): The Keras model containing a DistilBERT backbone.
        train_layers_from (int): Index of the transformer layer from which to start unfreezing
                                 (0 = first layer, higher = deeper layers).
        logger: Logger instance for logging messages.

    Returns:
        None
    """
    # Get the DistilBERT backbone
    try:
        distil_bert = model.get_layer("distil_bert_backbone")
    except ValueError:
        raise ValueError("Model does not contain a layer named 'distil_bert_backbone'.")

    # Collect all transformer layers
    transformer_layers = [
        l for l in distil_bert.layers if "transformer" in l.name.lower()
    ]

    for i, layer in enumerate(transformer_layers):
        if i >= train_layers_from:
            layer.trainable = True
        logger.debug("Layer %d: %s, trainable=%s", i, layer.name, layer.trainable)

    return model
