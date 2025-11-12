"""
Inference utilities for NER models.

Supports loading trained models and running predictions on new text inputs.
"""

import json

import numpy as np
import pandas as pd
import tensorflow as tf
from named_entity_recognition.losses import (
    WeightedSparseCategoricalCrossentropyWithIgnore,
)
from named_entity_recognition.metrics import (
    create_class_weighted_masked_accuracy,
    create_masked_accuracy,
)
from named_entity_recognition.tokenization import (
    load_tokenizer,
    tokenize_and_align_labels,
)
from named_entity_recognition.config import NER_IGNORE_INDEX, NER_SEQUENCE_MAX_LENGTH

def load_model_for_inference(model_path, num_classes, ignore_index=NER_IGNORE_INDEX):
    """
    Load a trained NER model with custom objects for inference.

    Args:
        model_path (str): Path to the saved model.
        num_classes (int): Number of classes in the dataset.
        ignore_index (int): Index to ignore in masked accuracy/loss.

    Returns:
        tf.keras.Model: Loaded model.
    """
    model = tf.keras.models.load_model(
        model_path,
        custom_objects={
            "masked_accuracy": create_masked_accuracy(ignore_index=ignore_index),
            "weighted_accuracy": create_class_weighted_masked_accuracy(
                class_weights_tensor=tf.ones(num_classes),
                name="weighted_accuracy",
                ignore_index=ignore_index,
            ),
            "loss": WeightedSparseCategoricalCrossentropyWithIgnore(
                class_weights=tf.ones(num_classes),
                ignore_class=ignore_index,
                from_logits=True,
            ),
        },
        compile=False,
    )
    return model


def tokenize_text_for_inference(
    tokenizer, text, max_length=NER_SEQUENCE_MAX_LENGTH, ignore_index=NER_IGNORE_INDEX, *, logger
):
    """
    Tokenize input text and prepare input dictionary for the model.

    Args:
        tokenizer: Hugging Face tokenizer.
        text (str): Input text.
        max_length (int): Maximum sequence length.

    Returns:
        tuple: (tokenized_input_dict, label_mask)
    """
    tokenized_text = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="tf",
        is_split_into_words=False,
    )

    dummy_labels = np.zeros_like(tokenized_text["input_ids"], dtype=np.int32)
    outputs = tokenize_and_align_labels(
        tokenizer, [text], dummy_labels, max_length=max_length, logger=logger
    )

    label_mask = tf.not_equal(outputs["labels"], ignore_index)

    tokenized_input = {
        "input_ids": tokenized_text["input_ids"],
        "attention_mask": tokenized_text["attention_mask"],
    }

    return tokenized_input, tokenized_text, label_mask


def decode_predictions(tokenizer, predictions, tokenized_text, label_mask, id2tag):
    """
    Convert model predictions to token-level labels and tokens.

    Args:
        tokenizer: Hugging Face tokenizer.
        predictions: Model output logits.
        tokenized_text: Original tokenized input (dict).
        label_mask: Mask of valid tokens (boolean tensor).
        id2tag: Mapping from class IDs to labels.

    Returns:
        pd.DataFrame: Tokens and predicted labels.
    """
    predicted_class_ids = np.argmax(predictions, axis=-1)
    filtered_ids = tf.boolean_mask(predicted_class_ids, label_mask).numpy()
    predicted_tags = [id2tag[i] for i in filtered_ids]

    tokens = tokenizer.convert_ids_to_tokens(tokenized_text["input_ids"][0])
    tokens_filtered = tokens_filtered = (
        tf.boolean_mask(
            tf.constant([tokens]),  # shape (1, 512)
            label_mask,  # shape (1, 512)
        )
        .numpy()
        .tolist()
    )
    tokens_filtered = [
        t.decode("utf-8") if isinstance(t, bytes) else t for t in tokens_filtered
    ]

    return pd.DataFrame({"token": tokens_filtered, "predicted_label": predicted_tags})


def predict_text(
    text: str, model_path: str, class_mapping_file: str, verbose: int, *, logger
):
    """
    Perform NER inference on a single text string using a trained model.

    Args:
        text: str, input text
        model_path: str, path to trained model
        class_mapping_file: str, path to id2tag JSON
        logger: Logger instance

    Returns:
        pd.DataFrame: DataFrame with token-level predictions.
    """

    # Load class mapping
    with open(class_mapping_file, "r", encoding="utf-8") as f:
        id2tag = {int(k): v for k, v in json.load(f).items()}
        num_classes = len(id2tag)

    tokenizer = load_tokenizer(logger=logger)
    model = load_model_for_inference(
        model_path, num_classes=num_classes, ignore_index=NER_IGNORE_INDEX
    )

    tokenized_input, tokenized_text, label_mask = tokenize_text_for_inference(
        tokenizer=tokenizer,
        text=text,
        max_length=NER_SEQUENCE_MAX_LENGTH,
        ignore_index=NER_IGNORE_INDEX,
        logger=logger,
    )
    predictions = model.predict(tokenized_input, verbose=verbose)
    df = decode_predictions(
        tokenizer=tokenizer,
        predictions=predictions,
        tokenized_text=tokenized_text,
        label_mask=label_mask,
        id2tag=id2tag,
    )

    # df has columns ["token", "predicted_label"]
    tokens = df["token"].tolist()
    predicted_classes = df["predicted_label"].tolist()

    # Log first N tokens with their predicted labels
    N = 50
    token_label_pairs = list(zip(tokens[:N], predicted_classes[:N]))
    logger.info("Predicted tokens and labels (first %d): %s", N, token_label_pairs)
    logger.debug(df)
    return df
