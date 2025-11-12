"""
Evaluation utilities for NER models.

Provides functions for computing metrics and generating
classification reports for token classification tasks.
"""

from typing import Dict

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report

from named_entity_recognition.config import NER_IGNORE_INDEX

def evaluate_token_classification(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
    id2tag: Dict[int, str],
    ignore_index: int = NER_IGNORE_INDEX,
    *,
    logger
) -> str:
    """
    Evaluate a token classification model (NER/POS) and produce a classification report.

    Args:
        model: Trained tf.keras.Model.
        dataset: Batched tf.data.Dataset yielding (inputs, labels).
        id2tag: Dict mapping label IDs → label strings.
        ignore_index: Label ID to ignore in evaluation.
        logger: Logger instance.

    Returns:
        report: Classification report string from sklearn.
    """
    # Step 1: Predict logits for the entire dataset
    all_logits = model.predict(dataset, verbose=1)

    # Step 2: Concatenate all true labels
    all_labels = np.concatenate([y.numpy() for _, y in dataset], axis=0)

    # Step 3: Compute predicted class IDs
    all_preds = np.argmax(all_logits, axis=-1)

    # Step 4: Mask ignored tokens
    mask = all_labels != ignore_index
    filtered_preds = all_preds[mask]
    filtered_labels = all_labels[mask]

    # Step 5: Get all possible labels and their names
    labels = sorted(id2tag.keys())
    target_names = [id2tag[i] for i in labels]

    # Step 6: Optional logging
    if logger is not None:
        logger.info("Evaluating token classification:")
        logger.info("Number of tokens (after masking): %d", len(filtered_labels))
        predicted_classes = set(filtered_preds)
        logger.info("Predicted classes: %s", [id2tag[i] for i in predicted_classes])
        logger.info("All possible classes: %s", target_names)
        logger.info("Ignored index count: %d", np.sum(~mask))

    # Step 7: Generate sklearn classification report with explicit labels
    report = classification_report(
        filtered_labels,
        filtered_preds,
        labels=labels,
        target_names=target_names,
        digits=4,
        zero_division=0,
    )

    return report
