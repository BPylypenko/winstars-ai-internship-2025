"""
Data loading and preprocessing utilities for NER.

Handles reading datasets, splitting data, and preparing inputs for model training and evaluation.
"""

import ast
import json
from collections import Counter
from typing import Dict, List, Tuple

import pandas as pd
import tensorflow as tf
from named_entity_recognition.tokenization import (
    align_labels_with_tokens,
    pad_token_labels,
    split_text_into_words,
    tokenize_and_align_labels,
)
from named_entity_recognition.config import (
    NER_BATCH_SIZE,
    NER_IGNORE_INDEX,
    NER_SEQUENCE_MAX_LENGTH,
)


def load_data(data_path: str, *, logger) -> pd.DataFrame:
    """Load data from a file into a pandas DataFrame."""
    logger.debug("Loading data from %s", data_path)
    data = pd.read_csv(data_path)
    logger.debug("Loaded %d records", len(data))

    # Convert string representation of entities to actual list of tuples
    if "entities" in data.columns:
        data["entities"] = data["entities"].apply(
            lambda x: ast.literal_eval(x) if isinstance(x, str) else x
        )

    return data


def split_data(
    data: pd.DataFrame, val_split: float, *, logger
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split data into training and validation sets."""
    val_size = int(len(data) * val_split)
    indices = range(len(data))
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    train_data = data.iloc[train_indices]
    val_data = data.iloc[val_indices]

    logger.debug(
        "Split data: %d training, %d validation samples", len(train_data), len(val_data)
    )
    return train_data, val_data


def load_class_mapping(
    data: pd.DataFrame, class_mapping_file: str, *, logger
) -> Tuple[Dict, Dict, List]:
    """
    Create or load class mapping for NER tags, ensuring 'O' class is present.
    Mapping file structure: { "0": "cat", "1": "dog", ... }
    """
    mapping_needs_update = False

    # Try to load mapping from file
    try:
        with open(class_mapping_file, "r", encoding="utf-8") as f:
            id2tag = {int(k): v for k, v in json.load(f).items()}
            logger.debug("Loaded existing class mapping from %s", class_mapping_file)
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        # If loading fails, create mapping from data
        unique_tags = sorted(list(set(data["tags"].explode())))
        id2tag = {i: tag for i, tag in enumerate(unique_tags)}
        logger.debug("Created new class mapping from data.")
        mapping_needs_update = True

    # Ensure 'O' class is present
    if "O" not in id2tag.values():
        new_id = max(id2tag.keys(), default=-1) + 1
        id2tag[new_id] = "O"
        logger.warning("'O' class was missing and has been added to the mapping.")
        mapping_needs_update = True

    # Build tag2id and unique_tags from id2tag
    tag2id = {tag: idx for idx, tag in id2tag.items()}
    unique_tags = list(tag2id.keys())

    # Save mapping if it was created or updated
    if mapping_needs_update:
        with open(class_mapping_file, "w", encoding="utf-8") as f:
            json.dump(id2tag, f, indent=2)
        logger.debug("Updated class mapping saved to %s", class_mapping_file)

    return id2tag, tag2id, unique_tags


def prepare_data(
    data: pd.DataFrame,
    tag2id: Dict,
    tokenizer,
    *,
    max_length=512,
    batch_size=32,
    shuffle=False,
    label_all_word_tokens=True,
    logger,
) -> tf.data.Dataset:
    """
    Prepare a TensorFlow dataset for NER from a DataFrame with 'text' and 'entities' columns.

    Steps:
        1. Split text into tokens.
        2. Align entity spans to token-level label IDs.
        3. Pad/truncate label sequences.
        4. Tokenize text and align labels for subword tokens.
        5. Return a tf.data.Dataset.

    Args:
        data (pd.DataFrame): DataFrame with 'text' and 'entities' columns.
        tag2id (dict): Mapping from tag string to integer ID.
        tokenizer: Hugging Face tokenizer instance.
        max_length (int): Maximum sequence length.
        batch_size (int): Batch size for dataset.
        shuffle (bool): Whether to shuffle the dataset.
        label_all_word_tokens (bool): Assign word labels to all subword tokens.
        logger: Logger instance.

    Returns:
        tf.data.Dataset: Batched and prefetched TensorFlow dataset.
    """
    logger.debug("Preparing NER dataset from raw data...")

    # Step 1: Split text into tokens
    data = split_text_into_words(data, logger=logger)

    # Step 2: Align entity spans to token-level label IDs
    data = align_labels_with_tokens(data, tag2id=tag2id, logger=logger)

    # Step 3: Pad/truncate label sequences
    padded_labels = pad_token_labels(
        data, tag2id=tag2id, max_len=max_length, logger=logger
    )
    data["token_label_ids"] = padded_labels.tolist()

    # Step 4: Tokenize text and align labels for subword tokens
    tokenized_inputs = tokenize_and_align_labels(
        tokenizer=tokenizer,
        examples=data["text"].tolist(),
        tags=data["token_label_ids"].tolist(),
        max_length=max_length,
        label_all_word_tokens=label_all_word_tokens,
        logger=logger,
    )

    # Step 5: Build tf.data.Dataset
    dataset = tf.data.Dataset.from_tensor_slices(
        (
            {
                "input_ids": tokenized_inputs["input_ids"],
                "attention_mask": tokenized_inputs["attention_mask"],
            },
            tokenized_inputs["labels"],
        )
    )

    if shuffle:
        dataset = dataset.shuffle(buffer_size=len(data))

    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    logger.debug("NER dataset prepared: %d samples, batch size %d", len(data), batch_size)
    return dataset


def prepare_all_datasets(
    train_data: pd.DataFrame,
    val_data: pd.DataFrame,
    test_data: pd.DataFrame,
    tag2id: Dict,
    tokenizer,
    *,
    max_length=NER_SEQUENCE_MAX_LENGTH,
    batch_size=NER_BATCH_SIZE,
    label_all_word_tokens=True,
    logger,
) -> Dict[str, tf.data.Dataset]:
    """
    Prepare TensorFlow datasets for train, validation, and test splits.

    Args:
        train_data (pd.DataFrame): Training data with 'text' and 'entities' columns.
        val_data (pd.DataFrame): Validation data with 'text' and 'entities' columns.
        test_data (pd.DataFrame): Test data with 'text' and 'entities' columns.
        tag2id (dict): Mapping from tag string to integer ID.
        tokenizer: Hugging Face tokenizer instance.
        max_length (int): Maximum sequence length.
        batch_size (int): Batch size for dataset.
        label_all_word_tokens (bool): Assign word labels to all subword tokens.
        logger: Logger instance.

    Returns:
        Dict[str, tf.data.Dataset]: Dictionary with keys 'train', 'val', 'test' and corresponding tf.data.Dataset objects.
    """
    splits = [
        ("train", train_data, True),
        ("val", val_data, False),
        ("test", test_data, False),
    ]

    datasets = {}
    for name, split_data, shuffle in splits:
        if split_data is not None:
            datasets[name] = prepare_data(
                split_data,
                tag2id,
                tokenizer,
                max_length=max_length,
                batch_size=batch_size,
                shuffle=shuffle,
                label_all_word_tokens=label_all_word_tokens,
                logger=logger,
            )
    return datasets


def compute_ner_class_weights(dataset, tag2id, *, logger):
    """
    Compute class weights for NER token labels based on inverse token frequency.

    Args:
        dataset (tf.data.Dataset): Dataset yielding (inputs, labels) tuples.
        tag2id (dict): Mapping from tag string to integer ID.
        logger: Logger instance for logging messages.

    Returns:
        tuple:
            - class_weights_by_id (dict): Mapping from class ID to normalized weight.
            - class_weights_tensor (tf.Tensor): Tensor of shape (num_classes,) for use in loss.
    """

    # --- Flatten all labels in the dataset, ignoring masked indices (IGNORE_INDEX) ---
    all_labels_flat = []
    for _, labels in dataset:
        labels_np = labels.numpy().flatten()
        labels_np = labels_np[labels_np != NER_IGNORE_INDEX]  # ignore masked positions
        all_labels_flat.extend(labels_np)

    # --- Count frequencies ---
    counts = Counter(all_labels_flat)

    # --- Compute inverse frequency weights ---
    class_weights_dict = {}
    for tag, idx in tag2id.items():
        class_weights_dict[tag] = 1.0 / counts[idx] if idx in counts else 0.0

    # --- Normalize weights so that sum(weights) = num_classes ---
    num_classes = len(tag2id)
    total_weight = sum(class_weights_dict.values())
    if total_weight > 0:
        scale_factor = num_classes / total_weight
        class_weights_dict = {k: v * scale_factor for k, v in class_weights_dict.items()}

    # --- Map weights by class ID ---
    class_weights_by_id = {
        tag2id[tag]: weight for tag, weight in class_weights_dict.items()
    }

    # --- Tensor version for loss function ---
    class_weights_tensor = tf.constant(
        [class_weights_by_id[i] for i in range(num_classes)], dtype=tf.float32
    )

    logger.debug(
        "Computed class weights for %d classes. Sum: %f",
        num_classes,
        float(tf.reduce_sum(class_weights_tensor)),
    )
    return class_weights_by_id, class_weights_tensor
