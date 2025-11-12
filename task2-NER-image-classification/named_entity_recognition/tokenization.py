"""
Tokenization and label alignment utilities for NER.

Handles text tokenization, label alignment, and padding for input preparation.
"""

import numpy as np
import tensorflow as tf
from transformers import DistilBertTokenizerFast
from named_entity_recognition.config import (
    NER_MODEL_NAME,
    NER_IGNORE_INDEX,
    NER_SEQUENCE_MAX_LENGTH,
)

def load_tokenizer(*, logger) -> DistilBertTokenizerFast:
    """Load and configure the DistilBERT tokenizer."""
    logger.debug("Loading DistilBERT tokenizer")
    tokenizer = DistilBertTokenizerFast.from_pretrained(NER_MODEL_NAME)
    logger.debug("Tokenizer vocabulary size: %d", tokenizer.vocab_size)
    return tokenizer


def split_text_into_words(data, *, logger):
    """
    Split the 'text' column and store as a new column 'tokens'.

    Args:
        data (pd.DataFrame): DataFrame with a 'text' column containing strings.
        logger (logging.Logger): Logger instance for logging messages.

    Returns:
        pd.DataFrame: The same DataFrame with a new 'tokens' column.
    """
    data = data.copy()
    data.loc[:, "tokens"] = data["text"].str.split()
    avg_tokens = data["tokens"].str.len().mean()

    logger.debug(
        "Tokenized %d samples into %.2f tokens on average.",
        len(data),
        avg_tokens,
    )

    return data


def char_entities_to_token_label_ids(tokens, entities, *, tag2id, logger):
    """
    Convert character-level entities to token-level label IDs using provided tokens.

    Args:
        tokens (list[str]): List of tokens for the text.
        entities (list): List of (start, end, label) tuples.
        tag2id (dict): Mapping from label string to integer ID.
        logger: Logger instance.

    Returns:
        list: List of label IDs for each token.
    """
    labels = ["O"] * len(tokens)

    # Map character indices to token indices
    char_to_token_idx = {}
    current_char = 0
    for i, token in enumerate(tokens):
        for j in range(len(token)):
            char_to_token_idx[current_char + j] = i
        current_char += len(token) + 1  # +1 for space

    # Assign entity labels
    for entity in entities:
        if isinstance(entity, (list, tuple)) and len(entity) == 3:
            start, end, label = entity
            token_indices = set()
            for char_idx in range(start, end):
                if char_idx in char_to_token_idx:
                    token_indices.add(char_to_token_idx[char_idx])
            for idx in token_indices:
                labels[idx] = label
        else:
            logger.warning("Malformed entity: %s", entity)

    label_ids = [tag2id.get(l, tag2id["O"]) for l in labels]
    return label_ids


def align_labels_with_tokens(data, tag2id, *, logger):
    """
    Align entity spans to token-level labels and create 'token_label_ids' column.

    Args:
        data (pd.DataFrame):
            Must contain 'tokens' and 'entities' columns.
        tag2id (dict):
            Mapping from label string to integer ID.
        logger (logging.Logger, optional):
            Logger instance for progress and debug messages.

    Returns:
        pd.DataFrame:
            DataFrame with an added 'token_label_ids' column.
    """
    logger.debug(
        "Aligning token labels for %d samples (available tags: %d)",
        len(data),
        len(tag2id),
    )

    data["token_label_ids"] = data.apply(
        lambda row: char_entities_to_token_label_ids(
            row["tokens"], row["entities"], tag2id=tag2id, logger=logger
        ),
        axis=1,
    )

    logger.debug("Successfully aligned token labels for all samples.")

    return data


def pad_token_labels(data, tag2id, max_len=NER_SEQUENCE_MAX_LENGTH, *, logger):
    """
    Pad token label sequences in a single DataFrame to a fixed length.

    Args:
        data (pd.DataFrame): Must contain a 'token_label_ids' column (list of label IDs per token).
        tag2id (dict): Mapping from tag string to ID, must include 'O'.
        max_len (int): Maximum sequence length for padding/truncation.
        logger: Logger instance for logging messages.

    Returns:
        np.ndarray: Padded label array of shape (num_samples, max_len).
    """
    if "token_label_ids" not in data.columns:
        raise ValueError("DataFrame must contain a 'token_label_ids' column")

    labels = data["token_label_ids"].values.tolist()

    padded_labels = tf.keras.utils.pad_sequences(
        labels,
        maxlen=max_len,
        dtype="int32",
        padding="post",
        truncating="post",
        value=tag2id.get("O", 0),
    )
    logger.debug(
        "Padded %d sequences to max length %d (example shape: %s)",
        len(labels),
        max_len,
        padded_labels.shape,
    )

    return np.array(padded_labels)


def tokenize_and_align_labels(
    tokenizer,
    examples,
    tags,
    max_length=NER_SEQUENCE_MAX_LENGTH,
    label_all_word_tokens=True,
    *,
    logger
):
    """
    Tokenize input texts and align word-level label IDs to subword tokens.

    Args:
        tokenizer: Hugging Face tokenizer (e.g., DistilBertTokenizerFast).
        examples (list[str]): List of text samples.
        tags (list[list[int]]): List of label sequences (word-level IDs) for each example.
        max_length (int): Maximum sequence length for tokenization.
        label_all_tokens (bool): Whether to propagate word label to all subword tokens.
        logger: Logger instance for logging messages.

    Returns:
        dict: Tokenized inputs with 'input_ids', 'attention_mask', and 'labels'.
    """
    tokenized_inputs = tokenizer(
        examples,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="tf",
        is_split_into_words=False,
    )

    aligned_labels = []

    for i, label in enumerate(tags):
        # Get word_ids for each token (None for special tokens)
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []

        for word_idx in word_ids:
            if word_idx is None:
                # Special token, ignore in loss
                label_ids.append(NER_IGNORE_INDEX)
            elif word_idx != previous_word_idx:
                # First token of a word
                label_ids.append(label[word_idx])
            else:
                # Subsequent token of a word
                label_ids.append(
                    label[word_idx] if label_all_word_tokens else NER_IGNORE_INDEX
                )
            previous_word_idx = word_idx

        aligned_labels.append(label_ids)

    # Add aligned labels to tokenized inputs
    tokenized_inputs["labels"] = tf.constant(aligned_labels, dtype=tf.int32)

    logger.debug(
        "Tokenized %d samples with max length %d",
        len(examples),
        max_length,
    )

    return tokenized_inputs
