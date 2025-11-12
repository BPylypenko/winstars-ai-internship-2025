"""
Custom metrics for NER.

Defines accuracy and masked accuracy metrics for evaluating token classification models.
"""

import tensorflow as tf
from named_entity_recognition.config import NER_IGNORE_INDEX


@tf.keras.utils.register_keras_serializable(package="CustomMetrics")
def create_masked_accuracy(ignore_index=NER_IGNORE_INDEX):
    """
    Returns a masked accuracy function for token-level tasks,
    ignoring the specified `ignore_index` positions.

    Args:
        ignore_index (int): Token label to ignore in accuracy calculation.

    Returns:
        function: A Keras-compatible masked accuracy function.
    """

    def masked_accuracy(y_true, y_pred):
        """
        Computes token-level accuracy for sequences while ignoring masked positions.

        Args:
            y_true (tf.Tensor): True token labels, shape (batch_size, seq_len), with masked positions as `ignore_index`.
            y_pred (tf.Tensor): Predicted logits or probabilities, shape (batch_size, seq_len, num_classes).

        Returns:
            tf.Tensor: Scalar tensor representing the masked accuracy.
        """
        y_true = tf.cast(y_true, tf.int32)
        mask = tf.not_equal(y_true, ignore_index)  # True for valid positions
        y_true_safe = tf.where(
            mask, y_true, 0
        )  # replace masked positions to avoid errors

        y_pred_labels = tf.argmax(y_pred, axis=-1, output_type=tf.int32)
        matches = tf.cast(tf.equal(y_true_safe, y_pred_labels), tf.float32) * tf.cast(
            mask, tf.float32
        )

        return tf.reduce_sum(matches) / (tf.reduce_sum(tf.cast(mask, tf.float32)) + 1e-8)

    return masked_accuracy


@tf.keras.utils.register_keras_serializable(package="CustomMetrics")
def create_class_weighted_masked_accuracy(
    class_weights_tensor,
    ignore_index=NER_IGNORE_INDEX,
    name="class_weighted_masked_accuracy",
):
    """
    Factory function to create a Keras-compatible token-level accuracy metric that applies
    class weighting and ignores masked positions.

    Args:
        class_weights_tensor (tf.Tensor or array-like): Tensor/array of shape (num_classes,)
            containing weights for each class.
        ignore_index (int): Label value to ignore in accuracy calculation (default -100).
        name (str): Name of the returned metric function.

    Returns:
        function: Keras metric function (y_true, y_pred) -> scalar weighted masked accuracy.
    """
    # Ensure class weights are a Tensor
    if not isinstance(class_weights_tensor, tf.Tensor):
        class_weights_tensor = tf.constant(class_weights_tensor, dtype=tf.float32)

    def class_weighted_masked_accuracy(y_true, y_pred):
        """
        Inner metric function that computes class-weighted accuracy ignoring masked positions.
        """
        y_true = tf.cast(y_true, tf.int32)
        mask = tf.not_equal(y_true, ignore_index)
        float_mask = tf.cast(mask, tf.float32)

        y_pred_labels = tf.argmax(y_pred, axis=-1, output_type=tf.int32)
        matches = tf.cast(tf.equal(y_true, y_pred_labels), tf.float32)
        masked_matches = matches * float_mask

        y_true_for_gather = tf.where(mask, y_true, 0)
        weights_per_location = tf.gather(class_weights_tensor, y_true_for_gather)

        weighted_matches = masked_matches * weights_per_location
        masked_weights = float_mask * weights_per_location

        numerator = tf.reduce_sum(weighted_matches)
        denominator = tf.reduce_sum(masked_weights) + 1e-8

        return numerator / denominator

    # Serialization hook for Keras
    def get_config():
        return {
            "class_weights_tensor": class_weights_tensor.numpy().tolist(),
            "ignore_index": ignore_index,
            "name": name,
        }

    class_weighted_masked_accuracy.get_config = get_config
    class_weighted_masked_accuracy.__name__ = name

    return class_weighted_masked_accuracy


# -------------------------------------------------------------
# You do NOT register the inner function; you register the factory function.
# The factory function's name is what Keras uses for serialization.
# -------------------------------------------------------------
