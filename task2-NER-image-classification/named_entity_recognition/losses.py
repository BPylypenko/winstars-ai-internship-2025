"""
Custom loss functions for NER.

Implements loss functions that support class weighting
and ignoring specific indices for token classification.
"""

import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="CustomLosses")
class WeightedSparseCategoricalCrossentropyWithIgnore(tf.keras.losses.Loss):
    """
    Sparse categorical crossentropy loss for token-level classification tasks (e.g., NER),
    with support for class weighting and ignoring specific token indices.

    This loss is useful when:
      - Some token positions should be ignored in the loss computation (e.g., padding or subword tokens),
        typically marked with a special `ignore_class` value (default: -100).
      - Classes are imbalanced and should be weighted differently.

    Args:
        class_weights (array-like or tf.Tensor): 1D array or tensor of shape (num_classes,) containing
            weights for each class.
        ignore_class (int, optional): Class label to ignore in the loss computation. Default: -100.
        from_logits (bool, optional): Whether `y_pred` is provided as logits (True) or probabilities (False). Default: True.
        name (str, optional): Name for the loss. Default: "weighted_loss".

    Usage:
        loss_fn = WeightedSparseCategoricalCrossentropyWithIgnore(class_weights=class_weights_tensor)
        model.compile(optimizer=optimizer, loss=loss_fn, metrics=[...])
    """

    def __init__(
        self, class_weights, ignore_class=-100, from_logits=True, name="weighted_loss"
    ):
        super().__init__(name=name)
        self.class_weights = tf.constant(class_weights, dtype=tf.float32)
        self.ignore_class = ignore_class
        self.from_logits = from_logits

    def call(self, y_true, y_pred):
        """
        Compute the weighted sparse categorical crossentropy loss, ignoring masked tokens.

        Args:
            y_true (tf.Tensor): True class labels, shape (batch_size, seq_len).
            y_pred (tf.Tensor): Predicted logits or probabilities, shape (batch_size, seq_len, num_classes).

        Returns:
            tf.Tensor: Scalar tensor representing the mean weighted loss over valid tokens.
        """
        y_true = tf.cast(y_true, tf.int32)
        mask = tf.not_equal(y_true, self.ignore_class)
        mask_f = tf.cast(mask, tf.float32)
        y_true_clipped = tf.where(mask, y_true, 0)

        per_token_loss = tf.keras.losses.sparse_categorical_crossentropy(
            y_true_clipped, y_pred, from_logits=self.from_logits
        )

        token_weights = tf.gather(self.class_weights, y_true_clipped)
        weighted_loss = per_token_loss * token_weights * mask_f
        count_valid_tokens = tf.reduce_sum(mask_f)
        return tf.reduce_sum(weighted_loss) / (count_valid_tokens + 1e-8)

    def get_config(self):
        """
        Return the configuration of the loss for serialization.

        Returns:
            dict: Dictionary containing class weights, ignore_class, from_logits flag, and name.
        """
        return {
            "class_weights": self.class_weights.numpy().tolist(),
            "ignore_class": self.ignore_class,
            "from_logits": self.from_logits,
            "name": self.name,
        }
