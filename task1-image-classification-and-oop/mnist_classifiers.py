from abc import ABC, abstractmethod

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from tensorflow.keras.datasets import mnist
from tensorflow.keras.initializers import HeNormal
from tensorflow.keras.layers import (BatchNormalization, Conv2D, Dense,
                                     Dropout, Flatten, Input, MaxPooling2D,
                                     PReLU)
from tensorflow.keras.models import Sequential


class MnistClassifierInterface(ABC):
    """
    Abstract base class for MNIST classifiers.

    This interface enforces a consistent API for all MNIST classifiers by
    defining the required methods for training and prediction. Any classifier
    that implements this interface must provide concrete implementations of
    the `train` and `predict` methods.
    """

    @abstractmethod
    def train(self, x, y):
        """
        Train the classifier using the given dataset.

        Args:
            x (numpy.ndarray): Training data (features).
            y (numpy.ndarray): Training labels.
        """

    @abstractmethod
    def predict(self, x):
        """
        Predict labels for the given input data.

        Args:
            x (numpy.ndarray): Input data for prediction.

        Returns:
            numpy.ndarray: Predicted labels.
        """


class BaseMnistClassifier(MnistClassifierInterface):
    """
    Base class for MNIST classifiers that implements shared functionality.

    This class provides common methods for MNIST classifiers, including
    delegation of attribute access to the underlying model. It serves as
    a foundation for specific classifier implementations.

    Attributes:
        model (object): The machine learning model used for classification.
    """

    def __getattr__(self, attr):
        """
        Delegate attribute access to the model.

        If an attribute is not found in this class, this method attempts to
        retrieve it from the `model` attribute, allowing transparent access
        to the underlying model's methods and properties.

        Args:
            attr (str): Name of the attribute being accessed.

        Returns:
            Any: The corresponding attribute from the `model`.

        Raises:
            AttributeError: If the attribute does not exist in either this
                            class or the underlying model.
        """
        try:
            return getattr(self.model, attr)
        except AttributeError as error:
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute {attr!r}"
            ) from error

    def train(self, x, y, epochs=10, batch_size=64, verbose=1, **kwargs):
        """
        Train the classifier using the given dataset.

        This method calls the `fit` function of the underlying model to train it
        on the provided data.

        Args:
            x (numpy.ndarray): Training data (features).
            y (numpy.ndarray): Training labels.
            epochs (int, optional): Number of training epochs (default: 10).
            batch_size (int, optional): Batch size for training (default: 64).
            verbose (int, optional): Verbosity level for logging (default: 1).
            **kwargs: Additional arguments passed to the model's `fit` method.

        Notes:
            This method is implemented for TensorFlow/Keras-based neural networks.
            **For non-Keras models (e.g., Random Forest), this method must be overridden.**
        """
        self.model.fit(x, y, epochs=epochs, batch_size=batch_size, verbose=verbose, **kwargs)

    def predict(self, x):
        """
        Predict labels for the given input data.

        This method calls the `predict` function of the underlying model and
        returns the class with the highest probability for each input sample.

        Args:
            x (numpy.ndarray): Input data for prediction.

        Returns:
            numpy.ndarray: Predicted labels.

        Notes:
            This method is implemented for TensorFlow/Keras-based neural networks.
            **For non-Keras models (e.g., Random Forest), this method must be overridden.**
        """
        return np.argmax(self.model.predict(x), axis=1)


class RandomForestMnistClassifier(BaseMnistClassifier):
    """
    MNIST classifier using a Random Forest model.
    """

    def __init__(self, n_estimators=150, **kwargs):
        self.model = RandomForestClassifier(n_estimators=n_estimators, **kwargs)

    def train(self, x, y):
        self.model.fit(x.reshape(x.shape[0], -1), y)

    def predict(self, x):
        return self.model.predict(x.reshape(x.shape[0], -1))


class FeedForwardNNMnistClassifier(BaseMnistClassifier):
    """
    MNIST classifier using a feed-forward neural network.
    """

    def __init__(self, input_shape=(28, 28, 1)):
        self.model = Sequential(
            [
                Input(shape=input_shape),
                Flatten(),
                Dense(128, activation=None, kernel_initializer=HeNormal()),
                BatchNormalization(),
                PReLU(),
                Dense(128, activation=None, kernel_initializer=HeNormal()),
                BatchNormalization(),
                PReLU(),
                Dense(64, activation=None, kernel_initializer=HeNormal()),
                BatchNormalization(),
                PReLU(),
                Dense(10, activation="softmax"),
            ],
            name="Feed-forward_Neural_Network",
        )
        self.model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )


class ConvolutionalNNMnistClassifier(BaseMnistClassifier):
    """
    MNIST classifier using a convolutional neural network.
    """

    def __init__(self, input_shape=(28, 28, 1)):
        self.model = Sequential(
            [
                Input(shape=input_shape),
                Conv2D(32, kernel_size=3, activation="relu", kernel_initializer=HeNormal()),
                BatchNormalization(),
                MaxPooling2D(2, 2),
                Conv2D(64, kernel_size=3, activation=None, kernel_initializer=HeNormal()),
                BatchNormalization(),
                PReLU(),
                MaxPooling2D(2, 2),
                Conv2D(128, kernel_size=3, activation=None, kernel_initializer=HeNormal()),
                BatchNormalization(),
                PReLU(),
                Flatten(),
                Dense(32, activation=None, kernel_initializer=HeNormal()),
                BatchNormalization(),
                PReLU(),
                Dropout(0.5),
                Dense(32, activation=None, kernel_initializer=HeNormal()),
                BatchNormalization(),
                PReLU(),
                Dense(10, activation="softmax"),
            ],
            name="Convolutional_Neural_Network",
        )
        self.model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )


class MnistClassifier(BaseMnistClassifier):
    """
    Facade class to handle MNIST classification using specified algorithms.

    Args:
        algorithm (str): Algorithm to use. Choose:
            'rf' (RandomForestClassifier),
            'nn' (FullyConnectedNeuralNetwork),
            'cnn' (ConvolutionalNeuralNetwork).

    """

    _CLASSIFIERS = {
        "rf": RandomForestMnistClassifier,
        "nn": FeedForwardNNMnistClassifier,
        "cnn": ConvolutionalNNMnistClassifier,
    }

    def __init__(self, algorithm, **kwargs):
        if algorithm not in self._CLASSIFIERS:
            raise ValueError(
                "Unsupported algorithm. Choose 'rf' (RandomForestClassifier),"
                "'nn' (FullyConnectedNeuralNetwork), or 'cnn' (ConvolutionalNeuralNetwork)."
            )
        self.model = self._CLASSIFIERS[algorithm](**kwargs)

    def train(self, x, y, **kwargs):
        """
        Train the chosen classifier using the given training data.

        Args:
            x (numpy array): The input features of the training data.
            y (numpy array): The labels of the training data.

        Keyword Args:
            **kwargs: Additional arguments to be passed to the chosen classifier's
                `train` method.
        """
        self.model.train(x, y, **kwargs)

    def predict(self, x, **kwargs):
        """
        Use the chosen classifier to make predictions on the given data.

        Args:
            x (numpy array): The input features to be predicted.

        Keyword Args:
            **kwargs: Additional arguments to be passed to the chosen classifier's
                `predict` method.

        Returns:
            numpy array: The predicted labels from the chosen classifier.
        """
        return self.model.predict(x, **kwargs)


if __name__ == "__main__":
    # Example usage:
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    x_train = x_train / 255.0
    x_test = x_test / 255.0

    # Choose the model and pass additional parameters
    model = MnistClassifier("cnn", input_shape=(28, 28, 1))
    model.train(x_train, y_train)
    predictions = model.predict(x_test)
    print(predictions[:10])
