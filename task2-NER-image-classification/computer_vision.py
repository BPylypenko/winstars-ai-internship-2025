import argparse
import json
import os
from collections import Counter

import numpy as np

# NOTE: The following environment variables are required to be placed here.
# Suppress warnings from TensorFlow
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# pylint: disable=wrong-import-position
import tensorflow as tf
from tensorflow.data import AUTOTUNE
from tensorflow.keras import layers
from tensorflow.keras.initializers import HeNormal
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adagrad
from tensorflow.keras.preprocessing import image_dataset_from_directory
from utils.utils import get_callbacks, setup_logger
from config import (
    DEFAULT_LOG_LEVEL,
    DEFAULT_VERBOSE,
    DEFAULT_VALIDATION_SPLIT,
    CV_DEFAULT_BATCH_SIZE,
    CV_DEFAULT_IMG_SIZE,
    CV_DEFAULT_EPOCHS,
    CV_DEFAULT_LEARNING_RATE,
    CV_MODEL_CHECKPOINT,
    CV_CLASSES_MAP_FILE,
)

# DEFAULT_BATCH_SIZE = 64
# DEFAULT_IMG_SIZE = 256
# DEFAULT_EPOCHS = 25
# DEFAULT_LEARNING_RATE = 0.001
# DEFAULT_MODEL_CHECKPOINT = "./model_checkpoint/computer_vision_model.keras"
# DEFAULT_CLASSES_MAP_FILE = "./.temp/_classes.json"


def parse_img_size(value: str) -> tuple:
    """Parse the image size argument for training or prediction.

    Args:
        value: String representing image size. Format can be '256', '256x240'.

    Returns:
        A tuple of two integers representing the height and width of the image.

    Raises:
        argparse.ArgumentTypeError: If the format of the value is invalid.
    """
    try:
        if "x" in value:
            width, height = map(int, value.split("x"))
        else:
            width = height = int(value)

        if width <= 0 or height <= 0:
            raise ValueError

        return (width, height)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            (
                "Invalid format for --img-size. Use a positive integer or "
                "'WIDTHxHEIGHT' format (e.g., '256' or '256x240')."
            )
        ) from error


def parse_args():
    """Parse command-line arguments.

    Returns:
        argparse.Namespace: The parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(
        prog="Image Classification Model",
        description="Train or predict using an image classification model for animals.",
        add_help=True,
    )
    parser.add_argument(
        "-l",
        "--logging-level",
        default=DEFAULT_LOG_LEVEL,
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help=(
            f"Set the logging level (default: {DEFAULT_LOG_LEVEL}). "
            "Options: DEBUG, INFO, WARNING, ERROR, CRITICAL"
        ),
    )
    subparsers = parser.add_subparsers(dest="command", title="subcommands")

    # Train subcommand
    train_parser = subparsers.add_parser(
        "train",
        help="Train the model using the specified dataset and parameters.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="""
    Trains a deep learning model with the provided dataset, optimizer settings, and hyperparameters.
    Saves the best model checkpoint for future use.
    
    Example usage:
        python script.py train --epochs 10 --batch-size 32 --learning-rate 0.001
    """,
    )
    train_parser.add_argument(
        "-v",
        "--verbose",
        type=int,
        default=DEFAULT_VERBOSE,
        help=(
            "Verbosity level. 0: silent, 1: progress bar, 2: one line per epoch. "
            f"(Default: {DEFAULT_VERBOSE})"
        ),
    )
    train_parser.add_argument(
        "--train-dir",
        "--train",
        type=str,
        required=True,
        help="Path to the directory with training images.",
    )
    train_parser.add_argument(
        "-s",
        "--validation-split",
        "--split",
        type=float,
        default=DEFAULT_VALIDATION_SPLIT,
        help=(
            "Fraction of training data used for validation. "
            f"(Default: {DEFAULT_VALIDATION_SPLIT})"
        ),
    )
    train_parser.add_argument(
        "--test-dir", "--test", type=str, help="Path to the directory with test images."
    )
    train_parser.add_argument(
        "-b",
        "--batch-size",
        type=int,
        default=CV_DEFAULT_BATCH_SIZE,
        help=f"Batch size for training. (Default: {CV_DEFAULT_BATCH_SIZE})",
    )
    train_parser.add_argument(
        "-i",
        "--img-size",
        type=parse_img_size,
        default="256",
        help=(
            "Image size (height/width). Can be an int or '256x240' formats. "
            f"(Default: {CV_DEFAULT_IMG_SIZE})"
        ),
    )
    train_parser.add_argument(
        "-e",
        "--epochs",
        type=int,
        default=CV_DEFAULT_EPOCHS,
        help=f"Number of training epochs. (Default: {CV_DEFAULT_EPOCHS})",
    )
    train_parser.add_argument(
        "--learning-rate",
        "--lr",
        type=float,
        default=CV_DEFAULT_LEARNING_RATE,
        help=f"Learning rate. (Default: {CV_DEFAULT_LEARNING_RATE})",
    )
    train_parser.add_argument(
        "--model-checkpoint",
        type=str,
        default=CV_MODEL_CHECKPOINT,
        help=f"Path to save the best models. (Default: {CV_MODEL_CHECKPOINT})",
    )
    train_parser.add_argument(
        "--class-mapping-file",
        "--class-map",
        "--map",
        type=str,
        default=CV_CLASSES_MAP_FILE,
        help="Path to save the class mapping JSON file.",
    )

    # Predict subcommand
    predict_parser = subparsers.add_parser(
        "predict",
        help="Make predictions using a trained model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="""
    Loads a trained deep learning model and performs inference on the given input data.
    Outputs the predicted class label or probability scores, depending on the model configuration.

    Example usage:
        python script.py predict --model path/to/model.keras --image path/to/image.jpg
        """,
    )
    predict_parser.add_argument(
        "-m",
        "--model-path",
        "--model",
        type=str,
        required=True,
        help="Path to the trained model.",
    )
    predict_parser.add_argument(
        "-i",
        "--image-path",
        "--image",
        type=str,
        required=True,
        help="Path to the image to predict.",
    )
    predict_parser.add_argument(
        "--class-mapping-file",
        "--class-map",
        "--map",
        type=str,
        default=CV_CLASSES_MAP_FILE,
        help="Path to load the class mapping JSON file.",
    )

    return parser.parse_args()


# pylint: disable=too-many-arguments, too-many-positional-arguments
def load_data(
    directory,
    img_size,
    batch_size,
    validation_split=None,
    subset=None,
    seed=70,
    *,
    logger,
):
    """Loads image data from a directory and returns a dataset.

    Args:
        directory (str): Path to the image dataset directory.
        img_size (tuple): Target image size (height, width).
        batch_size (int): Number of images per batch.
        validation_split (float, optional): Fraction of data for validation.
        subset (str, optional): 'training' or 'validation' subset selection.
        seed (int, optional): Random seed for data shuffling.
        logger: A logger instance for logging.

    Returns:
        tensorflow.data.Dataset: The loaded image dataset.
    """
    logger.debug(
        "Loading data from %s (subset: %s) (batch_size: %d)...",
        directory,
        subset,
        batch_size,
    )
    try:
        dataset = image_dataset_from_directory(
            directory,
            image_size=img_size,
            batch_size=batch_size,
            validation_split=validation_split,
            subset=subset,
            seed=seed,
            shuffle=subset == "training",
        )
        logger.debug("Loaded %d batches from %s.", len(dataset), directory)
        return dataset
    except Exception as e:
        logger.error("Error loading data: %s", e)
        raise e


def get_preprocessing_pipeline(
    rotation=0.15, zoom=0.2, sharpness_range=(0.8, 1.2), grayscale_factor=0.1
):
    """Build the preprocessing pipeline for image augmentation.

    Args:
        rotation: Rotation degree for random rotation augmentation.
        zoom: Zoom range for random zoom augmentation.
        sharpness_range: Sharpness adjustment range.
        grayscale_factor: Probability of converting the image to grayscale.

    Returns:
        A Keras preprocessing pipeline object.
    """
    return layers.Pipeline(
        [
            layers.Rescaling(1.0 / 255),
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(
                rotation, interpolation="bilinear", fill_mode="nearest", fill_value=0
            ),
            layers.RandomZoom(zoom),
            layers.RandomSharpness(factor=sharpness_range),
            layers.RandomGrayscale(factor=grayscale_factor),
        ]
    )


def prepare_training_data(train_data, *, logger, **kwargs):
    """Apply preprocessing to the training dataset.

    Args:
        train_data: A TensorFlow dataset object containing the training images and labels.
        logger: A logger instance for logging.
        **kwargs: Additional keyword arguments for the preprocessing pipeline.

    Returns:
        A TensorFlow dataset object with the preprocessing applied.
    """
    logger.debug("Applying preprocessing for training data...")
    preprocessing_pipeline = get_preprocessing_pipeline(**kwargs)

    # Define a function to apply the pipeline
    def preprocess(image, label):
        return preprocessing_pipeline(image), label

    return train_data.map(preprocess, num_parallel_calls=AUTOTUNE)


def prepare_testing_data(test_data, *, logger):
    """Apply preprocessing to the testing dataset.

    Args:
        test_data: A TensorFlow dataset object containing the test images and labels.
        logger: A logger instance for logging.

    Returns:
        A TensorFlow dataset object with the preprocessing applied.
    """
    logger.debug("Applying preprocessing for testing data...")
    return test_data.map(lambda x, y: (layers.Rescaling(1.0 / 255)(x), y))


def get_class_counts(dataset, *, logger):
    """Get the class distribution of the dataset.

    Args:
        dataset: A TensorFlow dataset object containing the images and labels.
        logger: A logger instance for logging.

    Returns:
        A Counter object with the class counts.
    """
    logger.debug("Starting to compute the number of occurences for every class...")

    labels = []
    try:
        for _, batch_labels in dataset:
            labels.extend(batch_labels.numpy().tolist())
        logger.debug(
            "Successfully extracted labels from the dataset. Total labels extracted: %d.",
            len(labels),
        )

        class_counts = Counter(labels)
        logger.debug("Class distribution computed: %s", class_counts)
        return class_counts

    except Exception as e:
        logger.error("An error occurred while computing class distribution: %s", e)
        raise


def get_class_weights(class_counts, *, logger):
    """Calculate the class weights for handling class imbalance.

    Args:
        class_counts: A Counter object with class counts.
        logger: A logger instance for logging.

    Returns:
        A dictionary mapping each class to its computed weight.
    """
    logger.debug("Starting to calculate class weights.")

    try:
        total_samples = sum(class_counts.values())
        num_classes = len(class_counts)
        logger.debug(
            "Total samples: %d, Number of classes: %d", total_samples, num_classes
        )

        class_weights = {
            cls: total_samples / (num_classes * count)
            for cls, count in class_counts.items()
        }
        logger.debug("Class weights calculated: %s", class_weights)
        return class_weights

    except Exception as e:
        logger.error("An error occurred while calculating class weights: %s", e)
        raise


def save_class_mappings(class_names, file_name, *, logger):
    """Saves a list of class names to a JSON file as a dictionary with integer keys.

    Args:
        class_names (list of str): A list of class names to save.
        file_name (str, optional): The name of the output JSON file.
        logger: A logger instance for logging.

    Returns:
        None
    """
    logger.debug("Starting to save class mappings to %s", file_name)

    try:
        # NOTE: Ensure the directory exists.
        # pylint: disable=expression-not-assigned
        (
            os.makedirs(os.path.dirname(file_name), exist_ok=True)
            if os.path.dirname(file_name)
            else None
        )
        logger.debug("Directory for %s created (if it didn't exist).", file_name)

        class_names_map = dict(enumerate(class_names))
        with open(file_name, "w", encoding="utf-8") as class_mappings_file:
            json.dump(class_names_map, class_mappings_file, indent=4)

        logger.debug("Class mappings successfully saved to %s.", file_name)
        logger.debug("Class mappings: %s", class_names_map)

    except Exception as e:
        logger.error("An error occurred while saving class mappings: %s", e)
        raise


def load_class_mappings(file_name, *, logger):
    """Loads class name mappings from a JSON file and converts keys back to integers.

    Args:
        file_name (str): The path to the JSON file containing class mappings.

    Returns:
        dict[int, str]: A dictionary mapping integer class indices to class names.

    Raises:
        FileNotFoundError: If the file does not exist.
        json.JSONDecodeError: If the JSON format is invalid.
    """
    # Check if the file exists
    if not os.path.isfile(file_name):
        logger.error("File '%s' not found.", file_name)
        raise FileNotFoundError(f"The file '{file_name}' does not exist.")

    try:
        with open(file=file_name, mode="r", encoding="utf-8") as class_names_file:
            # Load the JSON and convert keys to integers
            class_mappings = json.load(
                class_names_file,
                object_hook=lambda d: {int(k): v for k, v in d.items()},
            )
        logger.debug("Successfully loaded class mappings from '%s'.", file_name)
        return class_mappings
    except json.JSONDecodeError as e:
        logger.error("Failed to decode JSON from file '%s': %s", file_name, e)
        raise
    except Exception as e:
        logger.error(
            "An unexpected error occurred while loading the file '%s': %s", file_name, e
        )
        raise


def create_model(input_shape, num_classes, *, logger):
    """Create a classification model using a pre-trained InceptionV3 base.

    Args:
        input_shape: The shape of the input images.
        num_classes: The number of classes for classification.

    Returns:
        A compiled Keras model.
    """
    logger.debug("Creating model...")
    base_model = tf.keras.applications.InceptionV3(
        weights="imagenet", include_top=False, input_shape=input_shape
    )
    base_model.trainable = False
    x = layers.GlobalMaxPooling2D()(base_model.output)
    x = layers.Dense(128, activation=None, kernel_initializer=HeNormal())(x)
    x = layers.LayerNormalization()(x)
    x = layers.PReLU()(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(256, activation=None, kernel_initializer=HeNormal())(x)
    x = layers.LayerNormalization()(x)
    x = layers.PReLU()(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(num_classes, activation="softmax")(x)
    model = Model(inputs=base_model.input, outputs=x, name="Image_Classification_Model")
    logger.debug("Model created successfully.")
    return model


def compile_model(model, learning_rate, *, logger):
    """Compiles the model with the specified optimizer and loss function.

    Args:
        model (tensorflow.keras.Model): The model to compile.
        learning_rate (float): Learning rate for the optimizer.

    Returns:
        tensorflow.keras.Model: The compiled model.
    """
    logger.debug("Compiling model...")
    model.compile(
        optimizer=Adagrad(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    logger.debug("Model compiled.")
    return model


def get_callbacks(checkpoint_path, verbose):
    """Returns a list of training callbacks.

    Args:
        checkpoint_path (str): Path to save the best model checkpoint.

    Returns:
        list: A list of Keras callbacks.
    """
    return [
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            verbose=verbose,
            mode="auto",
            min_lr=1e-6,
        ),
        tf.keras.callbacks.EarlyStopping(
            patience=5, restore_best_weights=True, monitor="val_loss", mode="min"
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_loss",
            mode="min",
            save_best_only=True,
        ),
    ]


def evaluate_model(model, test_data, val_data, *, logger):
    """Evaluates the model on test or validation data.

    Args:
        model (tensorflow.keras.Model): The trained model.
        test_data (tensorflow.data.Dataset or None): Test dataset, if available.
        val_data (tensorflow.data.Dataset): Validation dataset.
        logger: A logger instance for logging.

    Returns:
        tuple: Loss and accuracy of the model.
    """
    try:
        logger.debug("Starting model evaluation.")

        # Determine which dataset to use
        if test_data is not None:
            logger.debug("Using test dataset for evaluation.")
            data = test_data
        else:
            logger.debug("Test dataset not provided, using validation dataset.")
            data = val_data

        data = prepare_testing_data(data, logger=logger)
        logger.debug("Running model evaluation...")
        loss, accuracy = model.evaluate(data)
        logger.info(
            "Model evaluation completed. Loss: %.4f, Accuracy: %.4f", loss, accuracy
        )
        return loss, accuracy

    except Exception as e:
        logger.error("An error occurred during model evaluation: %s", e)
        raise


def load_model(model_path, *, logger):
    """Loads a trained model from the specified path.

    Args:
        model_path (str): Path to the saved model file.

    Returns:
        keras.Model: The loaded Keras model.
    """
    logger.debug("Loading model from %s...", model_path)
    try:
        model = tf.keras.models.load_model(model_path)
        logger.debug("Model loaded successfully.")
        return model
    except Exception as e:
        logger.error("Failed to load model: %s", e)
        raise


def get_image_size_from_model(model):
    """Extracts the input image size (height, width) from a Keras model.

    Args:
        model (tensorflow.keras.Model): The loaded Keras model.

    Returns:
        tuple: (height, width) of the expected input image size.
    """
    input_shape = model.input_shape  # Format: (None, height, width, channels)
    _, img_height, img_width, _ = input_shape  # Ignore batch and channel dimensions
    return (img_height, img_width)


def preprocess_image_for_prediction(image_path, target_size, *, logger):
    """Loads and preprocesses an image for model prediction.

    Args:
        image_path (str): Path to the image file.
        target_size (tuple): Target image size (height, width).

    Returns:
        np.ndarray: Preprocessed image as a NumPy array.
    """
    logger.debug("Preprocessing image: %s", image_path)
    try:
        img = tf.keras.preprocessing.image.load_img(image_path, target_size=target_size)
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0
        return img_array
    except Exception as e:
        logger.error("Error processing image: %s", e)
        raise


def make_prediction(model, img_array, class_names):
    """Makes a prediction using the trained model.

    Args:
        model (keras.Model): The trained model.
        img_array (np.ndarray): Preprocessed image array.
        class_names (dict[int, str]): Mapping of class indices to names.

    Returns:
        tuple: Predicted class label and dictionary of class probabilities.
    """
    predictions = model.predict(img_array)
    predicted_index = np.argmax(predictions, axis=1)[0]
    predicted_class = class_names.get(
        predicted_index, "Unexpected prediction, check class names file."
    )
    class_probabilities = dict(
        sorted(
            zip(class_names.values(), predictions[0]),
            key=lambda item: item[1],
            reverse=True,
        )
    )  # Sorted by probabilities
    return predicted_class, class_probabilities


def prepare_training_and_validation_data(args, *, logger):
    """
    Load and preprocess the training and validation datasets.

    Args:
        args: Command-line arguments containing paths, image size, batch size, etc.
        logger: Logger instance for logging messages.

    Returns:
        tuple: (train_data, val_data, class_names)
            - train_data: Preprocessed training dataset
            - val_data: Preprocessed validation dataset
            - class_names: List of class names
    """
    try:
        logger.debug("Preparing training and validation datasets...")

        # Load raw datasets
        raw_train_data = load_data(
            args.train_dir,
            args.img_size,
            args.batch_size,
            args.validation_split,
            "training",
            logger=logger,
        )
        raw_val_data = load_data(
            args.train_dir,
            args.img_size,
            args.batch_size,
            args.validation_split,
            "validation",
            logger=logger,
        )

        class_names = raw_train_data.class_names
        logger.debug("Class names: %s", class_names)

        # Apply preprocessing
        train_data = prepare_training_data(raw_train_data, logger=logger)
        val_data = prepare_testing_data(raw_val_data, logger=logger)

        return train_data, val_data, class_names

    except Exception as e:
        logger.error("Failed to prepare datasets: %s", e)
        raise


def train_model(args, train_data, val_data, class_names, *, logger):
    """
    Train the image classification model using the provided datasets.

    Args:
        args: Command-line arguments containing model config and training parameters.
        train_data: Preprocessed training dataset
        val_data: Preprocessed validation dataset
        class_names: List of class names
        logger: Logger instance for logging messages

    Returns:
        tuple: (model, loss, accuracy)
            - model: Trained Keras model
            - loss: Loss on test/validation dataset
            - accuracy: Accuracy on test/validation dataset
    """
    try:
        logger.debug("Initializing model training...")
        input_shape = (*args.img_size, 3)
        num_classes = len(class_names)

        # Compute class weights
        class_counts = get_class_counts(train_data, logger=logger)
        class_weights = get_class_weights(class_counts, logger=logger)

        # Save class mappings
        save_class_mappings(class_names, file_name=args.class_mapping_file, logger=logger)

        # Create and compile model
        model = create_model(
            input_shape=input_shape, num_classes=num_classes, logger=logger
        )
        model = compile_model(model, args.learning_rate, logger=logger)

        # Set up callbacks
        callbacks = get_callbacks(
            checkpoint_path=args.model_checkpoint,
            # monitor="val_loss",
            # mode="min",
            # factor=0.3,
            # patience_lr=2,
            # patience_es=5,
            # min_lr=1e-6,
            verbose=args.verbose,
        )

        # Train the model
        logger.info("Starting model fitting...")
        model.fit(
            train_data,
            epochs=args.epochs,
            validation_data=val_data,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=args.verbose,
        )
        logger.info(
            "Training completed successfully. Model saved at %s", args.model_checkpoint
        )

        # Evaluate on test or validation dataset
        test_data = (
            load_data(args.test_dir, args.img_size, args.batch_size, logger=logger)
            if args.test_dir
            else None
        )
        loss, accuracy = evaluate_model(model, test_data, val_data, logger=logger)

        return model, loss, accuracy

    except Exception as e:
        logger.error("Model training failed: %s", e)
        raise


def train(args, *, logger):
    """
    High-level train function that prepares datasets and trains the model.

    Args:
        args: Command-line arguments containing training configurations.
        logger: Logger instance for logging messages.
    """
    try:
        # Step 1: Prepare datasets
        train_data, val_data, class_names = prepare_training_and_validation_data(
            args, logger=logger
        )

        # Step 2: Train model
        train_model(args, train_data, val_data, class_names, logger=logger)

    except Exception as e:
        logger.error("Training workflow failed: %s", e)
        raise


def predict(args, *, logger) -> str:
    """Make predictions on an image using a trained model.

    Args:
        args: The command-line arguments.
    """
    try:
        model = load_model(args.model_path, logger=logger)
        img_size = get_image_size_from_model(model)
        img_array = preprocess_image_for_prediction(
            args.image_path, img_size, logger=logger
        )
        class_names = load_class_mappings(
            file_name=args.class_mapping_file, logger=logger
        )

        predicted_class, class_probabilities = make_prediction(
            model, img_array, class_names
        )

        logger.info("Predicted class: %s", predicted_class)
        logger.info("Class probabilities: %s", class_probabilities)
        return predicted_class
    except Exception as e:
        logger.error("Prediction failed: %s", e)
        raise


def main():
    """Main function to parse arguments and run the appropriate subcommand."""
    args = parse_args()
    logger = setup_logger(level=args.logging_level, log_file_name="computer_vision")

    if args.command == "train":
        train(args, logger=logger)
    elif args.command == "predict":
        predicted_class = predict(args, logger=logger)
        print(predicted_class)
    else:
        logger.error("Invalid command. Use 'train' or 'predict'.")


if __name__ == "__main__":
    main()
