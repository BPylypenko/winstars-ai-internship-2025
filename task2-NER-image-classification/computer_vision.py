import os
import json
import argparse
import logging
from datetime import datetime
from collections import Counter

import numpy as np

# NOTE: The following environment variables are required to be placed here.
# Suppress warnings from TensorFlow
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"


# pylint: disable=wrong-import-position
from tensorflow import keras
from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras import layers
from tensorflow.keras.initializers import HeNormal
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adagrad
from tensorflow.data import AUTOTUNE


DEFAULT_LOG_LEVEL = "INFO"
DEFAULT_VERBOSE = 1
DEFAULT_VALIDATION_SPLIT = 0.2
DEFAULT_BATCH_SIZE = 64
DEFAULT_IMG_SIZE = 256
DEFAULT_EPOCHS = 25
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_MODEL_CHECKPOINT = "./model_checkpoint/computer_vision_model.keras"
DEFAULT_CLASSES_MAP_FILE = "./.temp/_classes.json"


def setup_logger(level=logging.INFO) -> logging.Logger:
    """Sets up a logger to write logs to a file and output them to the console.

    The logger creates log files in a directory based on the current date, with filenames
    including the execution time. Logs are output both to the console and a file.

    Args:
        level (int): The logging level (e.g., logging.INFO, logging.DEBUG).

    Returns:
        logging.Logger: Configured logger instance.
    """
    log_date = datetime.now().strftime("%Y-%m-%d")
    log_time = datetime.now().strftime("%H-%M-%S")

    # Create a directory named with the current date for storing logs
    log_dir = os.path.join("logs", log_date)
    os.makedirs(log_dir, exist_ok=True)

    # Define the log file path with a timestamp in the filename
    log_file = os.path.join(log_dir, f"computer_vision_model_{log_date}_{log_time}.log")

    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
    )

    logger = logging.getLogger(__name__)
    logger.info(f"Logging initialized. Log Level: {level}, Log File: {log_file}")
    return logger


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
            "Invalid format for --img-size. Use a positive integer or 'WIDTHxHEIGHT' format (e.g., '256' or '256x240')."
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
        "--log-level",
        "--log",
        default=DEFAULT_LOG_LEVEL,
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Set the logging level (default: INFO). Options: DEBUG, INFO, WARNING, ERROR, CRITICAL",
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
        help="Verbosity level. 0: silent, 1: progress bar, 2: one line per epoch. (Default: 1)",
    )
    train_parser.add_argument(
        "--train-dir", "--train", type=str, required=True, help="Path to the directory with training images."
    )
    train_parser.add_argument(
        "-s",
        "--validation-split",
        "--split",
        type=float,
        default=DEFAULT_VALIDATION_SPLIT,
        help="Fraction of training data used for validation. (Default: 0.2)",
    )
    train_parser.add_argument("--test-dir", "--test", type=str, help="Path to the directory with test images.")
    train_parser.add_argument(
        "-b", "--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size for training. (Default: 64)"
    )
    train_parser.add_argument(
        "-i",
        "--img-size",
        type=parse_img_size,
        default="256",
        help="Image size (height/width). Can be an int or '256x240' formats. (Default: 256x256)",
    )
    train_parser.add_argument(
        "-e", "--epochs", type=int, default=DEFAULT_EPOCHS, help="Number of training epochs. (Default: 100)"
    )
    train_parser.add_argument(
        "--learning-rate", "--lr", type=float, default=DEFAULT_LEARNING_RATE, help="Learning rate. (Default: 0.001)"
    )
    train_parser.add_argument(
        "--model-checkpoint",
        type=str,
        default=DEFAULT_MODEL_CHECKPOINT,
        help=f"Path to save the best models. (Default: {DEFAULT_MODEL_CHECKPOINT})",
    )
    train_parser.add_argument(
        "--class-mapping-file",
        "--class-map",
        "--map",
        type=str,
        default=DEFAULT_CLASSES_MAP_FILE,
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
        "-m", "--model-path", "--model", type=str, required=True, help="Path to the trained model."
    )
    predict_parser.add_argument(
        "-i", "--image-path", "--image", type=str, required=True, help="Path to the image to predict."
    )
    predict_parser.add_argument(
        "--class-mapping-file",
        "--class-map",
        "--map",
        type=str,
        default=DEFAULT_CLASSES_MAP_FILE,
        help="Path to load the class mapping JSON file.",
    )

    return parser.parse_args()


def load_data(directory, img_size, batch_size, validation_split=None, subset=None, seed=70, *, logger):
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
    logger.info(f"Loading data from {directory} (subset: {subset}) (batch_size: {batch_size})...")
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
        logger.info(f"Loaded {len(dataset)} batches from {directory}.")
        return dataset
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        raise e


def get_preprocessing_pipeline(rotation=0.15, zoom=0.2, sharpness_range=(0.8, 1.2), grayscale_factor=0.1):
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
            layers.RandomRotation(rotation, interpolation="bilinear", fill_mode="nearest", fill_value=0),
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
    logger.info("Applying preprocessing for training data...")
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
    logger.info("Applying preprocessing for testing data...")
    return test_data.map(lambda x, y: (layers.Rescaling(1.0 / 255)(x), y))


def get_class_counts(dataset, *, logger):
    """Get the class distribution of the dataset.

    Args:
        dataset: A TensorFlow dataset object containing the images and labels.
        logger: A logger instance for logging.

    Returns:
        A Counter object with the class counts.
    """
    logger.info("Starting to compute the number of occurences for every class...")

    labels = []
    try:
        for _, batch_labels in dataset:
            labels.extend(batch_labels.numpy().tolist())
        logger.debug(f"Successfully extracted labels from the dataset. Total labels extracted: {len(labels)}.")

        class_counts = Counter(labels)
        logger.info(f"Class distribution computed: {class_counts}")

        return class_counts
    except Exception as e:
        logger.error(f"An error occurred while computing class distribution: {e}")
        raise


def get_class_weights(class_counts, *, logger):
    """Calculate the class weights for handling class imbalance.

    Args:
        class_counts: A Counter object with class counts.
        logger: A logger instance for logging.

    Returns:
        A dictionary mapping each class to its computed weight.
    """
    logger.info("Starting to calculate class weights.")

    try:
        total_samples = sum(class_counts.values())
        num_classes = len(class_counts)

        logger.debug(f"Total samples: {total_samples}, Number of classes: {num_classes}")

        class_weights = {cls: total_samples / (num_classes * count) for cls, count in class_counts.items()}
        logger.info(f"Class weights calculated: {class_weights}")

        return class_weights
    except Exception as e:
        logger.error(f"An error occurred while calculating class weights: {e}")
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
    logger.info(f"Starting to save class mappings to {file_name}")

    try:
        # NOTE: Ensure the directory exists. if just the file name is provided os.makedir will fail with FileNotFoundError
        # pylint: disable=expression-not-assigned
        os.makedirs(os.path.dirname(file_name), exist_ok=True) if os.path.dirname(file_name) else None
        logger.debug(f"Directory for {file_name} created (if it didn't exist).")

        class_names_map = dict(enumerate(class_names))

        with open(file_name, "w", encoding="utf-8") as class_mappings_file:
            json.dump(class_names_map, class_mappings_file, indent=4)

        logger.info(f"Class mappings successfully saved to {file_name}.")
        logger.debug(f"Class mappings: {class_names_map}")

    except Exception as e:
        logger.error(f"An error occurred while saving class mappings: {e}")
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
        logger.error(f"File '{file_name}' not found.")
        raise FileNotFoundError(f"The file '{file_name}' does not exist.")

    try:
        with open(file=file_name, mode="r", encoding="utf-8") as class_names_file:
            # Load the JSON and convert keys to integers
            class_mappings = json.load(class_names_file, object_hook=lambda d: {int(k): v for k, v in d.items()})
        logger.info(f"Successfully loaded class mappings from '{file_name}'.")
        return class_mappings
    except json.JSONDecodeError as e:
        logger.error(f"Failed to decode JSON from file '{file_name}': {e}")
        raise
    except Exception as e:
        logger.error(f"An unexpected error occurred while loading the file '{file_name}': {e}")
        raise


def create_model(input_shape, num_classes, *, logger):
    """Create a classification model using a pre-trained InceptionV3 base.

    Args:
        input_shape: The shape of the input images.
        num_classes: The number of classes for classification.

    Returns:
        A compiled Keras model.
    """
    logger.info("Creating model...")
    base_model = keras.applications.InceptionV3(weights="imagenet", include_top=False, input_shape=input_shape)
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
    logger.info("Model created successfully.")
    return model


def compile_model(model, learning_rate, *, logger):
    """Compiles the model with the specified optimizer and loss function.

    Args:
        model (tensorflow.keras.Model): The model to compile.
        learning_rate (float): Learning rate for the optimizer.

    Returns:
        tensorflow.keras.Model: The compiled model.
    """
    logger.info("Compiling model...")
    model.compile(
        optimizer=Adagrad(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    logger.info("Model compiled.")
    return model


def get_callbacks(checkpoint_path, verbose):
    """Returns a list of training callbacks.

    Args:
        checkpoint_path (str): Path to save the best model checkpoint.

    Returns:
        list: A list of Keras callbacks.
    """
    return [
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.2, patience=2, verbose=verbose, mode="auto", min_lr=1e-6
        ),
        keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor="val_loss", mode="min"),
        keras.callbacks.ModelCheckpoint(filepath=checkpoint_path, monitor="val_loss", mode="min", save_best_only=True),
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
        logger.info("Starting model evaluation.")

        # Determine which dataset to use
        if test_data is not None:
            logger.info("Using test dataset for evaluation.")
            data = test_data
        else:
            logger.info("Test dataset not provided, using validation dataset.")
            data = val_data

        # Prepare the dataset for testing
        data = prepare_testing_data(data, logger=logger)

        # Evaluate the model
        logger.info("Running model evaluation...")
        loss, accuracy = model.evaluate(data)

        # Log evaluation results
        logger.info(f"Model evaluation completed. Loss: {loss:.4f}, Accuracy: {accuracy:.4f}")

        return loss, accuracy

    except Exception as e:
        logger.error(f"An error occurred during model evaluation: {e}")
        raise


def load_model(model_path, *, logger):
    """Loads a trained model from the specified path.

    Args:
        model_path (str): Path to the saved model file.

    Returns:
        keras.Model: The loaded Keras model.
    """
    logger.info(f"Loading model from {model_path}...")
    try:
        model = keras.models.load_model(model_path)
        logger.info("Model loaded successfully.")
        return model
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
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
    logger.info(f"Preprocessing image: {image_path}")
    try:
        img = keras.preprocessing.image.load_img(image_path, target_size=target_size)
        img_array = keras.preprocessing.image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0
        return img_array
    except Exception as e:
        logger.error(f"Error processing image: {e}")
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
    predicted_class = class_names.get(predicted_index, "Unexpected prediction, check class names file.")
    class_probabilities = dict(
        sorted(zip(class_names.values(), predictions[0]), key=lambda item: item[1], reverse=True)
    )  # Sorted by probabilities
    return predicted_class, class_probabilities


def train(args, *, logger):
    """Train the model using the provided arguments.

    Args:
        args: The command-line arguments.

    Notes:
        - The final model is saved at the default path: `DEFAULT_MODEL_CHECKPOINT`
        - Uses the specified image size and training configurations from `args`.
    """
    logger.info("Initializing training...")
    try:
        input_shape = (*args.img_size, 3)
        raw_train_data = load_data(
            args.train_dir, args.img_size, args.batch_size, args.validation_split, "training", logger=logger
        )
        raw_val_data = load_data(
            args.train_dir, args.img_size, args.batch_size, args.validation_split, "validation", logger=logger
        )

        class_names = raw_train_data.class_names
        logger.info(f"Class names: {class_names}")

        num_classes = len(class_names)

        train_data = prepare_training_data(raw_train_data, logger=logger)
        val_data = prepare_testing_data(raw_val_data, logger=logger)

        class_counts = get_class_counts(train_data, logger=logger)
        class_weights = get_class_weights(class_counts, logger=logger)

        save_class_mappings(class_names, file_name=args.class_mapping_file, logger=logger)

        model = create_model(input_shape=input_shape, num_classes=num_classes, logger=logger)
        model = compile_model(model, args.learning_rate, logger=logger)

        callbacks = get_callbacks(args.model_checkpoint, args.verbose)

        logger.info("Starting model fitting...")
        model.fit(
            train_data,
            epochs=args.epochs,
            validation_data=val_data,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=args.verbose,
        )
        logger.info(f"Training completed successfully. Model saved at {args.model_checkpoint}")

        test_data = load_data(args.test_dir, args.img_size, args.batch_size, logger=logger) if args.test_dir else None
        loss, accuracy = evaluate_model(model, test_data, val_data, logger=logger)

        logger.info(f"Test Loss: {loss}, Test Accuracy: {accuracy}")
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise


def predict(args, *, logger) -> str:
    """Make predictions on an image using a trained model.

    Args:
        args: The command-line arguments.
    """
    try:
        model = load_model(args.model_path, logger=logger)
        img_size = get_image_size_from_model(model)
        img_array = preprocess_image_for_prediction(args.image_path, img_size, logger=logger)
        class_names = load_class_mappings(file_name=args.class_mapping_file, logger=logger)

        predicted_class, class_probabilities = make_prediction(model, img_array, class_names)

        logging.info(f"Predicted class: {predicted_class}")
        logging.info(f"Class probabilities: {class_probabilities}")
        return predicted_class
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise


def main():
    """Main function to parse arguments and run the appropriate subcommand."""
    args = parse_args()

    logger = setup_logger(level=args.logging_level)

    if args.command == "train":
        train(args, logger=logger)
    elif args.command == "predict":
        predicted_class = predict(args, logger=logger)
        print(predicted_class)
    else:
        logger.error("Invalid command. Use 'train' or 'predict'.")


if __name__ == "__main__":
    main()
