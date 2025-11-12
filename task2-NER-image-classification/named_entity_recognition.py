import os
import argparse

# NOTE: The following environment variables are required to be placed here.
# Suppress warnings from TensorFlow
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf

from named_entity_recognition.data import (
    compute_ner_class_weights,
    load_class_mapping,
    load_data,
    prepare_all_datasets,
    split_data,
)
from named_entity_recognition.evaluation import evaluate_token_classification
from named_entity_recognition.inference import predict_text
from named_entity_recognition.losses import (
    WeightedSparseCategoricalCrossentropyWithIgnore,
)
from named_entity_recognition.metrics import (
    create_class_weighted_masked_accuracy,
    create_masked_accuracy,
)
from named_entity_recognition.model import create_ner_model, freeze_distilbert_layers
from named_entity_recognition.tokenization import load_tokenizer
from utils.utils import get_callbacks, setup_logger
import config


# Configure TensorFlow GPU memory limit
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_virtual_device_configuration(
            gpu,
            [
                tf.config.experimental.VirtualDeviceConfiguration(
                    memory_limit=config.NER_MEMORY_LIMIT_MB
                )
            ],
        )


def parse_args():
    """Parse command-line arguments.

    Returns:
        argparse.Namespace: The parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(
        prog="Named Entity Recognition",
        description="Train or predict using a NER model for animals.",
        add_help=True,
    )
    parser.add_argument(
        "-l",
        "--logging-level",
        default=config.DEFAULT_LOG_LEVEL,
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help=f"Set the logging level (default: {config.DEFAULT_LOG_LEVEL}). Options: DEBUG, INFO, WARNING, ERROR, CRITICAL",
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
        python script.py train --epochs 10 --batch-size 4 --learning-rate 1e-4
    """,
    )
    train_parser.add_argument(
        "-v",
        "--verbose",
        type=int,
        default=config.DEFAULT_VERBOSE,
        help=f"Verbosity level. 0: silent, 1: progress bar, 2: one line per epoch. (Default: {config.DEFAULT_VERBOSE})",
    )
    train_parser.add_argument(
        "--train-data-path",
        "--train",
        type=str,
        required=True,
        help="Path to the file with training text.",
    )
    train_parser.add_argument(
        "-s",
        "--validation-split",
        "--split",
        type=float,
        default=config.DEFAULT_VALIDATION_SPLIT,
        help=f"Fraction of training data used for validation. (Default: {config.DEFAULT_VALIDATION_SPLIT})",
    )
    train_parser.add_argument(
        "--test-data-path",
        "--test",
        type=str,
        help="Path to the directory with test text.",
    )
    train_parser.add_argument(
        "-b",
        "--batch-size",
        type=int,
        default=config.NER_BATCH_SIZE,
        help=f"Batch size for training. (Default: {config.NER_BATCH_SIZE})",
    )
    train_parser.add_argument(
        "-e",
        "--epochs",
        type=int,
        default=config.NER_EPOCHS,
        help=f"Number of training epochs. (Default: {config.NER_EPOCHS})",
    )
    train_parser.add_argument(
        "--learning-rate",
        "--lr",
        type=float,
        default=config.NER_LEARNING_RATE,
        help=f"Learning rate. (Default: {config.NER_LEARNING_RATE})",
    )
    train_parser.add_argument(
        "--model-checkpoint",
        type=str,
        default=config.NER_MODEL_CHECKPOINT,
        help=f"Path to save the best models. (Default: {config.NER_MODEL_CHECKPOINT})",
    )
    train_parser.add_argument(
        "--class-mapping-file",
        "--class-map",
        "--map",
        type=str,
        default=config.NER_CLASSES_MAP_FILE,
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
        python script.py predict --model path/to/model.keras --text "text that should be token classified"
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
        "-t",
        "--text",
        type=str,
        required=True,
        help="Text that should be token classified.",
    )
    predict_parser.add_argument(
        "--class-mapping-file",
        "--class-map",
        "--map",
        type=str,
        default=config.NER_CLASSES_MAP_FILE,
        help="Path to load the class mapping JSON file.",
    )
    predict_parser.add_argument(
        "-v",
        "--verbose",
        type=int,
        default=config.DEFAULT_VERBOSE,
        help=f"Verbosity level. 0: silent, 1: progress bar, 2: one line per epoch. (Default: {config.DEFAULT_VERBOSE})",
    )

    return parser.parse_args()


def train(args, *, logger):
    """Training pipeline for NER model"""
    logger.info("=== Starting NER training pipeline ===")

    # Load and split data
    data = load_data(data_path=args.train_data_path, logger=logger)
    train_data, val_data = split_data(data, args.validation_split, logger=logger)
    test_data = (
        load_data(args.test_data_path, logger=logger) if args.test_data_path else None
    )

    # Setup tokenizer and prepare datasets
    id2tag, tag2id, unique_tags = load_class_mapping(
        data, args.class_mapping_file, logger=logger
    )
    tokenizer = load_tokenizer(logger=logger)

    datasets = prepare_all_datasets(
        train_data=train_data,
        val_data=val_data,
        test_data=test_data,
        tag2id=tag2id,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        label_all_word_tokens=True,
        logger=logger,
    )
    train_dataset = datasets.get("train")
    val_dataset = datasets.get("val")
    test_dataset = datasets.get("test")

    model = create_ner_model(num_labels=len(unique_tags), logger=logger)
    model = freeze_distilbert_layers(model, freeze_backbone=True, logger=logger)
    model.summary(print_fn=logger.debug)

    _, class_weights_tensor = compute_ner_class_weights(
        train_dataset, tag2id, logger=logger
    )

    weighted_loss = WeightedSparseCategoricalCrossentropyWithIgnore(
        class_weights=class_weights_tensor,
        ignore_class=config.NER_IGNORE_INDEX,
        from_logits=True,
    )
    masked_accuracy = create_masked_accuracy()
    weighted_accuracy = create_class_weighted_masked_accuracy(
        class_weights_tensor, name="weighted_accuracy"
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss=weighted_loss,
        metrics=[masked_accuracy, weighted_accuracy],
    )

    callbacks = get_callbacks(
        checkpoint_path=args.model_checkpoint, verbose=args.verbose, logger=logger
    )

    model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=args.verbose,
    )

    eval_dataset, eval_name = (
        (test_dataset, "test")
        if test_dataset is not None
        else (val_dataset, "validation")
    )

    logger.info("Evaluating on the %s dataset...", eval_name)
    report = evaluate_token_classification(
        model, eval_dataset, id2tag, ignore_index=config.NER_IGNORE_INDEX, logger=logger
    )
    logger.info("Classification Report (%s):\n%s", eval_name, report)

    return model, tokenizer, id2tag


def predict(args, *, logger):
    """Prediction pipeline for NER model"""
    return predict_text(
        text=args.text,
        model_path=args.model_path,
        class_mapping_file=args.class_mapping_file,
        verbose=args.verbose,
        logger=logger,
    )


def main():
    args = parse_args()
    logger = setup_logger(
        level=args.logging_level, log_file_name="named_entity_recognition"
    )
    logger.debug("Parsed CLI arguments: %s", vars(args))

    try:
        if args.command == "train":
            train(args, logger=logger)
        elif args.command == "predict":
            predict(args, logger=logger)
        else:
            logger.error("Invalid command. Use 'train' or 'predict'.")
    except Exception as e:
        logger.error("Error: %s", str(e))
        raise


if __name__ == "__main__":
    main()
