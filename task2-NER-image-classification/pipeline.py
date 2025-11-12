import os

from config import PIPELINE_CLASS_MAPS, PIPELINE_MODEL_PATHS

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import logging

logging.getLogger("tensorflow").setLevel(logging.ERROR)

import os

# Configure TensorFlow warnings and GPU
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # Suppress TF logging
os.environ["TF_XLA_FLAGS"] = "--tf_xla_enable_xla_devices"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["JAX_PLATFORM_NAME"] = "cpu"  # if you don’t want GPU logs
os.environ["XLA_FLAGS"] = (
    "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
)

import absl.logging

absl.logging.set_verbosity("error")
absl.logging.set_stderrthreshold("error")
logging.getLogger("tensorflow").setLevel(logging.ERROR)
logging.getLogger("absl").setLevel(logging.ERROR)


import argparse
from collections import Counter
from typing import Tuple

import pandas as pd
from computer_vision import predict as predict_image
from named_entity_recognition.inference import predict_text
from utils.utils import setup_logger


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Pipeline for validating statements about images using NER and CV"
    )
    parser.add_argument("-i", "--image", required=True, help="Path to the image")
    parser.add_argument(
        "-t", "--text", required=True, help="Text statement about the image"
    )
    parser.add_argument(
        "--cv-model",
        default="./model_checkpoint/computer_vision_model.keras",
        help="Path to CV model",
    )
    parser.add_argument(
        "--ner-model",
        default="./model_checkpoint/named_entity_recognition.keras",
        help="Path to NER model",
    )
    parser.add_argument(
        "--class-mapping-file",
        "--class-map",
        "--map",
        default=PIPELINE_CLASS_MAPS["ner"],
        help="Path to class mappings",
    )
    parser.add_argument(
        "-l",
        "--logging-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level",
    )
    return parser.parse_args()


def get_most_common_entity(df: pd.DataFrame) -> str:
    """Extract the most common entity label from NER predictions, excluding 'O'.

    Args:
        df: DataFrame with 'predicted_label' column from NER model

    Returns:
        str: Most common entity label, or empty string if no entities found
    """
    # Get all predicted labels except 'O'
    entity_labels = [
        label for label in df["predicted_label"].tolist() if label.lower() != "o"
    ]

    if not entity_labels:
        return ""

    most_common = Counter(entity_labels).most_common(1)[0][0]
    return most_common.lower()


def validate_statement(
    text: str,
    image_path: str,
    ner_model_path: str,
    cv_model_path: str,
    class_map_path: str,
    *,
    logger,
) -> Tuple[bool, dict]:
    """Validate if a text statement matches the image content."""
    # Get NER predictions dataframe
    ner_df = predict_text(
        text=text,
        model_path=ner_model_path,
        class_mapping_file=class_map_path,
        verbose=0,
        logger=logger,
    )

    # Extract most common entity
    ner_result = get_most_common_entity(ner_df)

    args = argparse.Namespace(
        image_path=image_path,
        model_path=cv_model_path,
        class_mapping_file=class_map_path,
    )

    # Get CV prediction
    cv_result = predict_image(
        args=args,
        logger=logger,
    )

    return ner_result == cv_result.lower(), {
        "text_entity": ner_result,
        "image_class": cv_result.lower(),
    }


def main():
    args = parse_args()

    logger = setup_logger(level=args.logging_level, log_file_name="pipeline")

    try:
        is_valid, details = validate_statement(
            text=args.text,
            image_path=args.image,
            ner_model_path=args.ner_model,
            cv_model_path=args.cv_model,
            class_map_path=args.class_mapping_file,
            logger=logger,
        )

        logger.debug("Details: %s", details)
        print(f'Statement is {"valid" if is_valid else "invalid"}')
        if is_valid:
            print(f"The {details['text_entity']} is in the text and in the image content.")
        return is_valid

    except Exception as e:
        logger.error("Error in pipeline: %s", str(e))
        raise


if __name__ == "__main__":
    main()
