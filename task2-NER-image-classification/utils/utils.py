import logging
import os
from datetime import datetime
from typing import List, Optional

import tensorflow as tf
from tqdm.keras import TqdmCallback


def setup_logger(
    level: int = logging.INFO, log_file_name: Optional[str] = None
) -> logging.Logger:
    """
    Set up a logger that outputs to console and a timestamped file.

    Args:
        level (int): Logging level.
        log_file_name (str, optional): Name for the log file directory.

    Returns:
        logging.Logger: Configured logger instance.
    """
    log_date = datetime.now().strftime("%Y-%m-%d")
    log_time = datetime.now().strftime("%H-%M-%S")
    log_dir = os.path.join("logs", log_file_name or "default", log_date)
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(
        log_dir, f"{log_file_name or 'log'}_{log_date}_{log_time}.log"
    )

    # Avoid duplicate handlers if logger is called multiple times
    logger = logging.getLogger(__name__)
    if not logger.hasHandlers():
        logger.setLevel(level)
        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        logger.addHandler(stream_handler)

    logger.debug("Logging initialized. Level: %s, Log File: %s", level, log_file)
    return logger


def get_callbacks(
    checkpoint_path: str,
    *,
    monitor: str = "val_loss",
    mode: str = "min",
    factor: float = 0.2,
    patience_lr: int = 2,
    patience_es: int = 5,
    min_lr: float = 1e-6,
    restore_best_weights: bool = True,
    verbose: int = 1,
    logger: logging.Logger,
) -> List[tf.keras.callbacks.Callback]:
    """
    Create a standard set of TensorFlow Keras callbacks for training.

    Args:
        checkpoint_path (str): Path to save the best model checkpoint.
        monitor (str): Metric to monitor.
        mode (str): One of {'min', 'max', 'auto'}.
        factor (float): Factor by which the learning rate will be reduced.
        patience_lr (int): Epochs with no improvement before reducing LR.
        patience_es (int): Epochs with no improvement before stopping.
        min_lr (float): Minimum learning rate.
        restore_best_weights (bool): Restore best weights on early stop.
        verbose (int): Verbosity mode.
        logger (logging.Logger): Logger instance.

    Returns:
        list[tf.keras.callbacks.Callback]: Configured Keras callbacks.
    """
    callbacks = [
        # Set verbose=0 and leave=True for cleaner notebook output
        # TqdmCallback(verbose=0, leave=True),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor=monitor,
            factor=factor,
            patience=patience_lr,
            verbose=verbose,
            mode=mode,
            min_lr=min_lr,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor=monitor,
            patience=patience_es,
            restore_best_weights=restore_best_weights,
            mode=mode,
            verbose=verbose,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor=monitor,
            mode=mode,
            save_best_only=True,
            verbose=verbose,
        ),
    ]

    logger.debug(
        "Created callbacks:\n"
        "  TqdmCallback(verbose=%s)\n"
        "  ReduceLROnPlateau(factor=%.2f, patience=%d, min_lr=%.1e)\n"
        "  EarlyStopping(patience=%d, restore_best_weights=%s)\n"
        "  ModelCheckpoint(%s monitored='%s')",
        verbose,
        factor,
        patience_lr,
        min_lr,
        patience_es,
        restore_best_weights,
        checkpoint_path,
        monitor,
    )

    return callbacks
