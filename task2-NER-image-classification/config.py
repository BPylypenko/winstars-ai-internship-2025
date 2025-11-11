"""
Common configuration constants shared across computer vision, NER and pipeline modules.
"""

# Common training defaults
DEFAULT_LOG_LEVEL = "INFO"
DEFAULT_VERBOSE = 1
DEFAULT_VALIDATION_SPLIT = 0.2

# Computer Vision specific
CV_DEFAULT_BATCH_SIZE = 64
CV_DEFAULT_IMG_SIZE = 256
CV_DEFAULT_EPOCHS = 25
CV_DEFAULT_LEARNING_RATE = 0.001

CV_MODEL_CHECKPOINT = "./model_checkpoint/computer_vision_model.keras"
CV_CLASSES_MAP_FILE = "./.temp/_classes_cv.json"

# NER specific
NER_MODEL_NAME = "distilbert-base-uncased"
NER_IGNORE_INDEX = -100
NER_SEQUENCE_MAX_LENGTH = 512
NER_DROPOUT_RATE = 0.5
NER_L2_REG = 1e-3
NER_MEMORY_LIMIT_MB = 8192

NER_BATCH_SIZE = 4
NER_EPOCHS = 100
NER_LEARNING_RATE = 1e-5

NER_MODEL_CHECKPOINT = "./model_checkpoint/named_entity_recognition.keras"
NER_CLASSES_MAP_FILE = "./.temp/_classes_ner.json"

# Pipeline specific
PIPELINE_MODEL_PATHS = {"cv": CV_MODEL_CHECKPOINT, "ner": NER_MODEL_CHECKPOINT}
PIPELINE_CLASS_MAPS = {"cv": CV_CLASSES_MAP_FILE, "ner": NER_CLASSES_MAP_FILE}
