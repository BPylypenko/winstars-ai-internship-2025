"""
Configuration file for named_entity_recognition package.
"""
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