# Task 2: Named Entity Recognition + Image Classification

## Objective

Build an ML pipeline that combines NLP (Named Entity Recognition) and Computer Vision (Image Classification) to validate user statements about images.

## 🚀 Quick Start

Run the full pipeline (Image Classification → NER → Validation) in one command:

```sh
python pipeline.py -l "INFO" \
    -i "../animal_10_train_test/manual_testing/2.butterfly.jpg" \
    -t "Look! What a lovely butterfly!"
```

Before running the command, ensure the following model checkpoints are available:

- **Computer Vision model:**

  ```text
  CV_MODEL_CHECKPOINT = "./model_checkpoint/computer_vision_model.keras"
  ```

- **Named Entity Recognition model:**
  ```
  NER_MODEL_CHECKPOINT = "./model_checkpoint/named_entity_recognition.keras"
  ```

> ⚠️ Important:
> These Keras model files must exist in the specified directories for the pipeline to successfully perform image classification and text entity extraction.
> If not available, train the models first using the provided training commands.

## Implementation Details

1. **Image Classifier Model**: ✅

   - CNN trained on the [Animal-10 dataset](https://www.kaggle.com/datasets/allen002/animal-10-with-train-test).
   - Classifies images into 10+ animal categories.

2. **Named Entity Recognition (NER) Model**: ✅

   - DistilBERT-based token classification model.
   - Extracts animal names from user text.
   - Trained on a synthetic labeled dataset of 10 animal classes (./NER_dataset):  
     `["butterfly", "cat", "chicken", "cow", "dog", "elephant", "horse", "sheep", "spider", "squirrel"]`.

3. **Pipeline**: ✅
   - Takes an image and a text description as input.
   - Outputs whether the statement is valid (text entity matches image class).

## Setup

1. Install dependencies:
   ```sh
   pip install -r requirements.txt
   ```
   or
   ```sh
   conda env create -f environment.yaml
   ```
1. Train Image Classifier. Example of usage:
   ```sh
   python "computer_vision.py" --log "INFO" train \
    --train "animal-10-with-train-test/train_img" \
    --test "animal-10-with-train-test/test_img" \
    -s 0.15 -b 64 --img-size "240x240" -e 25 \
    --model-checkpoint "./model_checkpoints/cv_model.{epoch:02d}-train-{accuracy:.4f}-{loss:.5f}-val-{val_accuracy:.4f}-{val_loss:.5f}.keras" \
    --map "./.classes/classes.json"
   ```
1. Prediction Image Classifier. Example of usage:
   ```sh
   python ./computer_vision.py -l "INFO" predict -m "./model_checkpoints/cnn_model.24-train-0.9212-0.29426-val-0.9950-0.03778.keras" \
   --map "./.classes/classes.json" \
   -i "./animal-10-with-train-test/manual_testing/cow.jpg"
   ```
1. Train Named Entity Recognition (NER):
   ```sh
   python named_entity_recognition.py --log "INFO" train \
    --verbose 2 \
    --train-data-path "./NER_dataset/ner_train_data.csv" \
    --test-data-path "./NER_dataset/ner_test_data.csv" \
    --validation-split 0.2 \
    --batch-size 4 \
    --epochs 10 \
    --learning-rate 1e-4 \
    --model-checkpoint "./model_checkpoints/ner_model-e{epoch:02d}-train-{masked_accuracy:.4f}-{weighted_accuracy:.4f}-loss-{loss:.5f}-val-{val_masked_accuracy:.4f}-{val_weighted_accuracy:.4f}-loss-{val_loss:.5f}.keras" \
    --class-mapping-file "./_classes_ner.json"
   ```
1. Predict Entities in Text:
   ```sh
   python named_entity_recognition.py -l "INFO" predict \
    -m "./model_checkpoints/ner_model-trans-epoch-63.keras" \
    --map "./_classes_ner.json" \
    -t "Isn't it ridiculous how this looks like a terrier? Or, stop isn't it German shepherd?"
   ```
1. Pipeline: Combined Image + Text Validation:
   ```sh
   python pipeline.py -l "INFO" \
    -i "../animal_10_train_test/manual_testing/2.butterfly.jpg" \
    -t "Look! What a lovely butterfly!"
   ```
   ✅ The pipeline outputs:
   - Predicted image class and probabilities
   - Predicted tokens with NER labels
   - Boolean indicating whether the statement is valid

## Usage

- **Computer Vision (Image Classification)** is demonstrated in `demo_computer_vision.ipynb`.  
  This notebook shows training, testing, and predicting image classes using the CNN model.

- **NER + Pipeline (Text + Image Validation)** is demonstrated in `demo_ner_pipeline.ipynb`.  
  This notebook shows how to extract animal entities from text, classify an image, and validate whether the text statement matches the image content.

## Summary

| Component       | Description                                              |
| --------------- | -------------------------------------------------------- |
| **Image Model** | CNN trained on Animal-10 dataset                         |
| **NER Model**   | DistilBERT-based token classification with weighted loss |
| **Dataset**     | Synthetic labeled text dataset (10 animals)              |
| **Tokenizer**   | HuggingFace DistilBERT tokenizer                         |
| **Pipeline**    | Validates entity presence across text + image            |
