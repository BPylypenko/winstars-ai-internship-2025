# Task 2: Named Entity Recognition + Image Classification

## Objective

Build an ML pipeline that combines NLP (Named Entity Recognition) and Computer Vision (Image Classification) to validate user statements about images.

## Implementation Details

1. **Named Entity Recognition Model**: Extracts animal names from user text using a transformer-based model. (NOT IMPLEMENTED) ❌
2. **Image Classifier Model**: Classifies images into one of 10+ animal categories. ✅
3. **Pipeline**: Takes text and an image as input and outputs a boolean indicating whether the statement is correct. (NOT IMPLEMENTED) ❌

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

## Usage

Demonstrated in the `demo.ipynb` file.

