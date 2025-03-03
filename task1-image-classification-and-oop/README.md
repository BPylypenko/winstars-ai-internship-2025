# Task 1: Image Classification + OOP

## Objective

In this task, you need to use a publicly available MNIST dataset and build three classification models:

1. **Random Forest**
2. **Feed-Forward Neural Network**
3. **Convolutional Neural Network**

## Implementation Details

- Each model should be a separate class that implements `MnistClassifierInterface` with two abstract methods: `train` and `predict`.
- `MnistClassifier` should wrap all three models and accept an algorithm as an input parameter.
- Possible algorithm values:
  - `cnn` for Convolutional Neural Network
  - `rf` for Random Forest
  - `nn` for Feed-Forward Neural Network

## Setup

Install dependencies:
   ```sh
   pip install -r requirements.txt
   ```
   or create a new conda environment with required dependencies using:
   ```sh
   conda env create -n <ENV_NAME> -f environment.yaml
   ```

## Usage
Demonstrated in the `demo.ipynb` file.