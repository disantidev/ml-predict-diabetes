# ML Predict Diabetes

A machine learning project that predicts diabetes using a neural network classifier based on the Pima Indians Diabetes Dataset.

## Overview

This project uses a deep learning approach to predict diabetes outcomes based on various health metrics. The model is built using Keras/TensorFlow and includes comprehensive data preprocessing, feature engineering, and visualization.

## Features

- **Data Preprocessing**: Handles missing values using median imputation and linear regression
- **Feature Engineering**: Logarithmic transformation of specific features for better distribution
- **Data Visualization**: 
  - Pair plots for feature relationships
  - Correlation matrix heatmap
  - Distribution plots by outcome
  - Training/validation loss and accuracy curves
  - Confusion matrix visualization
- **Neural Network Model**: Multi-layer perceptron with ReLU activation and softmax output
- **Model Persistence**: Saves model architecture (JSON) and weights (H5 format)

## Dataset

The dataset contains 9 features:
- **Pregnancies**: Number of times pregnant
- **Glucose**: Plasma glucose concentration
- **BloodPressure**: Diastolic blood pressure (mm Hg)
- **SkinThickness**: Triceps skin fold thickness (mm)
- **Insulin**: 2-Hour serum insulin (mu U/ml)
- **BMI**: Body mass index (weight in kg/(height in m)^2)
- **PedigreeFunction**: Diabetes pedigree function
- **Age**: Age in years
- **Outcome**: Class variable (0: No diabetes, 1: Diabetes)

## Requirements

```
pandas
numpy
seaborn
matplotlib
scikit-learn
keras
tensorflow
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd ml-predict-diabetes
```

2. Install dependencies:
```bash
pip install pandas numpy seaborn matplotlib scikit-learn keras tensorflow
```

## Usage

Run the main script:
```bash
python main.py
```

The script will:
1. Load and preprocess the data from `data.csv`
2. Generate visualizations in the `output/` directory
3. Train a neural network model
4. Save the model architecture to `model.json`
5. Save the model weights to `output/model.weights.h5`
6. Display classification metrics in the console

## Model Architecture

- **Input Layer**: 4 features (Pregnancies, Glucose, BMI, Age)
- **Hidden Layer 1**: 12 neurons with ReLU activation
- **Hidden Layer 2**: 10 neurons with ReLU activation
- **Output Layer**: 2 neurons with Softmax activation (binary classification)

**Training Configuration**:
- Optimizer: Adam
- Loss Function: Binary Crossentropy
- Epochs: 40
- Batch Size: 32
- Train/Val/Test Split: 60/20/20

## Output Files

The `output/` directory contains:
- `Correlation Matrix.png`: Heatmap showing feature correlations
- `Distribution Plots.png`: Histograms of features by outcome
- `Training Loss and Accuracy.png`: Training and validation metrics over epochs
- `Predicted.png`: Confusion matrix of test predictions
- `model.weights.h5`: Trained model weights

## Data Preprocessing Steps

1. **Missing Value Handling**:
   - Zero values in BloodPressure, BMI, SkinThickness, and Insulin are replaced with median values
   - Zero values in Glucose are predicted using linear regression

2. **Feature Transformation**:
   - Logarithmic transformation applied to: SkinThickness, Insulin, BMI, PedigreeFunction, and Age
   - StandardScaler normalization applied to all features

3. **Feature Selection**:
   - Selected features for training: Pregnancies, Glucose, BMI, Age

## Model Performance

The model outputs a detailed classification report including:
- Precision
- Recall
- F1-score
- Accuracy

Check the console output after running the script for specific metrics.

## License

[Add your license here]

## Contributing

[Add contribution guidelines here]

## Author

[Add your name/contact here]
