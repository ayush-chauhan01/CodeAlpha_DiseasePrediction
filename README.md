# CodeAlpha Task 4: Breast Cancer Disease Prediction

## Overview
A supervised machine learning classification project that uses the Wisconsin Breast Cancer Diagnostic dataset available through Scikit-learn. It compares Logistic Regression, Decision Tree, and Random Forest.

**Important:** This is an educational project only. It is not a medical device and must not be used to diagnose, screen, or make treatment decisions.

## Dataset
- Source: `sklearn.datasets.load_breast_cancer()`
- Records: 569
- Features: 30 numeric measurements
- Target: 0 = malignant, 1 = benign

## Requirements
- Python 3.9 or later
- VS Code
- Python extension for VS Code

## Run in VS Code
1. Extract this project folder.
2. Open the `CodeAlpha_DiseasePrediction` folder in VS Code.
3. Open Terminal → New Terminal.
4. Create a virtual environment:

   Windows:
   ```bash
   py -m venv .venv
   .venv\Scripts\activate
   ```

   macOS/Linux:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

5. Install packages:
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
6. Run:
   ```bash
   python main.py
   ```

If `py` is not recognized on Windows, use `python` instead.

## Outputs
Running `main.py` creates:
- `outputs/model_comparison.csv`
- `outputs/sample_predictions.csv`
- `outputs/accuracy_comparison.png`
- `outputs/confusion_matrix.png`
- `outputs/roc_curves.png`
- `models/best_breast_cancer_model.joblib`
- `models/model_metadata.json`

The model with the highest test-set F1-score is selected and saved. Results are generated when you run the code; do not copy invented accuracy values into your report.

## Evaluation metrics
- Accuracy: fraction of all predictions that are correct.
- Precision: fraction of predicted positive-class cases that are correct.
- Recall: fraction of actual positive-class cases correctly identified.
- F1-score: harmonic mean of precision and recall.
- ROC-AUC: ranking/discrimination metric based on the ROC curve.

For this dataset, Scikit-learn encodes 0 as malignant and 1 as benign. The report prints both class-wise precision, recall and F1-score.

## Suggested GitHub repository name
`CodeAlpha_DiseasePrediction`

## Suggested university demonstration
1. Explain the objective and dataset.
2. Show the 30 input features and two classes.
3. Explain train-test split and why scaling is used for Logistic Regression.
4. Run the script.
5. Compare the three algorithms using the generated CSV and graphs.
6. Explain the confusion matrix and ROC-AUC.
7. Show the saved model and one demonstration prediction.

## Limitations
- The model uses a public benchmark dataset, not live hospital records.
- Test performance does not prove clinical safety or real-world generalization.
- The output is a model prediction, not a medical diagnosis.
