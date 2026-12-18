"""
CodeAlpha Machine Learning Internship - Task 4
Breast Cancer Disease Prediction using Machine Learning

Educational demonstration only. This model is NOT a medical diagnostic tool.
Dataset: Wisconsin Breast Cancer Diagnostic dataset (scikit-learn).
"""

from pathlib import Path
import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, RocCurveDisplay
)

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20

def main():
    # 1. Load dataset
    dataset = load_breast_cancer()
    X = pd.DataFrame(dataset.data, columns=dataset.feature_names)
    y = pd.Series(dataset.target, name="target")

    print("=" * 68)
    print("CODEALPHA - BREAST CANCER DISEASE PREDICTION")
    print("=" * 68)
    print(f"Total records: {X.shape[0]}")
    print(f"Number of features: {X.shape[1]}")
    print("Target classes: 0 = malignant, 1 = benign")
    print("\nClass distribution:")
    print(y.map({0: "Malignant", 1: "Benign"}).value_counts())
    print("\nMissing values:", int(X.isnull().sum().sum()))

    # 2. Split data before fitting preprocessing/model steps
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # 3. Define models. Scaling is applied within pipelines to avoid leakage.
    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=5000, random_state=RANDOM_STATE))
        ]),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, class_weight="balanced"
        )
    }

    results = []
    trained_models = {}

    # 4. Train and evaluate
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        row = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1-Score": f1_score(y_test, predictions, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, probabilities)
        }
        results.append(row)
        trained_models[name] = model

        print(f"\n{name}")
        print("-" * 45)
        print(classification_report(
            y_test, predictions, labels=[0, 1],
            target_names=["Malignant", "Benign"], zero_division=0
        ))

    results_df = pd.DataFrame(results).sort_values(
        by="F1-Score", ascending=False
    )
    results_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    print("\nMODEL COMPARISON")
    print(results_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # 5. Select the model with the highest test F1-score
    best_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_name]
    joblib.dump(best_model, MODEL_DIR / "best_breast_cancer_model.joblib")

    # Save metadata for reproducibility
    metadata = {
        "selected_model": best_name,
        "target_mapping": {"0": "Malignant", "1": "Benign"},
        "feature_names": list(dataset.feature_names),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "warning": "Educational use only; not for medical diagnosis."
    }
    with open(MODEL_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    # 6. Save predictions for a few held-out examples
    sample_predictions = best_model.predict(X_test.iloc[:10])
    sample_output = pd.DataFrame({
        "Actual": y_test.iloc[:10].map({0: "Malignant", 1: "Benign"}).values,
        "Predicted": pd.Series(sample_predictions).map({0: "Malignant", 1: "Benign"}).values
    })
    sample_output.to_csv(OUTPUT_DIR / "sample_predictions.csv", index=False)

    # 7. Visualizations
    plt.figure(figsize=(8, 5))
    plt.bar(results_df["Model"], results_df["Accuracy"])
    plt.ylim(0, 1.05)
    plt.ylabel("Accuracy")
    plt.title("Model Accuracy Comparison")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "accuracy_comparison.png", dpi=160)
    plt.close()

    best_predictions = best_model.predict(X_test)
    cm = confusion_matrix(y_test, best_predictions, labels=[0, 1])
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["Malignant", "Benign"]
    )
    display.plot(cmap="Blues", values_format="d")
    plt.title(f"Confusion Matrix - {best_name}")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=160)
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 6))
    for name, model in trained_models.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax, name=name)
    ax.set_title("ROC Curves - Model Comparison")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "roc_curves.png", dpi=160)
    plt.close(fig)

    # 8. Final demonstration prediction
    example = X_test.iloc[[0]]
    predicted_class = int(best_model.predict(example)[0])
    predicted_label = {0: "Malignant", 1: "Benign"}[predicted_class]
    probability = float(best_model.predict_proba(example)[0][predicted_class])

    print("\nFINAL DEMONSTRATION")
    print("-" * 45)
    print("Selected model:", best_name)
    print("Predicted class:", predicted_label)
    print(f"Model probability for predicted class: {probability:.2%}")
    print("\nFiles saved in outputs/ and models/")
    print("NOTE: This result is for academic demonstration only, not diagnosis.")

if __name__ == "__main__":
    main()
