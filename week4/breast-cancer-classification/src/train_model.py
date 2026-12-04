"""Train PCA-based models on the Wisconsin diagnostic dataset."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


OUTPUT_DIR = Path("outputs")
MALIGNANT = "malignant"


def make_models():
    """Return scaled PCA pipelines for two binary classifiers."""
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("scale", StandardScaler()),
                ("pca", PCA(n_components=0.95)),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=5000,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "SVM": Pipeline(
            steps=[
                ("scale", StandardScaler()),
                ("pca", PCA(n_components=0.95)),
                (
                    "classifier",
                    SVC(
                        kernel="rbf",
                        class_weight="balanced",
                        probability=True,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def malignant_probabilities(model, x):
    """Return predicted probability for the malignant class."""
    class_names = list(model.named_steps["classifier"].classes_)
    malignant_index = class_names.index(MALIGNANT)
    return model.predict_proba(x)[:, malignant_index]


def choose_threshold(y_true, probabilities, target_recall):
    """Choose the highest threshold that meets validation malignant recall."""
    candidates = sorted(set(probabilities), reverse=True)
    candidates.append(0.0)

    for threshold in candidates:
        predictions = np.where(
            probabilities >= threshold,
            MALIGNANT,
            "benign",
        )
        sensitivity = recall_score(
            y_true,
            predictions,
            pos_label=MALIGNANT,
            zero_division=0,
        )
        if sensitivity >= target_recall:
            return float(threshold)

    return 0.0


def score_predictions(y_true, probabilities, threshold):
    predictions = np.where(
        probabilities >= threshold,
        MALIGNANT,
        "benign",
    )
    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=[MALIGNANT, "benign"],
    )

    return {
        "accuracy": accuracy_score(y_true, predictions),
        "malignant_recall": recall_score(
            y_true,
            predictions,
            pos_label=MALIGNANT,
            zero_division=0,
        ),
        "malignant_precision": precision_score(
            y_true,
            predictions,
            pos_label=MALIGNANT,
            zero_division=0,
        ),
        "benign_specificity": recall_score(
            y_true,
            predictions,
            pos_label="benign",
            zero_division=0,
        ),
        "roc_auc": roc_auc_score(
            (np.asarray(y_true) == MALIGNANT).astype(int),
            probabilities,
        ),
        "confusion_matrix": matrix,
    }


def main():
    parser_description = (
        "Train Logistic Regression and SVM on the bundled "
        "Wisconsin diagnostic dataset."
    )
    import argparse

    parser = argparse.ArgumentParser(description=parser_description)
    parser.add_argument(
        "--target-recall",
        type=float,
        default=0.95,
        help="Target malignant recall used to choose validation thresholds.",
    )
    args = parser.parse_args()

    if not 0 < args.target_recall <= 1:
        raise ValueError("--target-recall must be greater than 0 and at most 1.")

    dataset = load_breast_cancer(as_frame=True)
    features = dataset.data
    # In scikit-learn's copy of this dataset, class 0 is malignant and 1 benign.
    labels = np.where(dataset.target.to_numpy() == 0, MALIGNANT, "benign")

    x_train_validation, x_test, y_train_validation, y_test = train_test_split(
        features,
        labels,
        test_size=0.20,
        random_state=42,
        stratify=labels,
    )
    x_train, x_validation, y_train, y_validation = train_test_split(
        x_train_validation,
        y_train_validation,
        test_size=0.25,
        random_state=43,
        stratify=y_train_validation,
    )

    fitted = {}
    validation_scores = {}
    result_rows = []

    for name, model in make_models().items():
        model.fit(x_train, y_train)

        validation_probabilities = malignant_probabilities(model, x_validation)
        threshold = choose_threshold(
            y_validation,
            validation_probabilities,
            args.target_recall,
        )
        validation_metrics = score_predictions(
            y_validation,
            validation_probabilities,
            threshold,
        )

        test_probabilities = malignant_probabilities(model, x_test)
        test_metrics = score_predictions(
            y_test,
            test_probabilities,
            threshold,
        )

        fitted[name] = {"model": model, "threshold": threshold}
        validation_scores[name] = validation_metrics["benign_specificity"]

        result_rows.append(
            {
                "model": name,
                "threshold": threshold,
                "validation_malignant_recall":
                    validation_metrics["malignant_recall"],
                "validation_benign_specificity":
                    validation_metrics["benign_specificity"],
                "test_accuracy": test_metrics["accuracy"],
                "test_malignant_recall": test_metrics["malignant_recall"],
                "test_malignant_precision": test_metrics["malignant_precision"],
                "test_benign_specificity": test_metrics["benign_specificity"],
                "test_roc_auc": test_metrics["roc_auc"],
            }
        )

        print(f"\n{name}")
        print(f"Validation-selected threshold: {threshold:.4f}")
        print(
            "Validation malignant recall: "
            f"{validation_metrics['malignant_recall']:.3f}"
        )
        print(
            "Test malignant recall: "
            f"{test_metrics['malignant_recall']:.3f}"
        )
        print("Test confusion matrix (rows/columns: malignant, benign):")
        print(test_metrics["confusion_matrix"])

    # Select using validation specificity, not the held-out test scores.
    selected_name = max(validation_scores, key=validation_scores.get)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(result_rows).to_csv(
        OUTPUT_DIR / "model_metrics.csv",
        index=False,
    )
    joblib.dump(
        {
            "models": fitted,
            "selected_model": selected_name,
            "feature_columns": features.columns.tolist(),
        },
        OUTPUT_DIR / "breast_cancer_models.joblib",
    )

    print(f"\nSelected model: {selected_name}")
    print(f"Saved metrics to {OUTPUT_DIR / 'model_metrics.csv'}")
    print(f"Saved model to {OUTPUT_DIR / 'breast_cancer_models.joblib'}")


if __name__ == "__main__":
    main()