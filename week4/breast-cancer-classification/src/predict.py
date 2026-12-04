"""Run an educational classification on a CSV of diagnostic features."""

import argparse
from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = Path("outputs/breast_cancer_models.joblib")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="CSV with the same feature columns used for training.",
    )
    parser.add_argument(
        "--model",
        choices=["best", "Logistic Regression", "SVM"],
        default="best",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/predictions.csv"),
    )
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found. Run 'python src/train_model.py' first."
        )

    saved = joblib.load(MODEL_PATH)
    model_name = (
        saved["selected_model"] if args.model == "best" else args.model
    )
    model_info = saved["models"][model_name]

    data = pd.read_csv(args.input)
    feature_columns = saved["feature_columns"]
    missing = set(feature_columns) - set(data.columns)
    if missing:
        raise ValueError(
            f"Input CSV is missing required columns: {sorted(missing)}"
        )

    features = data[feature_columns]
    probabilities = model_info["model"].predict_proba(features)
    classes = list(model_info["model"].named_steps["classifier"].classes_)
    malignant_index = classes.index("malignant")
    malignant_probability = probabilities[:, malignant_index]

    threshold = model_info["threshold"]
    predicted_label = [
        "malignant" if probability >= threshold else "benign"
        for probability in malignant_probability
    ]

    results = pd.DataFrame(
        {
            "model_output": predicted_label,
            "malignant_probability": malignant_probability.round(4),
            "threshold_used": threshold,
        }
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    print(results.to_string(index=False))
    print(f"\nSaved results to {args.output}")
    print(
        "Educational model output only; this is not a diagnosis. "
        "Clinical decisions require qualified professionals and validated tests."
    )


if __name__ == "__main__":
    main()