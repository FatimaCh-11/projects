"""Classify a leaf image with the saved PlantVillage model."""

import argparse
from pathlib import Path

import joblib

from features import extract_features


MODEL_PATH = Path("outputs/plant_disease_model.joblib")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found. Run 'python src/train_model.py' first."
        )

    saved = joblib.load(MODEL_PATH)
    model = saved["model"]
    features = extract_features(args.image).reshape(1, -1)

    probabilities = model.predict_proba(features)[0]
    classes = model.classes_
    best_indices = probabilities.argsort()[::-1][:3]

    print(f"Model: {saved['model_name']}")
    print("Top class predictions:")
    for index in best_indices:
        print(f"{classes[index]}: {probabilities[index]:.1%}")

    print(
        "\nEducational image classification only. Confirm suspected plant "
        "disease with a qualified agricultural expert."
    )


if __name__ == "__main__":
    main()