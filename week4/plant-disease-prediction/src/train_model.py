"""Train SVM and Random Forest plant-image classifiers."""

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from features import collect_images, extract_features


OUTPUT_DIR = Path("outputs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/PlantVillage-Dataset/raw/color"),
        help="Path to PlantVillage class folders.",
    )
    parser.add_argument(
        "--crops",
        nargs="+",
        default=["tomato", "potato", "corn"],
        help="Crop names used to filter class folders.",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=120,
        help="Maximum images per class; use 0 for all images.",
    )
    args = parser.parse_args()

    image_paths, labels = collect_images(
        args.data,
        crops=args.crops,
        max_per_class=args.max_per_class,
    )
    print(f"Extracting features from {len(image_paths)} images...")

    feature_rows = []
    valid_labels = []

    for index, (image_path, label) in enumerate(zip(image_paths, labels), start=1):
        try:
            feature_rows.append(extract_features(image_path))
            valid_labels.append(label)
        except ValueError as error:
            print(f"Skipping unreadable image: {error}")

        if index % 100 == 0:
            print(f"Processed {index}/{len(image_paths)} images")

    x = np.vstack(feature_rows)
    y = np.asarray(valid_labels)

    x_train_validation, x_test, y_train_validation, y_test = train_test_split(
        x,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )
    x_train, x_validation, y_train, y_validation = train_test_split(
        x_train_validation,
        y_train_validation,
        test_size=0.25,
        random_state=43,
        stratify=y_train_validation,
    )

    candidates = {
        "SVM": make_pipeline(
            StandardScaler(),
            SVC(
                kernel="rbf",
                C=5,
                class_weight="balanced",
                probability=True,
                random_state=42,
            ),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }

    fitted_models = {}
    validation_scores = {}

    for name, model in candidates.items():
        print(f"Training {name}...")
        model.fit(x_train, y_train)
        validation_prediction = model.predict(x_validation)
        score = f1_score(
            y_validation,
            validation_prediction,
            average="macro",
        )
        validation_scores[name] = score
        fitted_models[name] = model
        print(f"{name} validation macro F1: {score:.3f}")

    selected_name = max(validation_scores, key=validation_scores.get)
    selected_model = fitted_models[selected_name]
    test_prediction = selected_model.predict(x_test)
    class_names = sorted(np.unique(y))

    print(f"\nSelected model: {selected_name}")
    print(f"Test accuracy: {accuracy_score(y_test, test_prediction):.3f}")
    print("\nTest classification report:")
    print(classification_report(y_test, test_prediction, zero_division=0))
    print("Test confusion matrix:")
    print(confusion_matrix(y_test, test_prediction, labels=class_names))

    # Refit the selected model on the training and validation images.
    selected_model.fit(x_train_validation, y_train_validation)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = OUTPUT_DIR / "plant_disease_model.joblib"
    joblib.dump(
        {
            "model": selected_model,
            "model_name": selected_name,
            "class_names": class_names,
        },
        model_path,
    )
    print(f"\nSaved model to {model_path}")


if __name__ == "__main__":
    main()