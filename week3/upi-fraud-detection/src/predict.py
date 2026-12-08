"""Score a transaction CSV with the trained UPI fraud project model."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from train_model import engineer_features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Transactions CSV; is_fraud is not required")
    parser.add_argument("--model", default="outputs/model_bundle.joblib", help="Trained model bundle")
    parser.add_argument("--output", default="outputs/predictions.csv", help="Prediction CSV path")
    args = parser.parse_args()
    data_path, model_path = Path(args.data), Path(args.model)
    if not data_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {data_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}. Run src/train_model.py first.")
    raw = pd.read_csv(data_path)
    data = engineer_features(raw)
    bundle = joblib.load(model_path)
    features = bundle["numeric_features"] + bundle["categorical_features"]
    matrix = bundle["preprocessor"].transform(data[features])
    anomaly_score = -bundle["isolation_forest"].decision_function(matrix)
    probability = bundle["classifier"].predict_proba(np.column_stack([matrix, anomaly_score]))[:, 1]
    output = data[["timestamp"] + (["transaction_id"] if "transaction_id" in data else [])].copy()
    output["anomaly_score"] = anomaly_score
    output["isolation_forest_flag"] = (anomaly_score >= bundle["anomaly_threshold"]).astype(int)
    output["fraud_probability"] = probability
    output["lightgbm_flag"] = (probability >= bundle["lightgbm_threshold"]).astype(int)
    output["review_flag"] = ((output["isolation_forest_flag"] == 1) | (output["lightgbm_flag"] == 1)).astype(int)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(destination, index=False)
    print(f"Saved {len(output)} scored transactions to {destination.resolve()}")


if __name__ == "__main__":
    main()
