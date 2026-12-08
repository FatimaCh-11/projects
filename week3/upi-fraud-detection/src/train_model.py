"""Train Isolation Forest and LightGBM fraud models from labeled transactions."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["amount", "hour", "day_of_week", "off_hours", "seconds_since_previous",
           "txn_count_prev_1h", "amount_sum_prev_24h", "device_changed"]
CATEGORICAL = ["merchant_category"]
RAW_REQUIRED = ["timestamp", "user_id", "amount"]
TARGET = "is_fraud"


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Build time-safe features using only transactions earlier than each row."""
    missing = set(RAW_REQUIRED) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    df = frame.copy()
    # Support common UPI dataset schemas as well as the canonical README schema.
    if "merchant_category" not in df:
        for candidate in ("transaction_type", "receiver_type"):
            if candidate in df:
                df["merchant_category"] = df[candidate]
                break
    if "merchant_category" not in df:
        raise ValueError("Need merchant_category, transaction_type, or receiver_type column.")
    if "device_id" not in df and "device_type" in df:
        df["device_id"] = df["device_type"]
    if "device_id" not in df and "new_device_flag" not in df:
        raise ValueError("Need device_id, device_type, or new_device_flag column.")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df = df.dropna(subset=["timestamp", "amount", "user_id"]).copy()
    if df.empty:
        raise ValueError("No rows have valid timestamps, amounts, and user IDs.")
    df["merchant_category"] = df["merchant_category"].fillna("unknown").astype(str)
    df["device_id"] = df["device_id"].fillna("unknown").astype(str)
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["off_hours"] = ((df["hour"] < 6) | (df["hour"] >= 22)).astype(int)
    grouped = df.groupby("user_id", sort=False)
    previous_time = grouped["timestamp"].shift(1)
    previous_device = grouped["device_id"].shift(1) if "device_id" in df else None
    df["seconds_since_previous"] = (df["timestamp"] - previous_time).dt.total_seconds().fillna(-1).clip(lower=-1)
    if "new_device_flag" in df:
        flag = df["new_device_flag"]
        if flag.dtype == bool:
            df["device_changed"] = flag.astype(int)
        else:
            df["device_changed"] = flag.astype(str).str.strip().str.lower().isin(
                {"1", "true", "yes", "y", "new"}).astype(int)
    elif previous_device is not None:
        df["device_changed"] = (previous_device.notna() & (df["device_id"] != previous_device)).astype(int)
    else:
        df["device_changed"] = 0
    df["txn_count_prev_1h"] = 0.0
    df["amount_sum_prev_24h"] = 0.0
    for _, indices in df.groupby("user_id", sort=False).groups.items():
        user_rows = df.loc[list(indices)].sort_values("timestamp", kind="stable")
        timed = user_rows.set_index("timestamp")
        count = timed["amount"].rolling("1h", closed="left").count().fillna(0).to_numpy()
        amount_sum = timed["amount"].rolling("24h", closed="left").sum().fillna(0).to_numpy()
        df.loc[user_rows.index, "txn_count_prev_1h"] = count
        df.loc[user_rows.index, "amount_sum_prev_24h"] = amount_sum
    return df


def choose_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        return 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    return float(thresholds[int(np.nanargmax(f1))])


def metrics_for(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {"threshold": threshold, "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "f1": f1_score(y_true, pred, zero_division=0),
            "average_precision": average_precision_score(y_true, scores),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/upi_transactions.csv", help="Labeled CSV path")
    parser.add_argument("--output-dir", default="outputs", help="Where model and reports are saved")
    args = parser.parse_args()
    path = Path(args.data)
    if not path.exists():
        raise FileNotFoundError(f"Training CSV not found: {path}. See README.md for required columns.")
    raw = pd.read_csv(path)
    if TARGET not in raw:
        raise ValueError(f"Training CSV must contain {TARGET} (0=legitimate, 1=fraud).")
    data = engineer_features(raw)
    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    data = data.dropna(subset=[TARGET]).copy()
    data[TARGET] = data[TARGET].astype(int)
    if not set(data[TARGET].unique()).issubset({0, 1}):
        raise ValueError("is_fraud must contain only 0 and 1.")
    if data[TARGET].nunique() != 2:
        raise ValueError("Training requires both legitimate (0) and fraud (1) examples.")
    n = len(data)
    train_end, val_end = int(n * 0.6), int(n * 0.8)
    if train_end < 2 or val_end <= train_end or n - val_end < 1:
        raise ValueError("Need enough time-ordered rows for 60/20/20 train/validation/test splits.")
    train, valid, test = data.iloc[:train_end], data.iloc[train_end:val_end], data.iloc[val_end:]
    if train[TARGET].nunique() < 2 or valid[TARGET].nunique() < 2 or test[TARGET].nunique() < 2:
        raise ValueError("Each chronological split must contain both label classes; use more data or adjust the date range.")

    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
        ("category", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CATEGORICAL),
    ], sparse_threshold=0)
    x_train = preprocessor.fit_transform(train[NUMERIC + CATEGORICAL])
    x_valid = preprocessor.transform(valid[NUMERIC + CATEGORICAL])
    x_test = preprocessor.transform(test[NUMERIC + CATEGORICAL])
    y_train, y_valid, y_test = train[TARGET].to_numpy(), valid[TARGET].to_numpy(), test[TARGET].to_numpy()
    legit = x_train[y_train == 0]
    if len(legit) < 2:
        raise ValueError("At least two legitimate training rows are required for Isolation Forest.")
    anomaly = IsolationForest(n_estimators=200, contamination="auto", random_state=42, n_jobs=-1)
    anomaly.fit(legit)
    anomaly_train = -anomaly.decision_function(x_train)
    anomaly_valid = -anomaly.decision_function(x_valid)
    anomaly_test = -anomaly.decision_function(x_test)
    anomaly_threshold = choose_threshold(y_valid, anomaly_valid)

    clf = LGBMClassifier(n_estimators=300, num_leaves=15, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8,
                         scale_pos_weight=float((y_train == 0).sum() / max((y_train == 1).sum(), 1)),
                         random_state=42, n_jobs=-1, verbosity=-1)
    clf.fit(np.column_stack([x_train, anomaly_train]), y_train)
    valid_prob = clf.predict_proba(np.column_stack([x_valid, anomaly_valid]))[:, 1]
    test_prob = clf.predict_proba(np.column_stack([x_test, anomaly_test]))[:, 1]
    lgbm_threshold = choose_threshold(y_valid, valid_prob)
    rows = []
    for name, scores, threshold in [
        ("IsolationForest", anomaly_test, anomaly_threshold),
        ("LightGBM_plus_anomaly_score", test_prob, lgbm_threshold),
    ]:
        rows.append({"model": name, **metrics_for(y_test, scores, threshold)})
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "model_metrics.csv", index=False)
    names = list(preprocessor.get_feature_names_out()) + ["isolation_anomaly_score"]
    pd.DataFrame({"feature": names, "importance": clf.feature_importances_}).sort_values(
        "importance", ascending=False).to_csv(out / "feature_importance.csv", index=False)
    predictions = test[["timestamp"] + (["transaction_id"] if "transaction_id" in test else [])].copy()
    predictions["actual_is_fraud"] = y_test
    predictions["anomaly_score"] = anomaly_test
    predictions["isolation_forest_flag"] = (anomaly_test >= anomaly_threshold).astype(int)
    predictions["fraud_probability"] = test_prob
    predictions["lightgbm_flag"] = (test_prob >= lgbm_threshold).astype(int)
    predictions.to_csv(out / "test_predictions.csv", index=False)
    joblib.dump({"preprocessor": preprocessor, "isolation_forest": anomaly, "classifier": clf,
                 "anomaly_threshold": anomaly_threshold, "lightgbm_threshold": lgbm_threshold,
                 "numeric_features": NUMERIC, "categorical_features": CATEGORICAL}, out / "model_bundle.joblib")
    print(f"Saved model and reports to {out.resolve()}")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
