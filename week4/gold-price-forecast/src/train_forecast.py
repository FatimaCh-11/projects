"""Compare time-series regressors and forecast the next GLD observation."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor


DATA_PATH = Path("data/gld_price_data.csv")
OUTPUT_DIR = Path("outputs")

MARKET_COLUMNS = ["GLD", "SPX", "USO", "SLV", "EUR_USD"]


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Download the Kaggle CSV and place it "
            "in the data folder."
        )

    data = pd.read_csv(DATA_PATH)
    data.columns = [
        column.strip().replace("/", "_").replace(" ", "")
        for column in data.columns
    ]

    required_columns = {"Date", *MARKET_COLUMNS}
    missing = required_columns - set(data.columns)
    if missing:
        raise ValueError(
            f"CSV is missing columns: {sorted(missing)}. "
            "Expected Date, GLD, SPX, USO, SLV, and EUR/USD."
        )

    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    for column in MARKET_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = (
        data.dropna(subset=["Date", *MARKET_COLUMNS])
        .drop_duplicates(subset=["Date"])
        .sort_values("Date")
        .reset_index(drop=True)
    )

    if len(data) < 100:
        raise ValueError("The dataset is too small for this chronological split.")

    return data


def make_features(data):
    """Build features available at date t to forecast GLD at date t+1."""
    features = pd.DataFrame(index=data.index)

    for column in MARKET_COLUMNS:
        features[f"{column}_current"] = data[column]

        for lag in (1, 2, 5):
            features[f"{column}_lag_{lag}"] = data[column].shift(lag)

        for window in (5, 20):
            features[f"{column}_rolling_mean_{window}"] = (
                data[column].rolling(window=window).mean()
            )

    features["month"] = data["Date"].dt.month
    features["day_of_week"] = data["Date"].dt.dayofweek

    return features


def metrics(actual, predicted):
    predicted = np.maximum(predicted, 0)
    return {
        "rmse": mean_squared_error(actual, predicted) ** 0.5,
        "mae": mean_absolute_error(actual, predicted),
        "r2": r2_score(actual, predicted),
    }


def make_models():
    return {
        "XGBoost": XGBRegressor(
            n_estimators=500,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            eval_metric="rmse",
            random_state=42,
            n_jobs=-1,
        ),
        "CatBoost": CatBoostRegressor(
            iterations=500,
            depth=5,
            learning_rate=0.03,
            loss_function="RMSE",
            random_seed=42,
            verbose=False,
            allow_writing_files=False,
            thread_count=-1,
        ),
    }


def main():
    data = load_data()
    all_features = make_features(data)
    next_gld = data["GLD"].shift(-1)

    # Drop initial rows without enough lag history and the last row, whose
    # next-observation target is not yet known.
    valid = all_features.notna().all(axis=1) & next_gld.notna()
    x = all_features.loc[valid].reset_index(drop=True)
    y = next_gld.loc[valid].reset_index(drop=True)

    n_rows = len(x)
    train_end = int(n_rows * 0.70)
    validation_end = int(n_rows * 0.85)

    if train_end == 0 or validation_end >= n_rows:
        raise ValueError("Not enough rows after feature engineering.")

    x_train = x.iloc[:train_end]
    y_train = y.iloc[:train_end]
    x_validation = x.iloc[train_end:validation_end]
    y_validation = y.iloc[train_end:validation_end]
    x_test = x.iloc[validation_end:]
    y_test = y.iloc[validation_end:]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    models = make_models()
    fitted_models = {}
    validation_rmse = {}
    report_rows = []

    # Fit only on the earliest segment; select using a later validation segment.
    for name, model in models.items():
        model.fit(x_train, y_train)
        fitted_models[name] = model

        validation_prediction = model.predict(x_validation)
        validation_score = metrics(y_validation, validation_prediction)
        validation_rmse[name] = validation_score["rmse"]

        test_prediction = model.predict(x_test)
        test_score = metrics(y_test, test_prediction)

        report_rows.append(
            {
                "model": name,
                "validation_rmse": validation_score["rmse"],
                "test_rmse": test_score["rmse"],
                "test_mae": test_score["mae"],
                "test_r2": test_score["r2"],
            }
        )

    # Simple baseline: tomorrow's forecast equals the latest observed GLD.
    persistence_prediction = x_test["GLD_current"].to_numpy()
    baseline_score = metrics(y_test, persistence_prediction)
    report_rows.append(
        {
            "model": "Previous GLD close baseline",
            "validation_rmse": np.nan,
            "test_rmse": baseline_score["rmse"],
            "test_mae": baseline_score["mae"],
            "test_r2": baseline_score["r2"],
        }
    )

    results = pd.DataFrame(report_rows)
    results.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)

    print("Chronological holdout comparison")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.3f}"))

    selected_name = min(validation_rmse, key=validation_rmse.get)
    print(f"\nSelected using validation RMSE: {selected_name}")

    # Refit the selected model on all labeled rows before forecasting the next
    # observation. The earlier test metrics remain the holdout evaluation.
    final_model = make_models()[selected_name]
    final_model.fit(x, y)

    latest_features = all_features.iloc[[-1]]
    if latest_features.isna().any().any():
        raise ValueError("The latest row lacks enough history for forecast features.")

    forecast = float(final_model.predict(latest_features)[0])
    reference_date = data["Date"].iloc[-1].date().isoformat()

    forecast_frame = pd.DataFrame(
        [
            {
                "reference_date": reference_date,
                "forecast_horizon": "next trading observation",
                "predicted_GLD": round(max(forecast, 0), 4),
                "model": selected_name,
            }
        ]
    )
    forecast_frame.to_csv(
        OUTPUT_DIR / "next_observation_forecast.csv",
        index=False,
    )

    joblib.dump(
        {
            "model": final_model,
            "model_name": selected_name,
            "feature_columns": list(all_features.columns),
        },
        OUTPUT_DIR / "gold_forecast_model.joblib",
    )

    print(f"Latest observed date: {reference_date}")
    print(f"Next-observation GLD forecast: ${forecast:,.2f}")
    print(f"Saved results in: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()