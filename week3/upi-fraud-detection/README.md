# UPI Fraud Detection

An educational machine-learning pipeline for transaction risk analysis. It combines a supervised LightGBM classifier with an Isolation Forest anomaly score and creates batch review predictions.

## Project contents

- `src/train_model.py` — builds past-only transaction features, trains and evaluates models, and saves the model bundle and reports.
- `src/predict.py` — scores a CSV using a trained model and writes a review file.
- `data/` — place your labeled training CSV here.
- `outputs/` — generated model, metrics, feature importance, and prediction files.

## 1. Prepare data

Use a real, authorized dataset with one row per transaction. Save it as `data/upi_transactions.csv`. Required columns:

| Column | Meaning |
|---|---|
| `timestamp` | Transaction date/time parseable by pandas |
| `user_id` | Pseudonymous account/customer identifier |
| `amount` | Numeric transaction amount |
| `merchant_category` | Merchant category label. `transaction_type` or `receiver_type` is accepted as a fallback. |
| `device_id` | Pseudonymous device identifier. `device_type` can be used as a fallback; `new_device_flag` is preferred when supplied. |
| `is_fraud` | Label: `1` for fraud, `0` for legitimate |

An optional `transaction_id` is carried into predictions. Do not include names, phone numbers, account numbers, PINs, or other direct identifiers. This repository does not include fabricated training records; results depend on your dataset and labels.

The supplied UPI CSV schema is supported: its `transaction_type` is used in place of `merchant_category`, and `new_device_flag` supplies the device-change feature. `device_type` is used only if there is no `device_id` or `new_device_flag`.

## 2. Install

From this folder in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run the commands in Command Prompt using `.venv\Scripts\activate.bat` instead.

## 3. Train and evaluate

```powershell
python src/train_model.py --data data/upi_transactions.csv
```

The script sorts transactions by time and makes chronological train/validation/test partitions. Velocity, previous-transaction, off-hour, and device-change features use only earlier records. The Isolation Forest is fitted on legitimate training transactions. Validation data selects decision thresholds; the final report is computed on the later test period.

Generated files:

- `outputs/model_bundle.joblib`
- `outputs/model_metrics.csv`
- `outputs/feature_importance.csv`
- `outputs/test_predictions.csv`

Metrics include precision, recall, F1, average precision (PR area summary), and confusion-matrix counts. For fraud detection, review recall and precision together and select operating thresholds with domain experts; a high score is not proof of fraud.

## 4. Score transactions

```powershell
python src/predict.py --data data/new_transactions.csv --model outputs/model_bundle.joblib --output outputs/predictions.csv
```

The scoring CSV needs the same raw columns except `is_fraud`. Include sufficient earlier transaction history for each user when you want meaningful velocity and device-change features. Predictions are batch outputs for human review.

## Scope and limitations

This is a learning project, not a live UPI payment integration or a production fraud-prevention service. It does not guarantee sub-second latency, prevent transfers, or establish clinical/financial certainty. Validate data quality, temporal drift, privacy controls, threshold costs, and performance before any operational use. Synthetic or public datasets may not represent actual UPI transaction behavior.

## References

- [Scikit-learn Isolation Forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html)
- [LightGBM LGBMClassifier](https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.LGBMClassifier.html)
