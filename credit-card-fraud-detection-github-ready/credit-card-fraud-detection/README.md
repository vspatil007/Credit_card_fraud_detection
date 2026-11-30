# Credit Card Fraud Detection

A machine-learning project that identifies potentially fraudulent credit-card transactions using a **Random Forest classifier**. The original analysis notebook explores class imbalance, transaction amounts, correlations, model training, and classification metrics. This repository also includes a reproducible training script, a prediction API, and Docker setup.

## Project structure

```text
credit-card-fraud-detection/
├── artifacts/                         # Generated model and evaluation outputs
├── data/
│   └── .gitkeep                       # Put creditcard.csv here (not committed)
├── notebooks/
│   └── credit_card_fraud_detection_original.ipynb
├── src/
│   ├── __init__.py
│   ├── train.py                        # Train, evaluate, and save model
│   └── api.py                          # FastAPI inference service
├── .dockerignore
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements-dev.txt
├── Makefile
└── README.md
```

## Dataset

This project expects a CSV file named `creditcard.csv` in `data/`. The expected target column is `Class`:

- `0` — normal transaction
- `1` — fraudulent transaction

The commonly used European credit-card fraud dataset contains anonymized PCA features (`V1`–`V28`) plus `Time`, `Amount`, and `Class`. **The dataset is not included in this repository.** Obtain it from an authorized source and place it at `data/creditcard.csv`. Do not commit private, licensed, or sensitive transaction data.

## Quick start (local Python)

Python 3.10 or newer is recommended.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv

# Windows PowerShell:
.venv\Scripts\Activate.ps1

# macOS / Linux:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add the dataset
# data/creditcard.csv

# 4. Train and evaluate
python -m src.train --data data/creditcard.csv

# 5. Start the prediction API
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000/docs` for interactive API documentation.

## Docker

Make sure `data/creditcard.csv` exists before building/running. The Docker image includes the code and dependencies; mount the dataset and artifacts as volumes.

```bash
docker compose up --build
```

API docs: `http://localhost:8000/docs`

To train inside the container:

```bash
docker compose run --rm fraud-api python -m src.train --data data/creditcard.csv
```

The API expects a trained model at `artifacts/fraud_model.joblib`. Run training before requesting predictions.

## API usage

`POST /predict` accepts one transaction or a batch. Each transaction must contain the same feature columns used during training, excluding `Class`.

Example request shape (replace values with real feature values from your dataset):

```json
{
  "transactions": [
    {
      "Time": 0,
      "V1": -1.35,
      "V2": 0.07,
      "V3": 2.53,
      "V4": 1.37,
      "V5": -0.34,
      "V6": 0.46,
      "V7": 0.24,
      "V8": 0.10,
      "V9": 0.36,
      "V10": 0.09,
      "V11": -0.55,
      "V12": -0.62,
      "V13": -0.99,
      "V14": -0.31,
      "V15": 1.47,
      "V16": -0.47,
      "V17": 0.21,
      "V18": 0.03,
      "V19": 0.40,
      "V20": 0.25,
      "V21": -0.02,
      "V22": 0.28,
      "V23": -0.11,
      "V24": 0.07,
      "V25": 0.13,
      "V26": -0.19,
      "V27": 0.13,
      "V28": -0.02,
      "Amount": 149.62
    }
  ]
}
```

Example response:

```json
{
  "predictions": [
    {
      "prediction": 0,
      "label": "normal",
      "fraud_probability": 0.02
    }
  ]
}
```

The example values are illustrative only and are **not** a known labeled transaction.

## Model and evaluation

The training script:
1. Loads the CSV and validates the target column.
2. Separates predictors from `Class`.
3. Splits data into train and test sets using a stratified split.
4. Fits a Random Forest with class weighting to account for class imbalance.
5. Reports accuracy, precision, recall, F1, Matthews correlation coefficient, ROC-AUC, and a classification report.
6. Saves the fitted model, metrics, and confusion-matrix image under `artifacts/`.

For fraud detection, do not judge performance by accuracy alone: the normal class is typically much larger. Review fraud-class precision/recall, F1, confusion matrix, and ROC-AUC (and consider PR-AUC and threshold tuning before deployment).

## Notes about the original notebook

The original notebook is preserved under `notebooks/`. The runnable training script is a cleaned-up implementation of the same Random Forest workflow. It uses a stratified split and evaluates the original test labels without imputing `y_test` after prediction. The original notebook's post-prediction imputation step is not appropriate for model evaluation and has therefore not been carried into the training script.

## Reproducibility

- Set `--random-state` to control the train/test split and model randomness.
- The model is trained on the dataset's feature columns; prediction requests must provide those same columns.
- Generated artifacts are local outputs and are ignored by Git by default, except for the tracked `.gitkeep`.

## Future improvements

- Compare Random Forest with Logistic Regression, XGBoost, and LightGBM.
- Tune the classification threshold using the precision-recall curve and business costs.
- Add PR-AUC, cross-validation, and model calibration.
- Add tests, CI, model monitoring, and data-drift checks.
- Consider temporal validation if transaction timestamps are used to simulate future deployment.

## Disclaimer

This is an educational portfolio project, not a production banking fraud-control system. Validate data rights, security, model performance, latency, and operational controls before any real-world use.
