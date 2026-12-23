# TabPFN RiskLab: Cost-Aware Fraud Intelligence

An end-to-end portfolio project that evaluates a pretrained tabular foundation model against conventional ML baselines for highly imbalanced transaction-fraud detection.

**Core question:** Under a realistic chronological evaluation and a fixed fraud-review capacity, does TabPFN add value over Logistic Regression and tree-based models?

> **Data note:** PaySim is a synthetic mobile-money transaction simulator, not a production bank dataset. Results on it are a reproducible benchmark, not evidence of production fraud-detection performance.

## What this project demonstrates

- Temporal train/test separation rather than a random split.
- A feature-availability audit: only transaction-time/pre-transaction fields are used; post-transaction balances and the dataset's built-in fraud flag are excluded.
- Imbalanced classification with PR-AUC, precision, recall, and recall at a fixed review budget.
- A fair, bounded TabPFN experiment alongside Logistic Regression and HistGradientBoosting.
- Threshold selection on validation data, not the final test set.
- A FastAPI scoring endpoint and a simple model artifact.
- Basic feature-distribution drift reporting.

## Architecture

```text
PaySim CSV
   |
   v
Schema validation + feature availability audit
   |
   v
Temporal split (oldest -> train, next -> validation, latest -> test)
   |
   +--> Logistic Regression
   +--> HistGradientBoosting
   +--> TabPFN (pretrained Transformer; inference-time conditioning)
   |
   v
Validation-only threshold selection
   |
   v
Chronological test evaluation + review-capacity analysis
   |
   +--> metrics/model_comparison.csv
   +--> artifacts/model.joblib
   +--> artifacts/metadata.json
   |
   v
FastAPI /score endpoint + /health
```

## Dataset

Download **Synthetic Financial Datasets for Fraud Detection (PaySim)** from [Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1). Put the CSV here:

```text
data/raw/PS_20174392719_1491204439457_log.csv
```

The dataset contains simulated mobile-money transactions. The original PaySim work describes a simulator based on real transaction logs; the public data are synthetic. Cite the original work when using the data:

Lopez-Rojas, E. A., Elmir, A., & Axelsson, S. (2016). *PaySim: A financial mobile money simulator for fraud detection*. European Modelling and Simulation Symposium.

Do not commit the dataset to GitHub.

## Quick start

Python 3.10–3.12 is recommended.

```bash
git clone https://github.com/<your-username>/tabpfn-risklab.git
cd tabpfn-risklab

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

Place the downloaded CSV in `data/raw/`, then run:

```bash
python -m src.train \
  --data data/raw/PS_20174392719_1491204439457_log.csv \
  --output artifacts \
  --max-train-rows 5000 \
  --test-rows 100000
```

The default training cap is intentionally conservative for local CPU/MPS experimentation. The training sample is class-balanced; validation and test retain their natural class distribution. Increase the cap only after checking memory, hardware, and the selected TabPFN checkpoint's current limits.

TabPFN may require a first-run model download and license acceptance. Check the current [PriorLabs model and license documentation](https://docs.priorlabs.ai/) before using any checkpoint. The project code does not grant rights to model weights. For a public portfolio demo, clearly disclose the checkpoint used and its license; do not use a non-commercial checkpoint in a commercial service.

## Start the API

After training:

```bash
uvicorn src.api:app --reload
```

Open `http://127.0.0.1:8000/docs`.

Example request:

```bash
curl -X POST http://127.0.0.1:8000/score \
  -H "Content-Type: application/json" \
  -d '{
    "step": 500,
    "type": "TRANSFER",
    "amount": 8500,
    "oldbalanceOrg": 9000,
    "oldbalanceDest": 1000
  }'
```

The API returns a fraud probability and a decision using the threshold selected on validation data. It is a demonstration service, not a payment authorization system.

## Outputs

- `artifacts/model.joblib`: selected estimator and feature schema.
- `artifacts/metadata.json`: selected model, threshold, feature list, split boundaries.
- `metrics/model_comparison.csv`: model comparison on the chronological test period.
- `metrics/test_predictions.csv`: probabilities and labels for audit.
- `metrics/drift_report.csv`: train-vs-test feature PSI.

## Methodology choices that matter

### 1. Avoiding target leakage

The following are deliberately excluded:
- `newbalanceOrig` and `newbalanceDest`: post-transaction balances.
- `isFlaggedFraud`: an existing rule/flag that can leak operational detection information.
- `nameOrig` and `nameDest`: raw identifiers, which are not generalizable predictors by themselves.

The model uses transaction type, amount, time step, and pre-transaction balances. These are treated as available at scoring time for this project; a real deployment must verify the exact event-time data contract.

### 2. Temporal validation

Rows are ordered by `step`. The oldest portion is used for training, the middle portion for validation, and the latest portion for testing. This better approximates predicting future transactions than a random split.

### 3. Imbalance and operating point

Accuracy is not the primary metric because fraud is rare. The project reports average precision (area under the precision-recall curve), ROC-AUC, precision, recall, F1, and recall among the top 1% highest-risk test transactions.

The decision threshold is selected using validation data to maximize F1. The final test set is not used for threshold tuning.

### 4. Fair comparison

All models receive the same feature columns and the same training sample. TabPFN is called through its scikit-learn-compatible interface. It is not conventionally gradient-trained on this dataset: `fit()` prepares the supplied examples as context for inference.

## Important limitations

- PaySim is synthetic and contains simulator-specific patterns. Strong scores may reflect the simulator's rules rather than generalizable fraud intelligence.
- The default script trains on a bounded, class-balanced sample to make local TabPFN experiments feasible. This changes training prevalence; probabilities may need calibration on a representative validation sample before real deployment.
- This starter project does not implement streaming velocity features, online learning, human review queues, or production-grade monitoring.
- The PSI report is a simple univariate drift diagnostic, not proof of model degradation.
- Never report performance numbers in a resume until you have run the project and independently verified the saved results.

## Next experiments

1. Repeat the benchmark over multiple chronological cutoffs.
2. Compare class-balanced vs. prevalence-preserving training samples.
3. Calibrate probabilities on a natural-prevalence validation window.
4. Measure recall at fixed alert budgets (e.g. 100, 250, 500 alerts/day).
5. Add entity-level historical velocity features using strictly prior transactions.
6. Add SHAP for tree models and a separate explanation strategy for TabPFN.
7. Containerize the API and add CI tests.

## Repository layout

```text
tabpfn-risklab/
├── data/raw/                 # local dataset; not committed
├── artifacts/                # trained model and metadata
├── metrics/                  # evaluation outputs
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── features.py
│   ├── evaluation.py
│   ├── train.py
│   └── api.py
├── tests/
│   └── test_features.py
├── .gitignore
├── requirements.txt
└── README.md
```

## License

The project code is released under the MIT License. Dataset and pretrained model weights have separate terms; review their licenses independently.
