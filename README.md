# TabPFN RiskLab: from attention to fraud detection

Two things in one repository: **how a tabular foundation model works inside**, and **whether one helps on a fraud-detection problem**.

| Track | What you get | Start here |
| --- | --- | --- |
| Understand | A step-by-step trace of the nanoTabPFN architecture, with inputs and outputs printed | [`TabPFN_model_from_inside.ipynb`](tabpfn/TabPFN_model_from_inside.ipynb) |
| Apply | Pretrained TabPFN against Logistic Regression and HistGradientBoosting on PaySim, with a scoring API | [`src/`](src) |

The two tracks use different models. The notebooks study the small, untrained [nanoTabPFN](https://github.com/automl/nanoTabPFN) architecture. The fraud benchmark uses the pretrained model from the `tabpfn` package.

## How the architecture works

TabPFN is a transformer that reads a table. Labelled training rows are its context, and one forward pass predicts the test rows.

```mermaid
flowchart TD
    A[Features] --> B[Feature encoder]
    C[Training labels] --> D[Target encoder]
    B --> E[Table of cell embeddings]
    D --> E
    E --> F[Attention across columns]
    F --> G[Attention across rows]
    G --> H[MLP]
    H -->|repeat per layer| F
    H --> I[Decoder: test rows, label column]
    I --> J[Class probabilities]
```

- Every table cell is a token. There is no text or vocabulary.
- Features are normalised with training-row statistics only.
- Test rows attend only to training rows, so they do not influence each other.

## Fraud benchmark

**Question:** with a chronological split, does TabPFN add value over standard baselines on highly imbalanced transactions?

<!-- RESULTS:START -->
Run the training command below, then `python scripts/update_results.py`.
<!-- RESULTS:END -->

### Design choices

- **Chronological split:** the oldest rows train, later rows validate, the latest rows test.
- **No leakage:** post-transaction balances, the built-in fraud flag and account IDs are excluded.
- **Imbalance:** average precision is the main metric; accuracy is not used.
- **Threshold:** chosen on validation data to maximise F1, never on test data.
- **Same inputs:** all models get the same features and training sample.

### Limitations

- PaySim is synthetic, so results do not show real-world fraud performance.
- The default run is small (1,000 training, 500 validation and 1,000 test rows), so scores can change a lot with the sample.
- Validation and test use the last rows of their periods, not the whole periods.
- The training sample is class-balanced, so probabilities are not calibrated to the real fraud rate.
- Results come from a single time split.

## Quick start

Python 3.10 to 3.12.

```bash
git clone https://github.com/maheshwari2000/tabpfn-from-scratch.git
cd tabpfn-from-scratch
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Notebooks** (CPU, no data needed):

```bash
pip install torch notebook
jupyter notebook tabpfn/TabPFN_model_from_inside.ipynb
```

**Benchmark:** download [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) into `data/raw/`, then:

```bash
python -m src.train --data data/raw/PS_20174392719_1491204439457_log.csv
python scripts/update_results.py
```

TabPFN may require a model download and license acceptance on first use. See the [Prior Labs documentation](https://docs.priorlabs.ai/).

## Scoring API

After training:

```bash
uvicorn src.api:app --reload      # docs at http://127.0.0.1:8000/docs
```

```bash
curl -X POST http://127.0.0.1:8000/score -H "Content-Type: application/json" \
  -d '{"step":500,"type":"TRANSFER","amount":8500,"oldbalanceOrg":9000,"oldbalanceDest":1000}'
```

This is a demonstration, not a payment authorisation system.

## Layout

```text
tabpfn/    architecture notebooks and nanoTabPFN model.py
src/       data, features, training, evaluation, API
tests/     feature contract and split tests
scripts/   README results updater
```

## Next steps

- Evaluate over several time windows and on larger test sets.
- Calibrate probabilities at the natural fraud rate.
- Train the nanoTabPFN architecture and compare it with the pretrained model.

## Credits and licenses

- `tabpfn/model.py` comes from [automl/nanoTabPFN](https://github.com/automl/nanoTabPFN) under Apache 2.0 ([license](tabpfn/LICENSE)). The notebooks follow its design.
- PaySim: Lopez-Rojas, Elmir and Axelsson, *PaySim: A financial mobile money simulator for fraud detection*, EMSS 2016.
- Other project code is MIT licensed. Dataset and model weights have their own terms.
