# Credit Risk Benchmark

**A reproducible ML model comparison framework — applied to a public
credit-scoring dataset, with explicit limits on statistical inference and lending use.**

![Python](https://img.shields.io/badge/python-3.12-blue)
![CI](https://img.shields.io/badge/CI-GitHub%20Actions-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-36%20passing-brightgreen)

## The Problem This Solves

Most ML portfolio projects compare models by training each one once and
picking whichever gets the highest accuracy on a single train/test split.
That comparison is not statistically sound — a single split is one random
draw, and two models that are genuinely close in quality can swap rankings
purely by chance. This project instead treats "which model is actually
better?" as the same kind of question an A/B test answers: it runs
**repeated stratified cross-validation** to get a real distribution of
scores per model, then summarizes score variation and includes exploratory paired
comparisons. Because repeated cross-validation folds are dependent, the
current fold-wise tests and confidence intervals are descriptive diagnostics,
not confirmatory significance tests. The project documents this limitation
rather than treating repeated folds as independent observations.

It's applied here to a real, public credit-scoring dataset (4,454 loan
applicants, genuine missing data, realistic class imbalance) — not a
synthetic or pre-cleaned toy dataset.

**This repository is also a tutorial.** Every module has an accompanying
doc in [`docs/`](docs/) explaining *why* it exists and which
statistics/ML-theory concept it applies, written so the reasoning behind
every design decision is explicit, not left as an exercise for the reader.

## Why This Dataset

We use [`modeldata::credit_data`](https://github.com/vincentarelbundock/Rdatasets/blob/master/csv/modeldata/credit_data.csv)
(4,454 rows, 13 raw features, target = good/bad credit risk), sourced via
the public [Rdatasets](https://github.com/vincentarelbundock/Rdatasets)
project. We picked it over the more commonly-used synthetic
churn/Titanic/Iris datasets specifically because it has **real missing
values** (Income is missing for 381 applicants — an actual data-collection
gap, not something we removed for a tutorial), a **realistic class
imbalance** (71.8% good / 28.2% bad), and a genuine mix of numeric and
categorical features that forces real preprocessing decisions instead of
`df.dropna()` and calling it done.

## Architecture

```mermaid
flowchart TD
    A[data/raw/credit_data.csv] --> B[data_loader.py<br/>schema validation]
    B --> C[features.py<br/>6 engineered features]
    C --> D[preprocessing.py<br/>leakage-free ColumnTransformer]
    D --> E[models.py<br/>6 model pipelines]
    E --> F[benchmark.py<br/>repeated stratified CV<br/>+ paired significance tests]
    F --> G[evaluate.py<br/>learning curves]
    F --> H[train.py<br/>orchestration]
    H --> I[MLflow tracking]
    H --> J[results/best_model.pkl]
    J --> K[serve.py<br/>FastAPI + pydantic]
    K --> L[docker-compose:<br/>API + MLflow UI]
```

## Saved Benchmark Results

Run with 5-fold × 5-repeat stratified cross-validation (25 fold-scores per
model) on the full dataset. These are the **saved outputs** from `python -m src.train`. They summarize
the current repeated-CV run; see the inference caveat below before interpreting
the pairwise statistics.

| Model | Mean F1 | Std | 95% CI |
| --- | --- | --- | --- |
| **SVM** | **0.6425** | 0.0219 | [0.6334, 0.6515] |
| Logistic Regression | 0.6358 | 0.0215 | [0.6269, 0.6447] |
| XGBoost | 0.6351 | 0.0171 | [0.6280, 0.6422] |
| Random Forest | 0.6184 | 0.0236 | [0.6087, 0.6282] |
| Neural Net (MLP) | 0.5789 | 0.0368 | [0.5637, 0.5941] |
| KNN | 0.4492 | 0.0287 | [0.4373, 0.4610] |

### Exploratory Pairwise Comparisons — Not Confirmatory Inference

| Comparison | Exploratory p-value* | Cohen's d* | Fold-wise 95% CI* | Descriptive reading |
| --- | --- | --- | --- | --- |
| SVM vs. Logistic Regression | 0.0166 | 0.515 (medium) | [0.0013, 0.0121] | SVM has the higher mean in these folds |
| SVM vs. XGBoost | 0.0530 | 0.407 (small-medium) | [-0.0001, 0.0149] | Small observed difference; interval crosses zero |
| XGBoost vs. Random Forest | <0.0001 | 1.044 (large) | [0.0101, 0.0232] | XGBoost has the higher mean in these folds |
| SVM vs. KNN | <0.0001 | 5.686 (huge) | [0.1793, 0.2074] | Large observed separation in these folds |

*Important inference limitation:* the values above reproduce the
existing fold-wise paired tests and intervals. Repeated k-fold CV reuses
observations across training sets, so its 25 fold scores are correlated.
The ordinary paired t-test/Wilcoxon procedures and standard t intervals
used to generate these values do not account for that dependence; the
four displayed comparisons are also unadjusted for multiple testing.
Consequently, their p-values and intervals must **not** be interpreted as
valid confirmatory evidence of statistical significance.

The defensible result is descriptive: SVM has the highest mean F1 in the
saved benchmark, while XGBoost is close. A corrected resampling procedure
or an untouched external test set is needed before claiming a statistically
reliable winner. The final model-selection CV also serves as the reported
performance estimate, so selection optimism remains possible. See
[`docs/04_statistical_benchmarking.md`](docs/04_statistical_benchmarking.md)
for the full explanation.

### Bias-Variance Diagnostics

Learning curves (`results/learning_curve_*.png`) reveal something the
leaderboard alone doesn't:

| Model | Train F1 | Val F1 | Gap | Diagnosis |
| --- | --- | --- | --- | --- |
| SVM | 0.7025 | 0.6362 | 0.0663 | Well-fit |
| Random Forest | 0.8761 | 0.6085 | 0.2676 | **Overfitting** |

Random Forest is memorizing training data more than it's generalizing —
despite a cross-validated F1 not dramatically below SVM's. See
[`docs/05_bias_variance_diagnostics.md`](docs/05_bias_variance_diagnostics.md).

## Project Structure

```
credit-risk-benchmark/
├── data/raw/credit_data.csv       # the real dataset
├── src/
│   ├── data_loader.py              # schema validation
│   ├── features.py                 # 6 justified engineered features
│   ├── preprocessing.py            # leakage-free ColumnTransformer
│   ├── models.py                   # 6-model Factory
│   ├── benchmark.py                # repeated CV + significance testing
│   ├── evaluate.py                 # learning curves
│   ├── train.py                    # orchestration + MLflow
│   └── serve.py                    # FastAPI + pydantic
├── tests/                          # 36 tests: data validation, leakage
│                                    # prevention, statistical logic, model
│                                    # regression, API contract
├── docs/                           # a tutorial doc per module — why it
│                                    # exists, which concepts it applies
├── results/                        # real, saved benchmark output
├── .github/workflows/ci.yml
├── Dockerfile
├── docker-compose.yml
└── requirements.txt                # exact pinned versions
```

## How to Run

### Local

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

python -m src.train                 # REQUIRED FIRST: runs the full benchmark,
                                     # saves results/best_model.pkl (gitignored --
                                     # a ~700KB binary, regenerated, not committed)

python -m src.evaluate               # generates learning curve diagnostics
pytest tests/ -v                     # 36 tests, including anti-leakage proofs
                                     # (API tests auto-skip with a clear message
                                     # if you haven't run `train` yet)

uvicorn src.serve:app --reload --port 8000
# visit http://127.0.0.1:8000/docs
```

### Docker

```bash
docker compose up --build
# API:       http://localhost:8000/docs
# MLflow UI: http://localhost:5000
```

(Docker serves the API from an already-trained `results/best_model.pkl` —
run `python -m src.train` locally first, or add a training step to the
Dockerfile if you want training to happen inside the container.)

### Example Request

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "seniority": 5, "home": "rent", "time": 48, "age": 32,
  "marital": "married", "records": "no", "job": "fixed",
  "expenses": 60, "income": 150, "assets": 3000, "debt": 0,
  "amount": 1200, "price": 1600
}'
# {"risk_probability": 0.0962, "predicted_label": "good", "model_used": "SVC"}
```

## Tutorial Docs

Every module has a companion doc explaining the reasoning behind it, not
just what the code does:

1. [Data and Feature Engineering](docs/01_data_and_features.md)
2. [The Preprocessing Pipeline (and leakage prevention)](docs/02_preprocessing_pipeline.md)
3. [Model Selection — why these six families](docs/03_model_selection.md)
4. [Statistical Benchmarking — the core idea of this project](docs/04_statistical_benchmarking.md)
5. [Bias-Variance Diagnostics](docs/05_bias_variance_diagnostics.md)
6. [Experiment Tracking with MLflow](docs/06_mlflow_tracking.md)
7. [Serving with FastAPI](docs/07_api_serving.md)
8. [Testing Strategy and CI](docs/08_testing_and_ci.md)

## What I'd Improve With More Time

- **Hyperparameter tuning per model family** (Optuna/GridSearchCV) before
  the statistical comparison — the current benchmark uses reasonable
  defaults for each model, which is a fair comparison of "out of the box"
  quality but not each model's absolute ceiling.
- **SHAP values** for the winning model, to explain individual predictions
  to a non-technical stakeholder (or a loan applicant asking "why was I
  denied?") — important for a real credit-risk deployment, not just
  optional polish.
- **A leakage-safe, untouched final test set or nested CV**, with the
  model-selection process kept separate from final performance reporting.
  The current workflow uses the same repeated CV results to rank models and
  report performance, which can make the selected winner's score optimistic.
- **Dependence-aware statistical comparison and multiplicity control.**
  Repeated CV fold scores are correlated, and the saved pairwise p-values
  are unadjusted across comparisons. Use a corrected resampling method or
  independent external evaluation before making confirmatory claims.
- **Threshold selection and probability calibration.** The API's 0.5
  cutoff is an illustrative default, not a lending policy. Evaluate
  calibration and compare thresholds using explicit error costs, approval
  constraints and fairness analysis before any decision-support use.
- **Data/prediction drift monitoring** once deployed — a credit-risk model
  trained on one economic period will not stay accurate indefinitely; see
  the Python Mastery Handbook's note on this exact issue.
- **A model registry stage** (MLflow Model Registry, not just experiment
  tracking) to formally version "production" vs. "staging" models rather
  than a single `results/best_model.pkl` file.

## License

MIT — see [LICENSE](LICENSE).
