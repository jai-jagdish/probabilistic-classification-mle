# Probabilistic Classification & Maximum Likelihood Estimation Framework

From-scratch Python implementations of **Gaussian Naive Bayes** and **L2-regularized Logistic Regression** via Maximum Likelihood Estimation (MLE), paired with exploratory statistical analysis, correlation filtering, PCA, calibration diagnostics, precision-recall trade-off evaluation, 5-fold cross-validation variance, and `<0.1%` parity verification against `scikit-learn`.

## Structure

```text
├── main.py                  # Run full pipeline and generate outputs/
├── requirements.txt         # Python dependencies
├── prob_mle/
│   ├── classifiers.py       # GaussianNaiveBayesMLE & L2LogisticRegressionMLE (pure-NumPy L-BFGS)
│   ├── preprocessing.py     # EDA, StandardScalerMLE, CorrelationFilter, PCATransformer, pipeline
│   ├── evaluation.py        # Log-loss, Brier score, ECE/MCE, PR curves/AP, stratified K-fold CV
│   ├── plots.py             # Correlation, PCA, calibration, PR trade-off, parity & CV plots
│   └── benchmarks.py        # Multi-feature benchmarks (breast_cancer, wine, digits) vs scikit-learn
├── tests/
│   └── test_framework.py    # Unit & end-to-end parity tests
└── outputs/                 # Generated CSV/JSON/Markdown reports and PNG figures
```

## Usage

Install dependencies:

```powershell
pip install -r requirements.txt
```

Run the framework:

```powershell
python main.py
```

Run tests:

```powershell
python -m pytest -v
```
