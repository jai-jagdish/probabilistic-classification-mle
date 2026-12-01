# Probabilistic Classification & Maximum Likelihood Estimation Framework

From-scratch Python implementations of **Gaussian Naive Bayes** and **L2-regularized Logistic Regression** via Maximum Likelihood Estimation (MLE), paired with exploratory statistical analysis, correlation filtering, PCA, calibration diagnostics, precision-recall trade-off evaluation, 5-fold stratified cross-validation variance, and `<0.1%` parity verification against `scikit-learn`.

## Mathematical Formulation

### Gaussian Naive Bayes (MLE)
Assuming conditional independence of features given class $y = k \in \{1, \dots, K\}$, the class posterior is modeled as:

$$P(y = k \mid \mathbf{x}) \propto \hat{\pi}_k \prod_{j=1}^{d} \unicode{x1D4A9}\left(x_j \mid \hat{\mu}_{kj}, \hat{\sigma}_{kj}^2\right)

with closed-form MLE estimates over $N_k = \sum_{i=1}^{N} \mathbb{I}(y_i = k)$ training samples in class $k$:

$$\hat{\pi}_k = \frac{N_k}{N}, \qquad \hat{\mu}_{kj} = \frac{1}{N_k} \sum_{i : y_i = k} x_{ij}, \qquad \hat{\sigma}_{kj}^2 = \frac{1}{N_k} \sum_{i : y_i = k} (x_{ij} - \hat{\mu}_{kj})^2$$

### L2-Regularized Logistic Regression (Pure-NumPy L-BFGS)
Class probabilities are modeled via the softmax (multinomial logistic) link:

$$P(y = k \mid \mathbf{x}; \mathbf{W}, \mathbf{b}) = \frac{\exp(\mathbf{w}_k^\top \mathbf{x} + b_k)}{\sum_{c=1}^{K} \exp(\mathbf{w}_c^\top \mathbf{x} + b_c)}$$

Parameters $(\mathbf{W}, \mathbf{b})$ are estimated by minimizing the L2-regularized negative log-likelihood using a pure-NumPy L-BFGS optimizer (with the bias $\mathbf{b}$ unregularized):

$$\mathcal{L}(\mathbf{W}, \mathbf{b}) = -\sum_{i=1}^{N} \log P(y_i \mid \mathbf{x}_i; \mathbf{W}, \mathbf{b}) + \frac{\lambda}{2} \Vert{}\mathbf{W}\Vert{}_F^2$$

## Benchmark Results (`prob_mle` vs. `scikit-learn`)

Across all **18 benchmark comparisons** (`3 datasets × 3 representations × 2 model families`), the from-scratch implementations achieve exact prediction parity and match `scikit-learn` well within the `<0.1%` threshold:

* **Max Accuracy Difference:** `0.000000%`
* **Max Log-Loss Relative Difference:** `0.000104%`
* **Max Predicted Probability Absolute Difference:** `2.24 × 10⁻⁵`

### Standardized Feature Benchmarks

| Dataset | Model | Test Acc (`prob_mle`) | Test Acc (`sklearn`) | Log-Loss (`prob_mle`) | Log-Loss (`sklearn`) | Log-Loss Rel Δ | Brier | ECE | PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `breast_cancer` | Gaussian NB | `0.9371` | `0.9371` | `0.408756` | `0.408756` | `0.000000%` | `0.1140` | `0.0616` | `0.9929` |
| `breast_cancer` | L2 LogReg | `0.9860` | `0.9860` | `0.067984` | `0.067984` | `0.000005%` | `0.0362` | `0.0285` | `0.9986` |
| `wine` | Gaussian NB | `0.9778` | `0.9778` | `0.023626` | `0.023626` | `0.000000%` | `0.0154` | `0.0172` | `1.0000` |
| `wine` | L2 LogReg | `1.0000` | `1.0000` | `0.067051` | `0.067051` | `0.000003%` | `0.0294` | `0.0567` | `1.0000` |
| `digits` | Gaussian NB | `0.7644` | `0.7644` | `4.691731` | `4.691731` | `0.000000%` | `0.4461` | `0.2214` | `0.8433` |
| `digits` | L2 LogReg | `0.9778` | `0.9778` | `0.104540` | `0.104540` | `0.000020%` | `0.0456` | `0.0320` | `0.9936` |

### Key Empirical Findings
* **Decorrelation & Naive Bayes Calibration:** On `digits`, projecting correlated pixel features onto orthogonal principal components (`corr_filtered_pca`, 39 PCs at 95.0% EVR) directly mitigates Gaussian NB's conditional independence violation—improving test accuracy from `0.7644` to `0.9067`, reducing log-loss from `4.6917` to `0.6974`, and lowering ECE from `0.2214` to `0.0495`.
* **Collinearity Conditioning:** On `breast_cancer`, removing highly collinear features (`|r| >= 0.85`, 30 → 18 features) cuts the feature correlation matrix condition number from `99,828.1` down to `279.9`.

Full 18-configuration parity, EDA/PCA, and 5-fold stratified CV variance tables are available in [`outputs/summary_report.md`](Probabilistic%20Classification/outputs/summary_report.md).

## Diagnostic Plots

### Parity & 5-Fold Cross-Validation Variance
![Benchmark Parity and CV Variance](Probabilistic%20Classification/outputs/parity_and_cv_variance.png)
### Model Calibration Diagnostics
![Model Calibration Diagnostics](Probabilistic%20Classification/outputs/calibration_reliability.png)

### Precision-Recall Trade-offs
![Precision-Recall Trade-offs](Probabilistic%20Classification/outputs/precision_recall_curves.png)

<details>
<summary><strong>Additional Preprocessing & Dimensionality Reduction Plots (Correlation Filtering & PCA)</strong></summary>

![Feature Correlation Filtering](Probabilistic%20Classification/outputs/corr_filter_breast_cancer.png)
![PCA Explained Variance Spectra](Probabilistic%20Classification/outputs/pca_variance_spectra.png)

</details>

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

```bash
pip install -r requirements.txt
```

Run the framework:

```bash
python main.py
```

Run tests:

```bash
python -m pytest -v
```
