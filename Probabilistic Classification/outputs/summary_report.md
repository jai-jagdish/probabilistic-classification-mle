# Probabilistic Classification & Maximum Likelihood Estimation Framework

## 1. scikit-learn Parity (<0.1% Tolerance)
- **Evaluations:** 18 configurations (3 datasets × 3 representations × 2 model families)
- **Parity Check:** All 18 configurations passed within `<0.1%` relative tolerance
- **Max Deviation:** `0.000000%` accuracy diff | `0.000104%` log-loss relative diff

| Dataset | Representation | Model Family | Scratch Acc | Sklearn Acc | Acc Diff (%) | Scratch LogLoss | Sklearn LogLoss | LogLoss Rel Diff (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| breast_cancer | standardized | GaussianNB | 0.9371 | 0.9371 | 0.000000% | 0.408756 | 0.408756 | 0.000000% |
| breast_cancer | standardized | L2LogisticRegression | 0.9860 | 0.9860 | 0.000000% | 0.067984 | 0.067984 | 0.000005% |
| breast_cancer | corr_filtered | GaussianNB | 0.8951 | 0.8951 | 0.000000% | 0.379572 | 0.379572 | 0.000000% |
| breast_cancer | corr_filtered | L2LogisticRegression | 0.9650 | 0.9650 | 0.000000% | 0.090509 | 0.090509 | 0.000012% |
| breast_cancer | corr_filtered_pca | GaussianNB | 0.9161 | 0.9161 | 0.000000% | 0.255643 | 0.255643 | 0.000000% |
| breast_cancer | corr_filtered_pca | L2LogisticRegression | 0.9510 | 0.9510 | 0.000000% | 0.113473 | 0.113473 | 0.000013% |
| wine | standardized | GaussianNB | 0.9778 | 0.9778 | 0.000000% | 0.023626 | 0.023626 | 0.000000% |
| wine | standardized | L2LogisticRegression | 1.0000 | 1.0000 | 0.000000% | 0.067051 | 0.067051 | 0.000003% |
| wine | corr_filtered | GaussianNB | 1.0000 | 1.0000 | 0.000000% | 0.006283 | 0.006283 | 0.000000% |
| wine | corr_filtered | L2LogisticRegression | 0.9778 | 0.9778 | 0.000000% | 0.074782 | 0.074782 | 0.000004% |
| wine | corr_filtered_pca | GaussianNB | 0.9778 | 0.9778 | 0.000000% | 0.059639 | 0.059639 | 0.000000% |
| wine | corr_filtered_pca | L2LogisticRegression | 0.9778 | 0.9778 | 0.000000% | 0.067335 | 0.067335 | 0.000005% |
| digits | standardized | GaussianNB | 0.7644 | 0.7644 | 0.000000% | 4.691731 | 4.691731 | 0.000000% |
| digits | standardized | L2LogisticRegression | 0.9778 | 0.9778 | 0.000000% | 0.104540 | 0.104540 | 0.000020% |
| digits | corr_filtered | GaussianNB | 0.7600 | 0.7600 | 0.000000% | 4.966736 | 4.966736 | 0.000000% |
| digits | corr_filtered | L2LogisticRegression | 0.9778 | 0.9778 | 0.000000% | 0.106616 | 0.106615 | 0.000051% |
| digits | corr_filtered_pca | GaussianNB | 0.9067 | 0.9067 | 0.000000% | 0.697390 | 0.697390 | 0.000000% |
| digits | corr_filtered_pca | L2LogisticRegression | 0.9600 | 0.9600 | 0.000000% | 0.139319 | 0.139319 | 0.000104% |

## 2. EDA, Correlation Filtering & PCA
| Dataset | Samples | Raw Features | High-Corr Pairs | After Filter | Cond # Before -> After | PCA PCs (95% EVR) |
|---|---:|---:|---:|---:|---:|---:|
| breast_cancer | 569 | 30 | 29 | 18 | 99828.1 -> 279.9 | 10 (0.956) |
| wine | 178 | 13 | 1 | 12 | 45.5 -> 23.2 | 10 (0.969) |
| digits | 1797 | 64 | 2 | 59 | 145.8 -> 105.9 | 39 (0.950) |

## 3. Calibration, PR-AUC & 5-Fold CV Variance (Scratch Models)
| Dataset | Representation | Model | CV Acc (Mean ± Std) | CV Acc Var | CV LogLoss (Mean ± Std) | Test ECE | Test PR-AUC |
|---|---|---|---:|---:|---:|---:|---:|
| breast_cancer | standardized | GaussianNaiveBayesMLE | 0.9368 ± 0.0274 | 0.000750 | 0.5817 ± 0.3024 | 0.0616 | 0.9929 |
| breast_cancer | standardized | L2LogisticRegressionMLE | 0.9736 ± 0.0064 | 0.000041 | 0.0856 ± 0.0193 | 0.0285 | 0.9986 |
| breast_cancer | corr_filtered | GaussianNaiveBayesMLE | 0.9315 ± 0.0200 | 0.000400 | 0.3903 ± 0.1464 | 0.0808 | 0.9860 |
| breast_cancer | corr_filtered | L2LogisticRegressionMLE | 0.9736 ± 0.0063 | 0.000039 | 0.0970 ± 0.0170 | 0.0376 | 0.9981 |
| breast_cancer | corr_filtered_pca | GaussianNaiveBayesMLE | 0.9033 ± 0.0427 | 0.001820 | 0.3078 ± 0.1224 | 0.0396 | 0.9854 |
| breast_cancer | corr_filtered_pca | L2LogisticRegressionMLE | 0.9648 ± 0.0125 | 0.000156 | 0.1035 ± 0.0138 | 0.0235 | 0.9958 |
| wine | standardized | GaussianNaiveBayesMLE | 0.9774 ± 0.0126 | 0.000160 | 0.0843 ± 0.0885 | 0.0172 | 1.0000 |
| wine | standardized | L2LogisticRegressionMLE | 0.9779 ± 0.0228 | 0.000518 | 0.0648 ± 0.0299 | 0.0567 | 1.0000 |
| wine | corr_filtered | GaussianNaiveBayesMLE | 0.9779 ± 0.0228 | 0.000518 | 0.0990 ± 0.1063 | 0.0060 | 1.0000 |
| wine | corr_filtered | L2LogisticRegressionMLE | 0.9779 ± 0.0228 | 0.000518 | 0.0704 ± 0.0347 | 0.0426 | 1.0000 |
| wine | corr_filtered_pca | GaussianNaiveBayesMLE | 0.9668 ± 0.0360 | 0.001294 | 0.0999 ± 0.0835 | 0.0185 | 0.9969 |
| wine | corr_filtered_pca | L2LogisticRegressionMLE | 0.9779 ± 0.0228 | 0.000518 | 0.0703 ± 0.0320 | 0.0561 | 1.0000 |
| digits | standardized | GaussianNaiveBayesMLE | 0.7831 ± 0.0211 | 0.000445 | 3.8768 ± 0.5046 | 0.2214 | 0.8433 |
| digits | standardized | L2LogisticRegressionMLE | 0.9750 ± 0.0074 | 0.000055 | 0.1051 ± 0.0154 | 0.0320 | 0.9936 |
| digits | corr_filtered | GaussianNaiveBayesMLE | 0.7686 ± 0.0249 | 0.000618 | 4.2243 ± 0.5294 | 0.2281 | 0.8380 |
| digits | corr_filtered | L2LogisticRegressionMLE | 0.9733 ± 0.0070 | 0.000049 | 0.1076 ± 0.0167 | 0.0288 | 0.9933 |
| digits | corr_filtered_pca | GaussianNaiveBayesMLE | 0.9048 ± 0.0150 | 0.000226 | 0.6624 ± 0.2060 | 0.0495 | 0.9496 |
| digits | corr_filtered_pca | L2LogisticRegressionMLE | 0.9628 ± 0.0086 | 0.000074 | 0.1241 ± 0.0194 | 0.0252 | 0.9870 |
