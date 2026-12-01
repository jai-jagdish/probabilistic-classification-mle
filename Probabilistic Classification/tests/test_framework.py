"""Unit and integration tests for MLE classifiers, preprocessing, evaluation, and parity."""

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler

from prob_mle.benchmarks import run_full_benchmark_suite
from prob_mle.classifiers import GaussianNaiveBayesMLE, L2LogisticRegressionMLE
from prob_mle.evaluation import (
    average_precision_mle,
    compute_confidence_calibration,
    evaluate_cv_variance,
    evaluate_precision_recall_tradeoffs,
    log_loss_mle,
    stratified_kfold_indices,
)
from prob_mle.preprocessing import (
    CorrelationFilter,
    PCATransformer,
    StandardScalerMLE,
    TabularPreprocessingPipeline,
    run_exploratory_analysis,
)


def test_gaussian_nb_closed_form_and_sklearn_parity():
    X_toy = np.array([[0.0, 1.0], [2.0, 3.0], [10.0, 11.0], [12.0, 13.0]])
    y_toy = np.array([0, 0, 1, 1])

    clf_toy = GaussianNaiveBayesMLE(var_smoothing=0.0).fit(X_toy, y_toy)
    np.testing.assert_allclose(clf_toy.theta_, [[1.0, 2.0], [11.0, 12.0]])
    np.testing.assert_allclose(clf_toy.var_, [[1.0, 1.0], [1.0, 1.0]])

    for loader in (load_breast_cancer, load_wine):
        X, y = loader(return_X_y=True)
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=42
        )
        sc = StandardScaler().fit(X_tr)
        X_tr_s = sc.transform(X_tr)
        X_te_s = sc.transform(X_te)

        scratch = GaussianNaiveBayesMLE().fit(X_tr_s, y_tr)
        baseline = GaussianNB().fit(X_tr_s, y_tr)
        np.testing.assert_allclose(
            scratch.predict_proba(X_te_s), baseline.predict_proba(X_te_s), atol=1e-12
        )
        assert abs(scratch.score(X_te_s, y_te) - baseline.score(X_te_s, y_te)) < 1e-12
        ll_sk = log_loss(y_te, baseline.predict_proba(X_te_s))
        assert abs(scratch.log_loss(X_te_s, y_te) - ll_sk) < 1e-12


@pytest.mark.parametrize("n_classes", [2, 3])
def test_l2_logreg_gradient_finite_difference(n_classes):
    rng = np.random.default_rng(7)
    X = rng.normal(size=(25, 5))
    y = np.arange(25) % n_classes

    clf = L2LogisticRegressionMLE(C=1.5)
    dim, value_and_grad = clf._build_objective(X, y, n_classes)
    theta = rng.normal(scale=0.3, size=dim)

    _, grad_analytic = value_and_grad(theta)
    eps = 1e-6
    grad_num = np.zeros_like(theta)
    for i in range(dim):
        step = np.zeros_like(theta)
        step[i] = eps
        f_plus, _ = value_and_grad(theta + step)
        f_minus, _ = value_and_grad(theta - step)
        grad_num[i] = (f_plus - f_minus) / (2.0 * eps)

    np.testing.assert_allclose(grad_analytic, grad_num, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("loader", [load_breast_cancer, load_wine])
def test_l2_logreg_matches_sklearn(loader):
    X, y = loader(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    sc = StandardScaler().fit(X_tr)
    X_tr_s = sc.transform(X_tr)
    X_te_s = sc.transform(X_te)

    scratch = L2LogisticRegressionMLE(C=1.0).fit(X_tr_s, y_tr)
    baseline = LogisticRegression(C=1.0, tol=1e-9, max_iter=5000).fit(X_tr_s, y_tr)

    assert scratch.converged_
    np.testing.assert_allclose(scratch.coef_, baseline.coef_, atol=1e-4)
    np.testing.assert_allclose(
        scratch.predict_proba(X_te_s), baseline.predict_proba(X_te_s), atol=1e-4
    )
    assert abs(scratch.score(X_te_s, y_te) - baseline.score(X_te_s, y_te)) < 0.001
    ll_sk = log_loss(y_te, baseline.predict_proba(X_te_s))
    assert abs(scratch.log_loss(X_te_s, y_te) - ll_sk) / ll_sk < 0.001


def test_eda_correlation_filter_and_pca():
    rng = np.random.default_rng(42)
    a = rng.normal(size=150)
    b = 2.0 * a + rng.normal(scale=0.01, size=150)
    c = rng.normal(size=150)
    const = np.full(150, 5.0)
    X_syn = np.column_stack([a, b, c, const])
    y_syn = (a > 0).astype(int)

    eda = run_exploratory_analysis(
        X_syn, y_syn, feature_names=["a", "b", "c", "const"], corr_threshold=0.90
    )
    assert eda.correlation_summary["n_constant_features"] == 1
    assert eda.correlation_summary["n_high_corr_pairs"] == 1

    cf = CorrelationFilter(threshold=0.90).fit(X_syn, feature_names=["a", "b", "c", "const"])
    assert cf.transform(X_syn).shape == (150, 2)

    X_bc, _ = load_breast_cancer(return_X_y=True)
    X_s = StandardScalerMLE().fit_transform(X_bc)
    pca_mle = PCATransformer(n_components=0.95).fit(X_s)
    pca_sk = PCA(n_components=0.95, svd_solver="full").fit(X_s)
    assert pca_mle.n_components_ == pca_sk.n_components_
    np.testing.assert_allclose(pca_mle.transform(X_s), pca_sk.transform(X_s), atol=1e-10)


def test_evaluation_cv_and_full_parity(tmp_path):
    rng = np.random.default_rng(10)
    y_bin = rng.integers(0, 2, size=200)
    p_pos = np.clip(0.2 + 0.6 * y_bin + rng.normal(scale=0.15, size=200), 0.01, 0.99)
    probs = np.column_stack([1.0 - p_pos, p_pos])

    assert abs(log_loss_mle(y_bin, probs, classes=[0, 1]) - log_loss(y_bin, probs)) < 1e-12
    assert abs(average_precision_mle(y_bin, p_pos) - average_precision_score(y_bin, p_pos)) < 1e-12
    assert 0.0 <= compute_confidence_calibration(y_bin, probs, classes=[0, 1])["ece"] <= 1.0
    assert evaluate_precision_recall_tradeoffs(y_bin, probs, classes=[0, 1])["is_binary"]

    splits = stratified_kfold_indices(y_bin, n_splits=5)
    assert len(splits) == 5
    cv = evaluate_cv_variance(
        rng.normal(size=(200, 6)),
        y_bin,
        pipeline_factory=lambda: TabularPreprocessingPipeline(mode="standardized"),
        estimator_factory=lambda: L2LogisticRegressionMLE(),
    )
    assert cv["accuracy"]["variance"] >= 0.0

    res = run_full_benchmark_suite(output_dir=tmp_path)
    ps = res["parity_summary"]
    assert ps["n_comparisons"] == 18
    assert ps["all_matched_within_0_1_pct"] is True
    assert ps["max_acc_abs_diff_pct"] < 0.1
    assert ps["max_log_loss_rel_diff_pct"] < 0.1
