"""Multi-feature tabular benchmarks comparing from-scratch MLE classifiers to scikit-learn."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

from prob_mle.classifiers import GaussianNaiveBayesMLE, L2LogisticRegressionMLE
from prob_mle.evaluation import (
    accuracy_score_mle,
    brier_score_mle,
    compute_binary_calibration_curve,
    compute_confidence_calibration,
    evaluate_cv_variance,
    evaluate_precision_recall_tradeoffs,
    log_loss_mle,
)
from prob_mle.plots import (
    plot_calibration_reliability,
    plot_correlation_filtering,
    plot_parity_and_cv_variance,
    plot_pca_spectra,
    plot_precision_recall_tradeoffs,
)
from prob_mle.preprocessing import (
    CorrelationFilter,
    PCATransformer,
    StandardScalerMLE,
    TabularPreprocessingPipeline,
    run_exploratory_analysis,
)


def load_tabular_benchmarks():
    specs = [
        ("breast_cancer", load_breast_cancer),
        ("wine", load_wine),
        ("digits", load_digits),
    ]
    benchmarks = []
    for name, loader in specs:
        ds = loader()
        benchmarks.append(
            {
                "name": name,
                "X": np.asarray(ds.data, dtype=np.float64),
                "y": np.asarray(ds.target, dtype=np.int64),
                "feature_names": tuple(str(f) for f in ds.feature_names),
            }
        )
    return benchmarks


def _build_model_pairs(C):
    return [
        (
            "GaussianNB",
            "GaussianNaiveBayesMLE",
            "GaussianNB_sklearn",
            lambda: GaussianNaiveBayesMLE(var_smoothing=1e-9),
            lambda: GaussianNB(var_smoothing=1e-9),
        ),
        (
            "L2LogisticRegression",
            "L2LogisticRegressionMLE",
            "LogisticRegression_sklearn",
            lambda: L2LogisticRegressionMLE(C=C, tol=1e-8, max_iter=1000),
            lambda: LogisticRegression(C=C, tol=1e-9, max_iter=5000),
        ),
    ]


def run_full_benchmark_suite(
    output_dir="outputs",
    C=1.0,
    corr_threshold=0.85,
    pca_variance_threshold=0.95,
    n_splits=5,
    random_state=42,
):
    """Run EDA, correlation filtering, PCA, parity evaluation, calibration, PR, and 5-fold CV."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets = load_tabular_benchmarks()
    representations = ["standardized", "corr_filtered", "corr_filtered_pca"]
    model_pairs = _build_model_pairs(C)

    eda_pca_rows = []
    benchmark_rows = []
    parity_rows = []
    cv_rows = []
    pr_thresh_rows = []

    pca_spectra = {}
    bc_cal_curves = {}
    bc_pr_curves = {}

    for ds in datasets:
        X = ds["X"]
        y = ds["y"]
        feature_names = ds["feature_names"]
        name = ds["name"]

        report = run_exploratory_analysis(
            X, y, feature_names=feature_names, corr_threshold=corr_threshold
        )
        cf_full = CorrelationFilter(threshold=corr_threshold).fit(
            X, feature_names=feature_names
        )
        report_after = run_exploratory_analysis(
            cf_full.transform(X),
            y,
            feature_names=cf_full.selected_feature_names_,
            corr_threshold=corr_threshold,
        )
        if name == "breast_cancer":
            plot_correlation_filtering(
                report.correlation_matrix,
                report_after.correlation_matrix,
                name,
                out_dir / "corr_filter_breast_cancer.png",
            )

        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=random_state
        )

        # Measure PCA variance spectrum and reconstruction error on the training split.
        cf_tr = CorrelationFilter(threshold=corr_threshold).fit(
            X_tr, feature_names=feature_names
        )
        sc_tr = StandardScalerMLE().fit(cf_tr.transform(X_tr))
        X_tr_pca_in = sc_tr.transform(cf_tr.transform(X_tr))
        X_te_pca_in = sc_tr.transform(cf_tr.transform(X_te))
        pca_diag = PCATransformer(n_components=pca_variance_threshold).fit(X_tr_pca_in)

        pca_spectra[name] = {
            "all_evr": pca_diag.all_explained_variance_ratio_,
            "all_cum_evr": pca_diag.all_cumulative_variance_ratio_,
            "n_components_95": pca_diag.n_components_,
        }
        eda_pca_rows.append(
            {
                "dataset": name,
                **report.dataset_summary,
                **report.correlation_summary,
                "n_features_after_corr_filter": cf_full.n_features_out_,
                "condition_number_after_filter": report_after.correlation_summary[
                    "correlation_condition_number"
                ],
                "pca_components_95pct": pca_diag.n_components_,
                "pca_cumulative_evr": float(pca_diag.cumulative_variance_ratio_[-1]),
                "pca_test_recon_mse": pca_diag.reconstruction_mse(X_te_pca_in),
            }
        )

        for mode in representations:
            pipe = TabularPreprocessingPipeline(
                mode=mode,
                corr_threshold=corr_threshold,
                pca_n_components=pca_variance_threshold,
            ).fit(X_tr, y_tr, feature_names=feature_names)
            X_tr_p = pipe.transform(X_tr)
            X_te_p = pipe.transform(X_te)

            for family, sc_name, sk_name, sc_fac, sk_fac in model_pairs:
                eval_pair = {}
                candidates = [
                    ("scratch", sc_name, sc_fac),
                    ("sklearn", sk_name, sk_fac),
                ]
                for origin, m_name, factory in candidates:
                    clf = factory().fit(X_tr_p, y_tr)
                    probs = clf.predict_proba(X_te_p)
                    acc = accuracy_score_mle(y_te, clf.predict(X_te_p))
                    ll = log_loss_mle(y_te, probs, classes=clf.classes_)
                    brier = brier_score_mle(y_te, probs, classes=clf.classes_)
                    cal = compute_confidence_calibration(y_te, probs, classes=clf.classes_)
                    pr = evaluate_precision_recall_tradeoffs(y_te, probs, classes=clf.classes_)
                    eval_pair[origin] = {"acc": acc, "ll": ll, "probs": probs}

                    benchmark_rows.append(
                        {
                            "dataset": name,
                            "representation": mode,
                            "n_features_used": int(X_tr_p.shape[1]),
                            "model_family": family,
                            "origin": origin,
                            "model": m_name,
                            "test_accuracy": acc,
                            "test_log_loss": ll,
                            "test_brier_score": brier,
                            "ece": cal["ece"],
                            "mce": cal["mce"],
                            "average_precision": pr["average_precision"],
                        }
                    )

                    if name == "breast_cancer" and (
                        mode == "standardized"
                        or (mode == "corr_filtered_pca" and m_name == "GaussianNaiveBayesMLE")
                    ):
                        px, py = compute_binary_calibration_curve(y_te, probs[:, 1])
                        fam_tag = "GNB" if family == "GaussianNB" else "L2_LogReg"
                        orig_tag = "MLE" if origin == "scratch" else "sklearn"
                        lbl = f"{fam_tag}_{orig_tag} ({mode})"
                        bc_cal_curves[lbl] = {"x": px, "y": py, "ece": cal["ece"]}

                        if origin == "scratch":
                            bc_pr_curves[lbl] = {
                                "recall": pr["curve_recall"],
                                "precision": pr["curve_precision"],
                                "ap": pr["average_precision"],
                                "best_f1": pr["best_f1"],
                            }
                            if mode == "standardized":
                                for _, trow in pr["threshold_table"].iterrows():
                                    pr_thresh_rows.append({"model": m_name, **trow.to_dict()})

                    cv = evaluate_cv_variance(
                        X,
                        y,
                        pipeline_factory=lambda m=mode: TabularPreprocessingPipeline(
                            mode=m,
                            corr_threshold=corr_threshold,
                            pca_n_components=pca_variance_threshold,
                        ),
                        estimator_factory=factory,
                        feature_names=feature_names,
                        n_splits=n_splits,
                        random_state=random_state,
                    )
                    cv_row = {
                        "dataset": name,
                        "representation": mode,
                        "model_family": family,
                        "origin": origin,
                        "model": m_name,
                    }
                    for metric_name, stats in cv.items():
                        for stat_name, val in stats.items():
                            cv_row[f"{metric_name}_{stat_name}"] = val
                    cv_rows.append(cv_row)

                sc_r = eval_pair["scratch"]
                sk_r = eval_pair["sklearn"]
                acc_diff = abs(sc_r["acc"] - sk_r["acc"])
                ll_diff = abs(sc_r["ll"] - sk_r["ll"])
                ll_rel_pct = 100.0 * ll_diff / max(sk_r["ll"], 1e-12)
                parity_rows.append(
                    {
                        "dataset": name,
                        "representation": mode,
                        "model_family": family,
                        "scratch_accuracy": sc_r["acc"],
                        "sklearn_accuracy": sk_r["acc"],
                        "acc_abs_diff_pct": 100.0 * acc_diff,
                        "scratch_log_loss": sc_r["ll"],
                        "sklearn_log_loss": sk_r["ll"],
                        "log_loss_rel_diff_pct": ll_rel_pct,
                        "max_prob_abs_diff": float(np.max(np.abs(sc_r["probs"] - sk_r["probs"]))),
                        "matched_within_0_1_pct": bool(acc_diff < 0.001 and ll_rel_pct < 0.1),
                    }
                )

    eda_pca_df = pd.DataFrame(eda_pca_rows)
    benchmark_df = pd.DataFrame(benchmark_rows)
    parity_df = pd.DataFrame(parity_rows)
    cv_df = pd.DataFrame(cv_rows)
    pr_thresh_df = pd.DataFrame(pr_thresh_rows)

    eda_pca_df.to_csv(out_dir / "eda_pca_summary.csv", index=False)
    benchmark_df.to_csv(out_dir / "benchmark_results.csv", index=False)
    cv_df.to_csv(out_dir / "cv_variance.csv", index=False)

    parity_summary = {
        "n_comparisons": int(len(parity_df)),
        "all_matched_within_0_1_pct": bool(parity_df["matched_within_0_1_pct"].all()),
        "max_acc_abs_diff_pct": float(parity_df["acc_abs_diff_pct"].max()),
        "max_log_loss_rel_diff_pct": float(parity_df["log_loss_rel_diff_pct"].max()),
        "max_prob_abs_diff": float(parity_df["max_prob_abs_diff"].max()),
    }
    (out_dir / "benchmark_parity.json").write_text(
        json.dumps(parity_summary, indent=2), encoding="utf-8"
    )

    plot_pca_spectra(pca_spectra, out_dir / "pca_variance_spectra.png")
    plot_calibration_reliability(bc_cal_curves, benchmark_df, out_dir / "calibration_reliability.png")
    plot_precision_recall_tradeoffs(bc_pr_curves, pr_thresh_df, out_dir / "precision_recall_curves.png")
    plot_parity_and_cv_variance(parity_df, cv_df, out_dir / "parity_and_cv_variance.png")
    _write_summary_report(
        out_dir / "summary_report.md", eda_pca_df, parity_df, parity_summary, benchmark_df, cv_df
    )

    return {
        "eda_pca_summary": eda_pca_df,
        "benchmark_results": benchmark_df,
        "parity": parity_df,
        "parity_summary": parity_summary,
        "cv_variance": cv_df,
    }


def _write_summary_report(path, eda_pca_df, parity_df, parity_summary, benchmark_df, cv_df):
    lines = [
        "# Probabilistic Classification & Maximum Likelihood Estimation Framework",
        "",
        "## 1. scikit-learn Parity (<0.1% Target)",
        f"- Comparisons: **{parity_summary['n_comparisons']}** (3 datasets × 3 representations × 2 model families)",
        f"- All matched within `<0.1%`: **{parity_summary['all_matched_within_0_1_pct']}**",
        f"- Max accuracy diff: **{parity_summary['max_acc_abs_diff_pct']:.6f}%** | Max log-loss rel diff: **{parity_summary['max_log_loss_rel_diff_pct']:.6f}%**",
        "",
        "| Dataset | Representation | Model Family | Scratch Acc | Sklearn Acc | Acc Diff (%) | Scratch LogLoss | Sklearn LogLoss | LogLoss Rel Diff (%) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in parity_df.iterrows():
        lines.append(
            f"| {r['dataset']} | {r['representation']} | {r['model_family']} | {r['scratch_accuracy']:.4f} | "
            f"{r['sklearn_accuracy']:.4f} | {r['acc_abs_diff_pct']:.6f}% | {r['scratch_log_loss']:.6f} | "
            f"{r['sklearn_log_loss']:.6f} | {r['log_loss_rel_diff_pct']:.6f}% |"
        )

    lines.extend(
        [
            "",
            "## 2. EDA, Correlation Filtering & PCA",
            "| Dataset | Samples | Raw Features | High-Corr Pairs | After Filter | Cond # Before -> After | PCA PCs (95% EVR) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in eda_pca_df.iterrows():
        lines.append(
            f"| {r['dataset']} | {r['n_samples']} | {r['n_features']} | {r['n_high_corr_pairs']} | "
            f"{r['n_features_after_corr_filter']} | {r['correlation_condition_number']:.1f} -> "
            f"{r['condition_number_after_filter']:.1f} | {r['pca_components_95pct']} ({r['pca_cumulative_evr']:.3f}) |"
        )

    lines.extend(
        [
            "",
            "## 3. Calibration, PR-AUC & 5-Fold CV Variance (Scratch Models)",
            "| Dataset | Representation | Model | CV Acc (Mean ± Std) | CV Acc Var | CV LogLoss (Mean ± Std) | Test ECE | Test PR-AUC |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    merged = cv_df[cv_df["origin"] == "scratch"].merge(
        benchmark_df[benchmark_df["origin"] == "scratch"][
            ["dataset", "representation", "model", "ece", "average_precision"]
        ],
        on=["dataset", "representation", "model"],
    )
    for _, r in merged.iterrows():
        lines.append(
            f"| {r['dataset']} | {r['representation']} | {r['model']} | {r['accuracy_mean']:.4f} ± {r['accuracy_std']:.4f} | "
            f"{r['accuracy_variance']:.6f} | {r['log_loss_mean']:.4f} ± {r['log_loss_std']:.4f} | "
            f"{r['ece']:.4f} | {r['average_precision']:.4f} |"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
