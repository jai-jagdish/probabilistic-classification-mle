"""Matplotlib plotting helpers for EDA, PCA, calibration, precision-recall, and parity."""

import os
import tempfile
from pathlib import Path

# Use a writable temp config dir so Windows environments without ~/.matplotlib write access don't warn.
if "MPLCONFIGDIR" not in os.environ:
    _mpl_dir = Path(tempfile.gettempdir()) / "prob_mle_mplconfig"
    _mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(_mpl_dir)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_correlation_filtering(corr_before, corr_after, dataset_name, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=150)

    axes[0].imshow(corr_before.values, cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="auto")
    axes[0].set_title(
        f"{dataset_name}: Raw ({corr_before.shape[0]} features)",
        fontsize=11,
        fontweight="bold",
    )

    im1 = axes[1].imshow(corr_after.values, cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="auto")
    axes[1].set_title(
        f"{dataset_name}: Filtered ({corr_after.shape[0]} features)",
        fontsize=11,
        fontweight="bold",
    )

    fig.colorbar(im1, ax=axes.ravel().tolist(), fraction=0.025, pad=0.03, label="Pearson r")
    fig.suptitle("Feature Correlation Filtering (|r| >= 0.85)", fontsize=13, fontweight="bold")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_pca_spectra(pca_spectra, out_path):
    names = list(pca_spectra.keys())
    fig, axes = plt.subplots(1, len(names), figsize=(5.2 * len(names), 4.4), dpi=150)

    for ax, ds_name in zip(np.atleast_1d(axes).ravel(), names):
        info = pca_spectra[ds_name]
        evr = info["all_evr"]
        cum = info["all_cum_evr"]
        k_95 = info["n_components_95"]
        comps = np.arange(1, evr.shape[0] + 1)

        ax.bar(comps, evr, alpha=0.45, color="#4C72B0", label="Individual EVR")
        ax.plot(comps, cum, color="#C44E52", marker="o", markersize=3, linewidth=1.8, label="Cumulative EVR")
        ax.axhline(0.95, color="#55A868", linestyle="--", linewidth=1.2, label="95% Threshold")
        ax.axvline(k_95, color="#55A868", linestyle=":", linewidth=1.2)
        ax.set_title(f"{ds_name} ({k_95}/{evr.shape[0]} PCs)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Principal Component")
        ax.set_ylabel("Explained Variance Ratio")
        ax.set_ylim(0.0, 1.05)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="center right")

    fig.suptitle("PCA Explained Variance Spectra Across Tabular Benchmarks", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_calibration_reliability(binary_curves, ece_df, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0), dpi=150)
    axes[0].plot([0.0, 1.0], [0.0, 1.0], "k--", linewidth=1.2, alpha=0.7, label="Perfect Calibration")

    styles = {
        "GNB_MLE (standardized)": ("#DD8452", "o", "-"),
        "GNB_sklearn (standardized)": ("#8C564B", "x", "--"),
        "GNB_MLE (corr_filtered_pca)": ("#55A868", "s", "-."),
        "L2_LogReg_MLE (standardized)": ("#4C72B0", "^", "-"),
        "L2_LogReg_sklearn (standardized)": ("#1F4E78", "+", "--"),
    }
    for label, curve in binary_curves.items():
        color, marker, ls = styles[label]
        axes[0].plot(
            curve["x"],
            curve["y"],
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=1.8,
            label=f"{label} (ECE={curve['ece']:.3f})",
        )
    axes[0].set_title("breast_cancer: Reliability Diagram", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Mean Predicted Probability")
    axes[0].set_ylabel("Empirical Positive Fraction")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=7.5, loc="lower right")

    sub = ece_df[
        (ece_df["origin"] == "scratch")
        & (ece_df["representation"].isin(["standardized", "corr_filtered_pca"]))
    ]
    ds_names = ["breast_cancer", "wine", "digits"]
    x = np.arange(len(ds_names))
    bar_w = 0.25
    series = [
        ("GaussianNaiveBayesMLE", "standardized", "GNB (standardized)", "#DD8452"),
        ("GaussianNaiveBayesMLE", "corr_filtered_pca", "GNB (corr+PCA)", "#55A868"),
        ("L2LogisticRegressionMLE", "standardized", "L2-LogReg (standardized)", "#4C72B0"),
    ]
    for i, (mod, rep, lbl, col) in enumerate(series):
        mask = (sub["model"] == mod) & (sub["representation"] == rep)
        vals = sub[mask].set_index("dataset").loc[ds_names, "ece"].values
        axes[1].bar(x + (i - 1) * bar_w, vals, bar_w, label=lbl, color=col)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(ds_names)
    axes[1].set_ylabel("Expected Calibration Error (ECE)")
    axes[1].set_title("Confidence ECE Across Benchmarks", fontsize=11, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8)

    fig.suptitle("Model Calibration Diagnostics", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_precision_recall_tradeoffs(pr_curves, threshold_df, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0), dpi=150)

    r_grid = np.linspace(0.05, 1.0, 200)
    for f1_val in (0.5, 0.7, 0.9):
        valid = 2.0 * r_grid - f1_val > 0.0
        p_iso = (f1_val * r_grid[valid]) / (2.0 * r_grid[valid] - f1_val)
        mask = (p_iso >= 0.0) & (p_iso <= 1.02)
        axes[0].plot(
            r_grid[valid][mask], p_iso[mask], color="gray", linestyle=":", linewidth=0.9, alpha=0.55
        )

    for label, entry in pr_curves.items():
        axes[0].step(
            entry["recall"],
            entry["precision"],
            where="post",
            linewidth=1.8,
            label=f"{label} (AP={entry['ap']:.4f}, F1*={entry['best_f1']:.3f})",
        )
    axes[0].set_title("breast_cancer: Precision-Recall Curve", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_xlim(0.0, 1.02)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8, loc="lower left")

    for model_name, col in [
        ("GaussianNaiveBayesMLE", "#DD8452"),
        ("L2LogisticRegressionMLE", "#4C72B0"),
    ]:
        sub = threshold_df[threshold_df["model"] == model_name]
        axes[1].plot(
            sub["threshold"], sub["precision"], marker="o", linestyle="-", color=col,
            label=f"{model_name} Precision",
        )
        axes[1].plot(
            sub["threshold"], sub["recall"], marker="s", linestyle="--", color=col,
            label=f"{model_name} Recall",
        )
    axes[1].set_title("breast_cancer: Precision-Recall vs Threshold", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Decision Threshold")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.75, 1.02)
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)

    fig.suptitle("Precision-Recall Trade-offs Across Thresholds & Models", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_parity_and_cv_variance(parity_df, cv_df, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=150)

    grouped = parity_df.groupby(["dataset", "model_family"], as_index=False)[
        ["acc_abs_diff_pct", "log_loss_rel_diff_pct"]
    ].max()
    labels = [f"{r['dataset']}\n({r['model_family']})" for _, r in grouped.iterrows()]
    x = np.arange(len(labels))
    bar_w = 0.36

    axes[0].bar(
        x - bar_w / 2,
        np.maximum(grouped["acc_abs_diff_pct"].values, 1e-8),
        bar_w,
        label="Accuracy Diff (% pts, 0 floored)",
        color="#4C72B0",
    )
    axes[0].bar(
        x + bar_w / 2,
        np.maximum(grouped["log_loss_rel_diff_pct"].values, 1e-8),
        bar_w,
        label="Log-Loss Rel Diff (%, <1e-8 floored)",
        color="#DD8452",
    )
    axes[0].axhline(0.1, color="#C44E52", linestyle="--", linewidth=1.6, label="0.1% Target Threshold")
    axes[0].set_yscale("log")
    axes[0].set_ylim(1e-8, 1.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=24, ha="right", fontsize=8)
    axes[0].set_ylabel("Difference vs scikit-learn (%) [log scale]")
    axes[0].set_title("From-Scratch vs scikit-learn Parity (<0.1%)", fontsize=11, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)

    sub_cv = cv_df[cv_df["representation"] == "standardized"]
    ds_names = ["breast_cancer", "wine", "digits"]
    models = [
        "GaussianNaiveBayesMLE",
        "GaussianNB_sklearn",
        "L2LogisticRegressionMLE",
        "LogisticRegression_sklearn",
    ]
    colors = ["#4C72B0", "#8172B3", "#DD8452", "#55A868"]
    x2 = np.arange(len(ds_names))
    w2 = 0.19
    for idx, mod in enumerate(models):
        m_df = sub_cv[sub_cv["model"] == mod].set_index("dataset").loc[ds_names]
        axes[1].bar(
            x2 + (idx - 1.5) * w2,
            m_df["log_loss_mean"].values,
            w2,
            yerr=m_df["log_loss_std"].values,
            capsize=3,
            label=mod,
            color=colors[idx],
        )

    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(ds_names)
    axes[1].set_ylabel("5-Fold CV Log-Loss (Mean ± 1 Std)")
    axes[1].set_title("5-Fold Stratified CV Log-Loss & Variance", fontsize=11, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8)

    fig.suptitle("Benchmark Parity & Cross-Validation Variance Summary", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
