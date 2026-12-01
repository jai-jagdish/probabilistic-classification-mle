"""Exploratory statistics, feature scaling, correlation filtering, and SVD PCA."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from prob_mle.classifiers import _check_features


@dataclass
class EDAReport:
    dataset_summary: dict
    feature_stats: pd.DataFrame
    correlation_matrix: pd.DataFrame
    high_corr_pairs: pd.DataFrame
    correlation_summary: dict


def _pearson_corr_matrix(X):
    centered = X - np.mean(X, axis=0, keepdims=True)
    norms = np.sqrt(np.sum(centered ** 2, axis=0))
    n_features = X.shape[1]
    corr = np.zeros((n_features, n_features), dtype=np.float64)

    # Only normalize columns with non-zero variance so constant features stay well-defined.
    active = norms > 1e-12
    if np.any(active):
        normed = centered[:, active] / norms[active]
        corr[np.ix_(active, active)] = np.clip(normed.T @ normed, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def _anova_f(col, y_idx, n_classes):
    n_samples = col.shape[0]
    grand_mean = float(np.mean(col))
    ss_total = float(np.sum((col - grand_mean) ** 2))
    if ss_total <= 1e-24 or n_samples <= n_classes:
        return 0.0

    ss_between = 0.0
    ss_within = 0.0
    for c in range(n_classes):
        group = col[y_idx == c]
        if group.shape[0] == 0:
            continue
        group_mean = float(np.mean(group))
        ss_between += group.shape[0] * ((group_mean - grand_mean) ** 2)
        ss_within += float(np.sum((group - group_mean) ** 2))

    ms_between = ss_between / max(1, n_classes - 1)
    ms_within = ss_within / max(1, n_samples - n_classes)
    return float(ms_between / ms_within) if ms_within > 1e-24 else 0.0


def run_exploratory_analysis(X, y, feature_names=None, corr_threshold=0.85):
    """Compute per-feature summary stats, ANOVA F-scores, and collinearity diagnostics."""
    X_arr = _check_features(X)
    y_arr = np.asarray(y)
    n_samples, n_features = X_arr.shape

    if feature_names is not None:
        names = list(feature_names)
    else:
        names = [f"f_{j}" for j in range(n_features)]

    classes, y_idx = np.unique(y_arr, return_inverse=True)
    n_classes = classes.shape[0]
    counts = np.bincount(y_idx, minlength=n_classes)

    feature_rows = []
    for j in range(n_features):
        col = X_arr[:, j]
        mean = float(np.mean(col))
        std = float(np.std(col, ddof=0))
        q25, median, q75 = np.percentile(col, [25.0, 50.0, 75.0])
        m2 = float(np.mean((col - mean) ** 2))
        skew = float(np.mean((col - mean) ** 3) / (m2 ** 1.5)) if m2 > 1e-24 else 0.0
        feature_rows.append(
            {
                "feature": names[j],
                "mean": mean,
                "std": std,
                "median": float(median),
                "iqr": float(q75 - q25),
                "skewness": skew,
                "anova_f": _anova_f(col, y_idx, n_classes),
                "is_constant": std <= 1e-12,
            }
        )

    feature_stats = (
        pd.DataFrame(feature_rows)
        .sort_values("anova_f", ascending=False)
        .reset_index(drop=True)
    )
    corr_mat = _pearson_corr_matrix(X_arr)
    corr_df = pd.DataFrame(corr_mat, index=names, columns=names)

    pair_rows = []
    off_diag_abs = []
    for i in range(n_features):
        for j in range(i + 1, n_features):
            r_ij = float(corr_mat[i, j])
            abs_r = abs(r_ij)
            off_diag_abs.append(abs_r)
            if abs_r >= corr_threshold:
                pair_rows.append(
                    {
                        "feature_a": names[i],
                        "feature_b": names[j],
                        "pearson_r": r_ij,
                        "abs_r": abs_r,
                    }
                )

    if pair_rows:
        high_corr_df = (
            pd.DataFrame(pair_rows)
            .sort_values("abs_r", ascending=False)
            .reset_index(drop=True)
        )
    else:
        high_corr_df = pd.DataFrame(columns=["feature_a", "feature_b", "pearson_r", "abs_r"])

    active_mask = np.std(X_arr, axis=0, ddof=0) > 1e-12
    if np.sum(active_mask) > 1:
        active_corr = corr_mat[np.ix_(active_mask, active_mask)]
        eigvals = np.maximum(np.linalg.eigvalsh(active_corr), 1e-12)
        cond_number = float(np.max(eigvals) / np.min(eigvals))
    else:
        cond_number = 1.0

    return EDAReport(
        dataset_summary={
            "n_samples": int(n_samples),
            "n_features": int(n_features),
            "n_classes": int(n_classes),
            "class_imbalance_ratio": float(np.max(counts) / max(1, np.min(counts))),
            "top_feature": str(feature_stats.iloc[0]["feature"]),
            "top_anova_f": float(feature_stats.iloc[0]["anova_f"]),
        },
        feature_stats=feature_stats,
        correlation_matrix=corr_df,
        high_corr_pairs=high_corr_df,
        correlation_summary={
            "n_constant_features": int(np.sum(~active_mask)),
            "n_high_corr_pairs": len(pair_rows),
            "max_abs_off_diag_corr": float(max(off_diag_abs)) if off_diag_abs else 0.0,
            "correlation_condition_number": cond_number,
        },
    )


class StandardScalerMLE:
    """Standardize features to zero mean and unit variance using training statistics."""

    def fit(self, X, y=None):
        X_arr = _check_features(X)
        self.n_features_in_ = X_arr.shape[1]
        self.mean_ = np.mean(X_arr, axis=0)
        std = np.std(X_arr, axis=0, ddof=0)
        self.scale_ = np.where(std > 1e-12, std, 1.0)
        return self

    def transform(self, X):
        X_arr = _check_features(X, expected_cols=self.n_features_in_)
        return (X_arr - self.mean_) / self.scale_

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)


class CorrelationFilter:
    """Drop zero-variance features and prune collinear pairs with |r| >= threshold."""

    def __init__(self, threshold=0.85, drop_constant=True):
        if not (0.0 < threshold <= 1.0):
            raise ValueError("threshold must lie in (0, 1].")
        self.threshold = float(threshold)
        self.drop_constant = bool(drop_constant)

    def fit(self, X, y=None, feature_names=None):
        X_arr = _check_features(X)
        n_features = X_arr.shape[1]
        self.n_features_in_ = n_features
        names = list(feature_names) if feature_names is not None else [f"f_{j}" for j in range(n_features)]

        variances = np.var(X_arr, axis=0, ddof=0)
        self.corr_matrix_ = _pearson_corr_matrix(X_arr)
        abs_corr = np.abs(self.corr_matrix_)

        active = np.ones(n_features, dtype=bool)
        if self.drop_constant:
            active &= variances > 1e-12

        # Greedily remove whichever feature in the worst violating pair is more redundant overall.
        while np.sum(active) > 1:
            active_idx = np.where(active)[0]
            sub_corr = abs_corr[np.ix_(active_idx, active_idx)].copy()
            np.fill_diagonal(sub_corr, 0.0)
            i_loc, j_loc = divmod(int(np.argmax(sub_corr)), sub_corr.shape[1])
            if sub_corr[i_loc, j_loc] < self.threshold:
                break

            n_act = sub_corr.shape[0]
            mean_a = np.sum(sub_corr[i_loc, :]) / max(1, n_act - 1)
            mean_b = np.sum(sub_corr[j_loc, :]) / max(1, n_act - 1)
            idx_a = int(active_idx[i_loc])
            idx_b = int(active_idx[j_loc])
            drop_idx = idx_a if mean_a > mean_b else idx_b
            active[drop_idx] = False

        if not np.any(active):
            active[int(np.argmax(variances))] = True

        self.kept_indices_ = np.where(active)[0]
        self.selected_feature_names_ = [names[i] for i in self.kept_indices_]
        self.n_features_out_ = int(self.kept_indices_.shape[0])
        return self

    def transform(self, X):
        X_arr = _check_features(X, expected_cols=self.n_features_in_)
        return X_arr[:, self.kept_indices_]

    def fit_transform(self, X, y=None, feature_names=None):
        return self.fit(X, y=y, feature_names=feature_names).transform(X)


class PCATransformer:
    """Principal Component Analysis using centered SVD."""

    def __init__(self, n_components=0.95):
        self.n_components = n_components

    def fit(self, X, y=None):
        X_arr = _check_features(X)
        n_samples, n_features = X_arr.shape
        self.n_features_in_ = n_features
        self.mean_ = np.mean(X_arr, axis=0)

        _, singular_values, vt = np.linalg.svd(X_arr - self.mean_, full_matrices=False)

        # Match sklearn's deterministic SVD sign convention (largest loading positive).
        max_cols = np.argmax(np.abs(vt), axis=1)
        signs = np.sign(vt[np.arange(vt.shape[0]), max_cols])
        signs[signs == 0.0] = 1.0
        vt = vt * signs[:, np.newaxis]

        ev = (singular_values ** 2) / float(max(1, n_samples - 1))
        total_var = float(np.sum(ev))
        evr = ev / total_var if total_var > 1e-24 else np.zeros_like(ev)
        cum_evr = np.cumsum(evr)

        if self.n_components is None or (isinstance(self.n_components, float) and self.n_components >= 1.0):
            k = singular_values.shape[0]
        elif isinstance(self.n_components, float):
            k = int(np.searchsorted(cum_evr, self.n_components, side="left") + 1)
            k = min(max(k, 1), singular_values.shape[0])
        else:
            k = min(int(self.n_components), singular_values.shape[0])

        self.n_components_ = k
        self.components_ = vt[:k, :].copy()
        self.explained_variance_ratio_ = evr[:k].copy()
        self.cumulative_variance_ratio_ = cum_evr[:k].copy()
        self.all_explained_variance_ratio_ = evr.copy()
        self.all_cumulative_variance_ratio_ = cum_evr.copy()
        return self

    def transform(self, X):
        X_arr = _check_features(X, expected_cols=self.n_features_in_)
        return (X_arr - self.mean_) @ self.components_.T

    def fit_transform(self, X, y=None):
        return self.fit(X, y=y).transform(X)

    def inverse_transform(self, Z):
        Z_arr = _check_features(Z, expected_cols=self.n_components_)
        return (Z_arr @ self.components_) + self.mean_

    def reconstruction_mse(self, X):
        X_arr = _check_features(X, expected_cols=self.n_features_in_)
        reconstructed = self.inverse_transform(self.transform(X_arr))
        return float(np.mean((X_arr - reconstructed) ** 2))


class TabularPreprocessingPipeline:
    """Leak-free preprocessing pipeline ('standardized', 'corr_filtered', 'corr_filtered_pca')."""

    def __init__(self, mode="standardized", corr_threshold=0.85, pca_n_components=0.95):
        if mode not in {"standardized", "corr_filtered", "corr_filtered_pca"}:
            raise ValueError(f"Unsupported preprocessing mode {mode!r}.")
        self.mode = mode
        self.corr_threshold = float(corr_threshold)
        self.pca_n_components = pca_n_components

    def fit(self, X, y=None, feature_names=None):
        X_arr = _check_features(X)
        self.n_features_in_ = X_arr.shape[1]

        if self.mode == "standardized":
            self.active_mask_ = np.var(X_arr, axis=0, ddof=0) > 1e-12
            if not np.any(self.active_mask_):
                self.active_mask_[0] = True
            self.corr_filter_ = None
            X_step = X_arr[:, self.active_mask_]
        else:
            self.active_mask_ = None
            self.corr_filter_ = CorrelationFilter(threshold=self.corr_threshold)
            X_step = self.corr_filter_.fit_transform(X_arr, feature_names=feature_names)

        self.scaler_ = StandardScalerMLE().fit(X_step)
        X_scaled = self.scaler_.transform(X_step)

        if self.mode == "corr_filtered_pca":
            self.pca_ = PCATransformer(n_components=self.pca_n_components).fit(X_scaled)
        else:
            self.pca_ = None
        return self

    def transform(self, X):
        X_arr = _check_features(X, expected_cols=self.n_features_in_)
        if self.corr_filter_ is None:
            X_step = X_arr[:, self.active_mask_]
        else:
            X_step = self.corr_filter_.transform(X_arr)
        X_scaled = self.scaler_.transform(X_step)
        return self.pca_.transform(X_scaled) if self.pca_ is not None else X_scaled

    def fit_transform(self, X, y=None, feature_names=None):
        return self.fit(X, y=y, feature_names=feature_names).transform(X)
