"""Calibration, precision-recall trade-offs, probabilistic metrics, and CV variance."""

import numpy as np
import pandas as pd


def _align_probs(y_true, probs, classes=None):
    yt = np.asarray(y_true)
    p = np.asarray(probs, dtype=np.float64)
    cls_arr = np.unique(yt) if classes is None else np.asarray(list(classes))
    class_to_idx = {label: idx for idx, label in enumerate(cls_arr)}
    y_idx = np.array([class_to_idx[val] for val in yt], dtype=np.int64)

    row_sums = np.sum(p, axis=1, keepdims=True)
    p_norm = np.where(row_sums > 0.0, p / np.maximum(row_sums, 1e-300), 1.0 / p.shape[1])
    return y_idx, p_norm, cls_arr


def accuracy_score_mle(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def log_loss_mle(y_true, probs, classes=None, eps=1e-15):
    y_idx, p_norm, _ = _align_probs(y_true, probs, classes=classes)
    p_clip = np.clip(p_norm, eps, 1.0 - eps)
    p_clip = p_clip / np.sum(p_clip, axis=1, keepdims=True)
    true_probs = p_clip[np.arange(y_idx.shape[0]), y_idx]
    return float(-np.mean(np.log(true_probs)))


def brier_score_mle(y_true, probs, classes=None):
    y_idx, p_norm, cls_arr = _align_probs(y_true, probs, classes=classes)
    Y_onehot = np.eye(cls_arr.shape[0], dtype=np.float64)[y_idx]
    return float(np.mean(np.sum((p_norm - Y_onehot) ** 2, axis=1)))


def precision_recall_curve_mle(y_true_binary, y_score):
    y_bin = np.asarray(y_true_binary, dtype=np.int64)
    scores = np.asarray(y_score, dtype=np.float64)

    # Sort descending by predicted score so cumulative sums give TP/FP at each threshold.
    desc_idx = np.argsort(scores, kind="mergesort")[::-1]
    y_sorted = y_bin[desc_idx]
    scores_sorted = scores[desc_idx]

    distinct_idx = np.where(np.diff(scores_sorted))[0]
    thresh_idx = np.r_[distinct_idx, y_sorted.size - 1]

    tps = np.cumsum(y_sorted)[thresh_idx].astype(np.float64)
    fps = (1 + thresh_idx - tps).astype(np.float64)
    denom = tps + fps
    precision = np.where(denom > 0.0, tps / denom, 0.0)
    total_pos = float(np.sum(y_bin))
    recall = tps / total_pos if total_pos > 0.0 else np.zeros_like(tps)

    # Match sklearn's increasing-threshold ordering ending at (precision=1, recall=0).
    return (
        np.r_[precision[::-1], 1.0],
        np.r_[recall[::-1], 0.0],
        scores_sorted[thresh_idx][::-1],
    )


def average_precision_mle(y_true_binary, y_score):
    precision, recall, _ = precision_recall_curve_mle(y_true_binary, y_score)
    return float(-np.sum(np.diff(recall) * precision[:-1]))


def evaluate_precision_recall_tradeoffs(
    y_true,
    probs,
    classes=None,
    thresholds=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
):
    """Evaluate binary PR curves/threshold trade-offs or multiclass macro OvR AP."""
    y_idx, p_norm, cls_arr = _align_probs(y_true, probs, classes=classes)
    n_classes = cls_arr.shape[0]

    if n_classes == 2:
        y_bin = (y_idx == 1).astype(np.int64)
        p_pos = p_norm[:, 1]
        prec_c, rec_c, thr_c = precision_recall_curve_mle(y_bin, p_pos)
        ap = average_precision_mle(y_bin, p_pos)

        denom = prec_c[:-1] + rec_c[:-1]
        f1_c = np.where(denom > 0.0, 2.0 * prec_c[:-1] * rec_c[:-1] / denom, 0.0)
        best_idx = int(np.argmax(f1_c)) if f1_c.size > 0 else 0

        rows = []
        for thr in thresholds:
            y_hat = (p_pos >= thr).astype(np.int64)
            tp = int(np.sum((y_hat == 1) & (y_bin == 1)))
            fp = int(np.sum((y_hat == 1) & (y_bin == 0)))
            fn = int(np.sum((y_hat == 0) & (y_bin == 1)))
            prec = tp / float(tp + fp) if (tp + fp) > 0 else 1.0
            rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            rows.append(
                {
                    "threshold": float(thr),
                    "precision": prec,
                    "recall": rec,
                    "f1": f1,
                }
            )

        return {
            "is_binary": True,
            "average_precision": ap,
            "best_f1": float(f1_c[best_idx]) if f1_c.size > 0 else 0.0,
            "best_f1_threshold": float(thr_c[best_idx]) if thr_c.size > 0 else 0.5,
            "curve_precision": prec_c,
            "curve_recall": rec_c,
            "threshold_table": pd.DataFrame(rows),
        }

    ap_per_class = [
        average_precision_mle((y_idx == c).astype(np.int64), p_norm[:, c])
        for c in range(n_classes)
    ]
    return {"is_binary": False, "average_precision": float(np.mean(ap_per_class))}


def compute_confidence_calibration(y_true, probs, classes=None, n_bins=10):
    """Compute top-label Expected Calibration Error (ECE) and Max Calibration Error (MCE)."""
    y_idx, p_norm, _ = _align_probs(y_true, probs, classes=classes)
    confidences = np.max(p_norm, axis=1)
    correct = (np.argmax(p_norm, axis=1) == y_idx).astype(np.float64)
    n_samples = float(y_idx.shape[0])

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    for b in range(n_bins):
        low = bin_edges[b]
        high = bin_edges[b + 1]
        if b == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)

        count = int(np.sum(in_bin))
        if count > 0:
            gap = abs(float(np.mean(correct[in_bin])) - float(np.mean(confidences[in_bin])))
            ece += (count / n_samples) * gap
            mce = max(mce, gap)

    return {"ece": float(ece), "mce": float(mce)}


def compute_binary_calibration_curve(y_true_binary, p_pos, n_bins=10):
    yb = np.asarray(y_true_binary, dtype=np.float64)
    pp = np.asarray(p_pos, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    prob_pred = []
    prob_true = []
    for b in range(n_bins):
        if b == 0:
            in_bin = (pp >= edges[b]) & (pp <= edges[b + 1])
        else:
            in_bin = (pp > edges[b]) & (pp <= edges[b + 1])
        if np.any(in_bin):
            prob_pred.append(float(np.mean(pp[in_bin])))
            prob_true.append(float(np.mean(yb[in_bin])))

    return np.array(prob_pred, dtype=np.float64), np.array(prob_true, dtype=np.float64)


def stratified_kfold_indices(y, n_splits=5, random_state=42):
    y_arr = np.asarray(y)
    classes, y_idx = np.unique(y_arr, return_inverse=True)
    rng = np.random.default_rng(random_state)
    fold_ids = np.empty(y_arr.shape[0], dtype=np.int64)

    for c in range(classes.shape[0]):
        c_idx = rng.permutation(np.where(y_idx == c)[0])
        for pos, sample_idx in enumerate(c_idx):
            fold_ids[sample_idx] = pos % n_splits

    all_idx = np.arange(y_arr.shape[0], dtype=np.int64)
    splits = []
    for k in range(n_splits):
        splits.append((all_idx[fold_ids != k], all_idx[fold_ids == k]))
    return splits


def evaluate_cv_variance(
    X,
    y,
    pipeline_factory,
    estimator_factory,
    feature_names=None,
    n_splits=5,
    random_state=42,
):
    """Run leak-free stratified K-fold CV and return mean, std, and variance per metric."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y)

    fold_metrics = []
    for tr_idx, va_idx in stratified_kfold_indices(y_arr, n_splits=n_splits, random_state=random_state):
        # Fit preprocessing strictly inside each training fold to prevent leakage.
        pipe = pipeline_factory()
        X_tr = pipe.fit_transform(X_arr[tr_idx], y_arr[tr_idx], feature_names=feature_names)
        X_va = pipe.transform(X_arr[va_idx])

        clf = estimator_factory().fit(X_tr, y_arr[tr_idx])
        probs = clf.predict_proba(X_va)

        cal = compute_confidence_calibration(y_arr[va_idx], probs, classes=clf.classes_)
        pr = evaluate_precision_recall_tradeoffs(y_arr[va_idx], probs, classes=clf.classes_)
        fold_metrics.append(
            {
                "accuracy": accuracy_score_mle(y_arr[va_idx], clf.predict(X_va)),
                "log_loss": log_loss_mle(y_arr[va_idx], probs, classes=clf.classes_),
                "brier_score": brier_score_mle(y_arr[va_idx], probs, classes=clf.classes_),
                "ece": cal["ece"],
                "average_precision": pr["average_precision"],
            }
        )

    summary = {}
    for metric_name in fold_metrics[0]:
        vals = [row[metric_name] for row in fold_metrics]
        summary[metric_name] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)),
            "variance": float(np.var(vals, ddof=1)),
        }
    return summary
