"""From-scratch Gaussian Naive Bayes and L2 Logistic Regression classifiers (MLE)."""

import numpy as np


def _check_features(X, expected_cols=None):
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
        raise ValueError(f"Expected a non-empty 2D feature matrix, got shape {X_arr.shape}.")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("Input matrix X contains NaN or infinite values.")
    if expected_cols is not None and X_arr.shape[1] != expected_cols:
        raise ValueError(f"Expected {expected_cols} features, got {X_arr.shape[1]}.")
    return X_arr


def _logsumexp(arr, axis=1, keepdims=False):
    # Subtract row/column max before exp() to avoid overflow/underflow.
    peak = np.max(arr, axis=axis, keepdims=True)
    out = peak + np.log(np.sum(np.exp(arr - peak), axis=axis, keepdims=True))
    return out if keepdims else np.squeeze(out, axis=axis)


def _sigmoid(z):
    # Split positive and negative logits so exp() never overflows.
    probs = np.empty_like(z, dtype=np.float64)
    pos = z >= 0.0
    probs[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_z = np.exp(z[~pos])
    probs[~pos] = exp_z / (1.0 + exp_z)
    return probs


def _softmax_and_log_probs(logits):
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(shifted)
    row_sum = np.sum(exp_logits, axis=1, keepdims=True)
    return exp_logits / row_sum, shifted - np.log(row_sum)


def _wolfe_zoom(eval_step, lo, hi, f_lo, df_lo, f0, df0, c1, c2):
    # Bisection zoom from Nocedal & Wright (Algorithm 3.6) to bracket a Strong Wolfe step.
    for _ in range(20):
        mid = 0.5 * (lo + hi)
        if abs(hi - lo) <= 1e-14 * max(1.0, abs(lo), abs(hi)):
            return lo

        f_mid, df_mid = eval_step(mid)
        if (f_mid > f0 + c1 * mid * df0) or (f_mid >= f_lo):
            hi = mid
        else:
            if abs(df_mid) <= -c2 * df0:
                return mid
            if df_mid * (hi - lo) >= 0.0:
                hi = lo
            lo = mid
            f_lo = f_mid
            df_lo = df_mid
    return lo


def _strong_wolfe_search(value_and_grad, theta, f0, g0, direction, c1=1e-4, c2=0.9):
    """Line search satisfying Armijo decrease and Strong Wolfe curvature."""
    eval_cache = {}

    def eval_step(alpha):
        if alpha not in eval_cache:
            next_theta = theta + alpha * direction
            next_f, next_g = value_and_grad(next_theta)
            eval_cache[alpha] = (next_theta, next_f, next_g)
        _, next_f, next_g = eval_cache[alpha]
        return next_f, float(np.dot(next_g, direction))

    df0 = float(np.dot(g0, direction))
    if df0 >= 0.0:
        direction = -g0
        df0 = float(np.dot(g0, direction))

    prev_a = 0.0
    prev_f = f0
    prev_df = df0
    curr_a = 1.0
    chosen_a = 0.0

    for step_idx in range(1, 25):
        curr_f, curr_df = eval_step(curr_a)
        if not np.isfinite(curr_f):
            curr_a *= 0.25
            continue

        if (curr_f > f0 + c1 * curr_a * df0) or (step_idx > 1 and curr_f >= prev_f):
            chosen_a = _wolfe_zoom(eval_step, prev_a, curr_a, prev_f, prev_df, f0, df0, c1, c2)
            break
        if abs(curr_df) <= -c2 * df0:
            chosen_a = curr_a
            break
        if curr_df >= 0.0:
            chosen_a = _wolfe_zoom(eval_step, curr_a, prev_a, curr_f, curr_df, f0, df0, c1, c2)
            break

        prev_a = curr_a
        prev_f = curr_f
        prev_df = curr_df
        curr_a = min(2.0 * curr_a, 50.0)
    else:
        chosen_a = curr_a

    if chosen_a in eval_cache and eval_cache[chosen_a][1] <= f0 + 1e-15:
        next_theta, next_f, next_g = eval_cache[chosen_a]
        return chosen_a, next_theta, next_f, next_g

    # Fall back to simple Armijo backtracking if the bracket hits a numerical edge.
    alpha = 1.0
    while alpha >= 1e-14:
        cand_theta = theta + alpha * direction
        cand_f, cand_g = value_and_grad(cand_theta)
        if np.isfinite(cand_f) and cand_f <= f0 + c1 * alpha * df0:
            return alpha, cand_theta, cand_f, cand_g
        alpha *= 0.5

    return 0.0, theta, f0, g0


class _BaseProbabilisticClassifier:
    """Shared scoring and cross-entropy helpers for probabilistic classifiers."""

    def predict(self, X):
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]

    def log_loss(self, X, y):
        log_probs = self.predict_log_proba(X)
        label_to_idx = {label: idx for idx, label in enumerate(self.classes_)}
        y_idx = np.array([label_to_idx[val] for val in np.asarray(y)], dtype=np.int64)
        return float(-np.mean(log_probs[np.arange(y_idx.shape[0]), y_idx]))

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))


class GaussianNaiveBayesMLE(_BaseProbabilisticClassifier):
    """Gaussian Naive Bayes classifier with closed-form MLE parameter estimates."""

    def __init__(self, priors=None, var_smoothing=1e-9):
        if var_smoothing < 0:
            raise ValueError("var_smoothing must be non-negative.")
        self.priors = priors
        self.var_smoothing = float(var_smoothing)

    def fit(self, X, y):
        X_arr = _check_features(X)
        y_arr = np.asarray(y)
        if y_arr.ndim != 1 or y_arr.shape[0] != X_arr.shape[0]:
            raise ValueError("Target y must be 1D with the same length as X.")

        classes, y_idx = np.unique(y_arr, return_inverse=True)
        n_classes = classes.shape[0]
        if n_classes < 2:
            raise ValueError("Need at least 2 distinct classes to fit a classifier.")

        self.classes_ = classes
        self.n_features_in_ = X_arr.shape[1]
        self.class_count_ = np.bincount(y_idx, minlength=n_classes).astype(np.float64)

        if self.priors is not None:
            priors_arr = np.asarray(self.priors, dtype=np.float64)
            if priors_arr.shape != (n_classes,) or np.any(priors_arr < 0):
                raise ValueError("Invalid class priors.")
            self.class_prior_ = priors_arr / np.sum(priors_arr)
        else:
            self.class_prior_ = self.class_count_ / float(X_arr.shape[0])

        # MLE variance uses ddof=0; add sklearn-style smoothing relative to max feature variance.
        self.epsilon_ = self.var_smoothing * float(np.max(np.var(X_arr, axis=0, ddof=0)))
        theta = np.zeros((n_classes, self.n_features_in_), dtype=np.float64)
        var = np.zeros((n_classes, self.n_features_in_), dtype=np.float64)

        for c in range(n_classes):
            X_c = X_arr[y_idx == c]
            theta[c, :] = np.mean(X_c, axis=0)
            var[c, :] = np.var(X_c, axis=0, ddof=0) + self.epsilon_

        self.theta_ = theta
        self.var_ = np.maximum(var, 1e-300)
        return self

    def _joint_log_likelihood(self, X):
        if not hasattr(self, "theta_"):
            raise RuntimeError("Classifier must be fitted before calling predict.")

        jll = np.empty((X.shape[0], self.classes_.shape[0]), dtype=np.float64)
        for c in range(self.classes_.shape[0]):
            prior_term = np.log(max(float(self.class_prior_[c]), 1e-300))
            norm_const = -0.5 * np.sum(np.log(2.0 * np.pi * self.var_[c, :]))
            quad_term = -0.5 * np.sum(((X - self.theta_[c, :]) ** 2) / self.var_[c, :], axis=1)
            jll[:, c] = prior_term + norm_const + quad_term
        return jll

    def predict_log_proba(self, X):
        expected = getattr(self, "n_features_in_", None)
        X_arr = _check_features(X, expected_cols=expected)
        jll = self._joint_log_likelihood(X_arr)
        return jll - _logsumexp(jll, axis=1, keepdims=True)

    def predict_proba(self, X):
        probs = np.exp(self.predict_log_proba(X))
        return probs / np.sum(probs, axis=1, keepdims=True)

    def predict(self, X):
        expected = getattr(self, "n_features_in_", None)
        X_arr = _check_features(X, expected_cols=expected)
        return self.classes_[np.argmax(self._joint_log_likelihood(X_arr), axis=1)]


class L2LogisticRegressionMLE(_BaseProbabilisticClassifier):
    """Binary and multiclass L2-regularized Logistic Regression solved via L-BFGS."""

    def __init__(self, C=1.0, max_iter=1000, tol=1e-8, lbfgs_memory=10):
        if C <= 0:
            raise ValueError("C must be strictly positive.")
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.lbfgs_memory = int(lbfgs_memory)

    def _build_objective(self, X, y_idx, n_classes):
        n_features = X.shape[1]
        # Sum NLL over samples + 0.5/C * ||W||^2 matches scikit-learn's C scaling.
        reg = 0.0 if np.isinf(self.C) else (1.0 / self.C)

        if n_classes == 2:
            y_bin = (y_idx == 1).astype(np.float64)

            def obj_binary(theta):
                w = theta[:n_features]
                b = theta[n_features]
                logits = X @ w + b
                nll = float(np.sum(np.logaddexp(0.0, logits) - y_bin * logits))
                loss = nll + 0.5 * reg * float(np.dot(w, w))
                err = _sigmoid(logits) - y_bin
                grad_w = (X.T @ err) + reg * w
                grad_b = np.array([np.sum(err)], dtype=np.float64)
                return loss, np.concatenate([grad_w, grad_b])

            return n_features + 1, obj_binary

        Y_onehot = np.eye(n_classes, dtype=np.float64)[y_idx]
        w_size = n_classes * n_features

        def obj_multiclass(theta):
            W = theta[:w_size].reshape(n_classes, n_features)
            b = theta[w_size:]
            probs, log_probs = _softmax_and_log_probs(X @ W.T + b)
            nll = -float(np.sum(Y_onehot * log_probs))
            loss = nll + 0.5 * reg * float(np.sum(W * W))
            diff = probs - Y_onehot
            grad_W = (diff.T @ X) + reg * W
            grad_b = np.sum(diff, axis=0)
            return loss, np.concatenate([grad_W.ravel(), grad_b])

        return w_size + n_classes, obj_multiclass

    def fit(self, X, y):
        X_arr = _check_features(X)
        y_arr = np.asarray(y)
        if y_arr.ndim != 1 or y_arr.shape[0] != X_arr.shape[0]:
            raise ValueError("Target y must be 1D with the same length as X.")

        classes, y_idx = np.unique(y_arr, return_inverse=True)
        n_classes = classes.shape[0]
        if n_classes < 2:
            raise ValueError("Need at least 2 distinct classes to fit a classifier.")

        self.classes_ = classes
        self.n_features_in_ = X_arr.shape[1]
        dim, value_and_grad = self._build_objective(X_arr, y_idx, n_classes)

        theta = np.zeros(dim, dtype=np.float64)
        f, g = value_and_grad(theta)

        s_hist = []
        y_hist = []
        rho_hist = []
        self.converged_ = False
        self.n_iter_ = 0

        for it in range(1, self.max_iter + 1):
            if np.max(np.abs(g)) <= self.tol:
                self.converged_ = True
                break

            # Standard two-loop L-BFGS recursion for H_k * g_k.
            q = g.copy()
            m = len(s_hist)
            alphas = [0.0] * m
            for idx in range(m - 1, -1, -1):
                alphas[idx] = rho_hist[idx] * float(np.dot(s_hist[idx], q))
                q = q - alphas[idx] * y_hist[idx]

            if m > 0:
                yy = float(np.dot(y_hist[-1], y_hist[-1]))
                gamma = float(np.dot(s_hist[-1], y_hist[-1])) / yy if yy > 1e-20 else 1.0
                r = gamma * q
            else:
                r = q / max(1.0, float(np.linalg.norm(g)))

            for idx in range(m):
                beta = rho_hist[idx] * float(np.dot(y_hist[idx], r))
                r = r + s_hist[idx] * (alphas[idx] - beta)

            direction = -r
            if float(np.dot(direction, g)) >= 0.0:
                # Reset curvature memory if numerical drift breaks descent.
                s_hist.clear()
                y_hist.clear()
                rho_hist.clear()
                direction = -g

            alpha_step, next_theta, next_f, next_g = _strong_wolfe_search(
                value_and_grad, theta, f, g, direction
            )
            self.n_iter_ = it

            s = next_theta - theta
            y_vec = next_g - g
            sy = float(np.dot(s, y_vec))
            rel_change = abs(f - next_f) / max(abs(f), abs(next_f), 1.0)

            theta = next_theta
            f = next_f
            g = next_g

            if np.max(np.abs(g)) <= self.tol:
                self.converged_ = True
                break
            if alpha_step == 0.0 or (rel_change < 1e-15 and np.max(np.abs(g)) <= 1e-5):
                self.converged_ = bool(np.max(np.abs(g)) <= max(self.tol, 1e-5))
                break

            if sy > 1e-12 * float(np.linalg.norm(s)) * float(np.linalg.norm(y_vec)):
                s_hist.append(s)
                y_hist.append(y_vec)
                rho_hist.append(1.0 / sy)
                if len(s_hist) > self.lbfgs_memory:
                    s_hist.pop(0)
                    y_hist.pop(0)
                    rho_hist.pop(0)

        if n_classes == 2:
            self.coef_ = theta[: self.n_features_in_].reshape(1, self.n_features_in_)
            self.intercept_ = np.array([theta[self.n_features_in_]], dtype=np.float64)
        else:
            w_size = n_classes * self.n_features_in_
            self.coef_ = theta[:w_size].reshape(n_classes, self.n_features_in_)
            self.intercept_ = theta[w_size:].copy()

        return self

    def predict_log_proba(self, X):
        if not hasattr(self, "coef_"):
            raise RuntimeError("Classifier must be fitted before calling predict.")
        X_arr = _check_features(X, expected_cols=self.n_features_in_)
        if self.classes_.shape[0] == 2:
            z = X_arr @ self.coef_[0] + self.intercept_[0]
            return np.column_stack([-np.logaddexp(0.0, z), -np.logaddexp(0.0, -z)])
        _, log_probs = _softmax_and_log_probs(X_arr @ self.coef_.T + self.intercept_)
        return log_probs

    def predict_proba(self, X):
        if not hasattr(self, "coef_"):
            raise RuntimeError("Classifier must be fitted before calling predict.")
        X_arr = _check_features(X, expected_cols=self.n_features_in_)
        if self.classes_.shape[0] == 2:
            p1 = _sigmoid(X_arr @ self.coef_[0] + self.intercept_[0])
            return np.column_stack([1.0 - p1, p1])
        probs, _ = _softmax_and_log_probs(X_arr @ self.coef_.T + self.intercept_)
        return probs
