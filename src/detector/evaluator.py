"""Leave-One-Out Cross-Validation Evaluator, Z-Score Calibrator, and 4-Stage Ablation Suite."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.detector.vector_pool import (
    DEFAULT_MAX_NEIGHBORS_PER_VIDEO,
    DynamicDualVectorPool,
    normalize_per_video_limit,
    topk_mean_from_sim_matrix,
)
from src.preprocessing.cleaner import (
    compute_ai_rhetoric_score,
    compute_punctuation_norm_score,
)


def _fast_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact binary ROC-AUC via Mann-Whitney U with average rank tie-handling (matches sklearn)."""
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    diff = np.concatenate(([True], s_sorted[1:] != s_sorted[:-1], [True]))
    idx = np.flatnonzero(diff)
    for i in range(len(idx) - 1):
        start, end = idx[i], idx[i + 1]
        ranks[order[start:end]] = 0.5 * (start + 1 + end)
    pos_rank_sum = float(np.sum(ranks[y == 1]))
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


@dataclass
class EvalMetrics:
    name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    fpr: float
    best_threshold: float
    tp: int
    fp: int
    tn: int
    fn: int


@dataclass
class CVPredictionItem:
    rpid: int
    bvid: str
    uname: str
    true_label: int
    pred_label: int
    is_error: bool
    error_type: str  # 'FP' (Human misjudged as AI), 'FN' (AI missed), or 'OK'
    final_score: float
    delta_struct: float
    delta_content: float
    s_rhetoric: float
    s_meta: float = 0.0
    s_sub_global: float = 0.0
    s_punct: float = 0.0
    clean_content: str = ""
    masked_content: str = ""


def compute_z_score_stats(
    raw_matrix: np.ndarray,
    feature_names: list[str],
) -> dict[str, dict[str, float]]:
    """Compute per-column mean and safe std (`>= 1e-6`) for runtime Z-score normalization."""
    stats: dict[str, dict[str, float]] = {}
    for idx, name in enumerate(feature_names):
        col = raw_matrix[:, idx] if len(raw_matrix) > 0 else np.zeros((1,), dtype=np.float32)
        mean_v = float(np.mean(col))
        std_v = max(1e-6, float(np.std(col)))
        stats[name] = {"mean": round(mean_v, 6), "std": round(std_v, 6)}
    return stats


def find_low_fpr_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    max_fpr: float = 0.015,
) -> tuple[float, dict[str, float | int]]:
    """Find classification threshold maximizing recall (tie-broken by F1) with FPR <= max_fpr."""
    y = np.asarray(y_true, dtype=np.int32)
    p = np.asarray(scores, dtype=np.float64)
    n_pos = max(1, int(np.sum(y == 1)))
    n_neg = max(1, int(np.sum(y == 0)))
    auc = _fast_roc_auc(y, p)

    unique_vals = np.unique(p)
    if len(unique_vals) > 250:
        grid = np.unique(np.concatenate([np.linspace(0.05, 0.98, 187), unique_vals]))
    else:
        grid = unique_vals

    best_under_fpr: tuple[float, float, dict[str, float | int]] | None = None
    best_fallback: tuple[float, float, dict[str, float | int]] | None = None

    for tau in grid:
        pred = (p >= tau).astype(np.int32)
        tp = int(np.sum((pred == 1) & (y == 1)))
        fp = int(np.sum((pred == 1) & (y == 0)))
        tn = int(np.sum((pred == 0) & (y == 0)))
        fn = int(np.sum((pred == 0) & (y == 1)))
        fpr = fp / n_neg
        tpr = tp / n_pos
        prec = tp / max(1, tp + fp)
        f1 = (2.0 * prec * tpr / max(1e-9, prec + tpr)) if (prec + tpr) > 0 else 0.0
        acc = (tp + tn) / max(1, len(y))
        m = {
            "roc_auc": round(auc, 4),
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(tpr, 4),
            "f1": round(f1, 4),
            "fpr": round(fpr, 4),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "n_samples": int(len(y)),
            "n_pos": int(np.sum(y == 1)),
            "n_neg": int(np.sum(y == 0)),
        }
        if fpr <= max_fpr:
            key = (tpr, f1, float(tau))
            if best_under_fpr is None or key > (best_under_fpr[1], float(best_under_fpr[2]["f1"]), best_under_fpr[0]):
                best_under_fpr = (float(tau), tpr, m)
        if best_fallback is None or (f1, -fpr) > (float(best_fallback[2]["f1"]), -float(best_fallback[2]["fpr"])):
            best_fallback = (float(tau), tpr, m)

    chosen = best_under_fpr or best_fallback
    assert chosen is not None
    return round(chosen[0], 4), chosen[2]


def calibrate_low_fpr_thresholds(
    y_true: np.ndarray,
    oof_probs: np.ndarray,
    target_fpr: float = 0.015,
    strict_fpr: float = 0.005,
) -> tuple[dict[str, float], dict[str, float | int]]:
    """Compute `(thresholds, metrics)` with `(tau_low, tau_opt, tau_strict)`."""
    tau_opt, opt_metrics = find_low_fpr_threshold(y_true, oof_probs, max_fpr=target_fpr)
    tau_strict_raw, _ = find_low_fpr_threshold(y_true, oof_probs, max_fpr=strict_fpr)
    tau_strict = round(min(0.99, max(tau_opt + 0.08, tau_strict_raw)), 4)
    tau_low = round(max(0.20, min(0.45, tau_opt - 0.15)), 4)
    return {"tau_low": tau_low, "tau_opt": tau_opt, "tau_strict": tau_strict}, opt_metrics


def fit_standardized_oof_logistic_regression(
    raw_matrix: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    n_splits: int = 5,
    c_reg: float = 0.8,
) -> tuple[Any, dict[str, dict[str, float]], np.ndarray]:
    """Run leak-free StratifiedKFold OOF LR and return `(full_clf, global_stats, oof_probs)`."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    min_class = min(int(np.sum(y == 1)), int(np.sum(y == 0)))
    k_folds = max(2, min(n_splits, min_class)) if min_class >= 2 else 2

    if min_class >= 2 and len(y) >= 4:
        skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=42)
        oof_probs = np.zeros(len(y), dtype=np.float64)
        for train_idx, val_idx in skf.split(raw_matrix, y):
            fold_stats = compute_z_score_stats(raw_matrix[train_idx], feature_names)
            x_tr = np.column_stack(
                [
                    (raw_matrix[train_idx, j] - fold_stats[n]["mean"]) / fold_stats[n]["std"]
                    for j, n in enumerate(feature_names)
                ]
            )
            x_va = np.column_stack(
                [
                    (raw_matrix[val_idx, j] - fold_stats[n]["mean"]) / fold_stats[n]["std"]
                    for j, n in enumerate(feature_names)
                ]
            )
            clf = LogisticRegression(C=c_reg, class_weight="balanced", max_iter=1000, random_state=42)
            clf.fit(x_tr, y[train_idx])
            oof_probs[val_idx] = clf.predict_proba(x_va)[:, 1]
    else:
        oof_probs = np.full(len(y), 0.5, dtype=np.float64)

    global_stats = compute_z_score_stats(raw_matrix, feature_names)
    x_all = np.column_stack(
        [
            (raw_matrix[:, j] - global_stats[n]["mean"]) / global_stats[n]["std"]
            for j, n in enumerate(feature_names)
        ]
    )
    final_clf = LogisticRegression(C=c_reg, class_weight="balanced", max_iter=1000, random_state=42)
    if len(np.unique(y)) >= 2:
        final_clf.fit(x_all, y)
    else:
        # Degenerate single-class safety fallback for synthetic smoke tests
        final_clf.classes_ = np.array([0, 1])
        final_clf.coef_ = np.zeros((1, len(feature_names)), dtype=np.float64)
        final_clf.intercept_ = np.array([0.0], dtype=np.float64)
    return final_clf, global_stats, oof_probs


class AblationEvaluator:
    """Evaluates the 4 ablation variants using Mean-Centered Dual-Pool k-NN and Z-Score Standardization."""

    def __init__(
        self,
        pool: DynamicDualVectorPool,
        top_k: int = 5,
        alpha: float = 0.85,
        max_neighbors_per_video: int | None = DEFAULT_MAX_NEIGHBORS_PER_VIDEO,
    ) -> None:
        self.pool = pool
        self.top_k = int(top_k)
        self.alpha = float(alpha)
        self.max_neighbors_per_video = normalize_per_video_limit(max_neighbors_per_video)
        self.last_cv_predictions: list[CVPredictionItem] = []

    def run_ablation_suite(self, update_pool_calibration: bool = True) -> list[EvalMetrics]:
        """Run all 4 ablation experiments on the pooled Positive & Negative samples."""
        n_pos = self.pool.pos_size
        n_neg = self.pool.neg_size
        if n_pos < 2 or n_neg < 2:
            raise ValueError(
                f"AI 样本和人类样本各自至少需要 2 条才能执行留一法交叉验证（当前 AI={n_pos}, 人类={n_neg}）。"
            )

        y_true = np.array([1] * n_pos + [0] * n_neg, dtype=np.int32)

        all_struct = np.vstack([self.pool.pos_struct, self.pool.neg_struct])
        all_content = np.vstack([self.pool.pos_content, self.pool.neg_content])
        all_meta = self.pool.pos_meta + self.pool.neg_meta

        # Mean-center vectors to reduce embedding anisotropy
        mean_s, mean_c = self.pool.get_whitening_means()
        ws_all = self.pool.apply_mean_centering(all_struct, mean_s)
        wc_all = self.pool.apply_mean_centering(all_content, mean_c)

        ws_pos, ws_neg = ws_all[:n_pos], ws_all[n_pos:]
        wc_pos, wc_neg = wc_all[:n_pos], wc_all[n_pos:]
        pos_bvids = [str(m.get("bvid", "") or "").strip() for m in self.pool.pos_meta]
        neg_bvids = [str(m.get("bvid", "") or "").strip() for m in self.pool.neg_meta]

        # 1. Baseline 1: Unmasked Content Embedding + Pos-Only k-NN
        b1_scores = self._compute_loo_knn_scores(
            query_vecs=wc_all,
            pos_pool_vecs=wc_pos,
            neg_pool_vecs=None,
            n_pos=n_pos,
            pos_bvids=pos_bvids,
        )

        # 2. Ablation 2: [N] Structural Masked Embedding + Pos-Only k-NN
        a2_scores = self._compute_loo_knn_scores(
            query_vecs=ws_all,
            pos_pool_vecs=ws_pos,
            neg_pool_vecs=None,
            n_pos=n_pos,
            pos_bvids=pos_bvids,
        )

        # 3. Ablation 3: [N] Structural Masked Embedding + Contrastive Dual-Pool k-NN
        a3_struct_scores = self._compute_loo_knn_scores(
            query_vecs=ws_all,
            pos_pool_vecs=ws_pos,
            neg_pool_vecs=ws_neg,
            n_pos=n_pos,
            pos_bvids=pos_bvids,
            neg_bvids=neg_bvids,
        )

        # Dual-view Content Contrastive k-NN
        a3_content_scores = self._compute_loo_knn_scores(
            query_vecs=wc_all,
            pos_pool_vecs=wc_pos,
            neg_pool_vecs=wc_neg,
            n_pos=n_pos,
            pos_bvids=pos_bvids,
            neg_bvids=neg_bvids,
        )

        # 4. Full Model: Z-Score Standardized Dual-View Contrastive k-NN + Rhetoric & Video Coupling
        best_weights, feat_stats, full_scores, raw_feats = self._optimize_full_model_weights(
            delta_struct=a3_struct_scores,
            delta_content=a3_content_scores,
            all_meta=all_meta,
            y_true=y_true,
        )

        results = [
            self._evaluate_scores("1. Baseline (未掩码向量 + 单正池 k-NN)", y_true, b1_scores),
            self._evaluate_scores("2. Ablation ([N] 骨架掩码 + 单正池 k-NN)", y_true, a2_scores),
            self._evaluate_scores(
                "3. Ablation ([N] 骨架掩码 + 双池对比 k-NN)", y_true, a3_struct_scores
            ),
            self._evaluate_scores(
                "4. Full Model (双视图对比 k-NN + 特征标准化)", y_true, full_scores
            ),
        ]

        full_metric = results[-1]
        strict_tau = self._find_strict_low_fpr_threshold(
            y_true, full_scores, max_fpr=0.025, fallback_tau=full_metric.best_threshold
        )

        self.last_cv_predictions = []
        for idx, m in enumerate(all_meta):
            t_lbl = int(y_true[idx])
            sc = float(full_scores[idx])
            p_lbl = 1 if sc >= full_metric.best_threshold else 0
            err = p_lbl != t_lbl
            err_type = "OK"
            if err:
                err_type = "FP (误判人类)" if t_lbl == 0 else "FN (漏判 AI)"

            self.last_cv_predictions.append(
                CVPredictionItem(
                    rpid=int(m.get("rpid", idx)),
                    bvid=str(m.get("bvid", "")),
                    uname=str(m.get("uname", "")),
                    true_label=t_lbl,
                    pred_label=p_lbl,
                    is_error=err,
                    error_type=err_type,
                    final_score=round(sc, 4),
                    delta_struct=round(float(a3_struct_scores[idx]), 4),
                    delta_content=round(float(a3_content_scores[idx]), 4),
                    s_rhetoric=round(float(raw_feats["s_rhetoric"][idx]), 4),
                    s_meta=round(float(raw_feats["s_meta"][idx]), 4),
                    s_sub_global=round(float(raw_feats["s_sub_global"][idx]), 4),
                    s_punct=round(float(raw_feats["s_punct"][idx]), 4),
                    clean_content=str(m.get("clean_content", "")),
                    masked_content=str(m.get("masked_content", "")),
                )
            )

        if update_pool_calibration:
            self.pool.calibrated_params = {
                "top_k": self.top_k,
                "max_neighbors_per_video": self.max_neighbors_per_video,
                "contrastive_alpha": self.alpha,
                "threshold": full_metric.best_threshold,
                "strict_threshold": strict_tau,
                "weights": best_weights,
                "feature_stats": feat_stats,
                "cv_accuracy": full_metric.accuracy,
                "cv_precision": full_metric.precision,
                "cv_recall": full_metric.recall,
                "cv_f1": full_metric.f1,
                "cv_roc_auc": full_metric.roc_auc,
                "cv_fpr": full_metric.fpr,
            }
            self.pool.save()

        return results

    def _compute_loo_knn_scores(
        self,
        query_vecs: np.ndarray,
        pos_pool_vecs: np.ndarray,
        neg_pool_vecs: np.ndarray | None,
        n_pos: int,
        pos_bvids: list[str] | None = None,
        neg_bvids: list[str] | None = None,
    ) -> np.ndarray:
        """Compute Leave-One-Out Top-K similarity (or contrastive margin) for every sample."""
        sim_pos_mat = query_vecs @ pos_pool_vecs.T
        np.fill_diagonal(sim_pos_mat[:n_pos, :n_pos], -2.0)

        k_pos = min(self.top_k, max(1, n_pos - 1))
        mean_pos, _ = topk_mean_from_sim_matrix(
            sim_pos_mat,
            k=k_pos,
            pool_bvids=pos_bvids,
            max_per_video=self.max_neighbors_per_video,
        )

        if neg_pool_vecs is None:
            return mean_pos.astype(np.float32)

        n_neg = len(neg_pool_vecs)
        sim_neg_mat = query_vecs @ neg_pool_vecs.T
        np.fill_diagonal(sim_neg_mat[n_pos : n_pos + n_neg, :n_neg], -2.0)

        k_neg = min(self.top_k, max(1, n_neg - 1))
        mean_neg, _ = topk_mean_from_sim_matrix(
            sim_neg_mat,
            k=k_neg,
            pool_bvids=neg_bvids,
            max_per_video=self.max_neighbors_per_video,
        )

        return (mean_pos - self.alpha * mean_neg).astype(np.float32)

    def _optimize_full_model_weights(
        self,
        delta_struct: np.ndarray,
        delta_content: np.ndarray,
        all_meta: list[dict[str, Any]],
        y_true: np.ndarray,
    ) -> tuple[dict[str, float], dict[str, dict[str, float]], np.ndarray, dict[str, np.ndarray]]:
        """Standardize each feature to Z-scores and grid-search optimal fusion weights."""
        s_meta = np.array(
            [float((m.get("features") or {}).get("s_meta", 0.0)) for m in all_meta],
            dtype=np.float32,
        )
        s_sub = np.array(
            [float((m.get("features") or {}).get("s_sub_global", 0.0)) for m in all_meta],
            dtype=np.float32,
        )
        s_punct = np.array(
            [
                float(
                    (m.get("features") or {}).get(
                        "s_punct",
                        compute_punctuation_norm_score(str(m.get("clean_content", ""))),
                    )
                )
                for m in all_meta
            ],
            dtype=np.float32,
        )
        s_rhetoric = np.array(
            [
                float(
                    (m.get("features") or {}).get(
                        "s_rhetoric",
                        compute_ai_rhetoric_score(str(m.get("clean_content", ""))),
                    )
                )
                for m in all_meta
            ],
            dtype=np.float32,
        )
        has_sub = np.array(
            [float((m.get("features") or {}).get("has_subtitle", 0.0)) > 0.5 for m in all_meta],
            dtype=bool,
        )

        raw_feats = {
            "delta_struct": delta_struct,
            "delta_content": delta_content,
            "s_rhetoric": s_rhetoric,
            "s_meta": s_meta,
            "s_sub_global": s_sub,
            "s_punct": s_punct,
        }

        feat_stats: dict[str, dict[str, float]] = {}
        z_feats: dict[str, np.ndarray] = {}
        for name, arr in raw_feats.items():
            mean_val = float(np.mean(arr))
            std_val = float(np.std(arr))
            if std_val < 1e-5:
                std_val = 1.0
            feat_stats[name] = {
                "mean": round(mean_val, 6),
                "std": round(std_val, 6),
            }
            z_feats[name] = (arr - mean_val) / std_val

        # Candidate weight tuples: (w_struct, w_content, w_rhetoric, w_meta, w_sub_global, w_punct)
        candidates = [
            (0.45, 0.30, 0.15, 0.03, 0.04, 0.03),
            (0.45, 0.30, 0.20, 0.00, 0.02, 0.03),
            (0.50, 0.25, 0.15, 0.03, 0.04, 0.03),
            (0.40, 0.35, 0.15, 0.02, 0.05, 0.03),
            (0.55, 0.25, 0.12, 0.03, 0.03, 0.02),
            (0.35, 0.35, 0.20, 0.02, 0.05, 0.03),
            (0.60, 0.20, 0.10, 0.04, 0.04, 0.02),
        ]

        best_obj = -999.0
        best_weights: dict[str, float] = {}
        best_scores = np.zeros(len(all_meta), dtype=np.float32)

        for w_s, w_c, w_r, w_m, w_sub, w_p in candidates:
            scores = np.where(
                has_sub,
                w_s * z_feats["delta_struct"]
                + w_c * z_feats["delta_content"]
                + w_r * z_feats["s_rhetoric"]
                + w_m * z_feats["s_meta"]
                + w_sub * z_feats["s_sub_global"]
                + w_p * z_feats["s_punct"],
                (w_s + 0.35 * w_sub) * z_feats["delta_struct"]
                + (w_c + 0.35 * w_sub) * z_feats["delta_content"]
                + w_r * z_feats["s_rhetoric"]
                + (w_m + 0.30 * w_sub) * z_feats["s_meta"]
                + w_p * z_feats["s_punct"],
            )
            auc = _fast_roc_auc(y_true, scores)
            metric = self._evaluate_scores("tmp", y_true, scores, precomputed_auc=auc)
            # Strongly reward F1 + ROC-AUC while penalizing False Positive Rate (FPR)
            obj = 0.55 * metric.f1 + 0.45 * auc - 0.35 * metric.fpr
            if obj > best_obj:
                best_obj = obj
                best_weights = {
                    "w_style": w_s,
                    "w_content": w_c,
                    "w_rhetoric": w_r,
                    "w_meta": w_m,
                    "w_sub_global": w_sub,
                    "w_punct": w_p,
                }
                best_scores = scores.astype(np.float32)

        return best_weights, feat_stats, best_scores, raw_feats

    @staticmethod
    def _find_strict_low_fpr_threshold(
        y_true: np.ndarray,
        scores: np.ndarray,
        max_fpr: float = 0.025,
        fallback_tau: float = 0.5,
    ) -> float:
        """Find the lowest threshold that keeps False Positive Rate <= `max_fpr`."""
        thresholds = np.unique(np.quantile(scores, np.linspace(0.10, 0.98, 89)))
        preds_mat = scores[:, None] >= thresholds[None, :]  # (N, T)
        pos_mask = (y_true == 1)[:, None]
        neg_mask = ~pos_mask

        tp_arr = np.sum(preds_mat & pos_mask, axis=0)
        fp_arr = np.sum(preds_mat & neg_mask, axis=0)
        n_pos = max(1, int(np.sum(pos_mask)))
        n_neg = max(1, int(np.sum(neg_mask)))

        fpr_arr = fp_arr / float(n_neg)
        rec_arr = tp_arr / float(n_pos)

        valid_idx = np.flatnonzero(fpr_arr <= max_fpr)
        if len(valid_idx) == 0:
            return round(fallback_tau, 4)
        best_i = valid_idx[int(np.argmax(rec_arr[valid_idx]))]
        return round(float(thresholds[best_i]) if rec_arr[best_i] > 0 else fallback_tau, 4)

    @staticmethod
    def _evaluate_scores(
        name: str,
        y_true: np.ndarray,
        scores: np.ndarray,
        precomputed_auc: float | None = None,
    ) -> EvalMetrics:
        """Vectorized threshold search maximizing F1 (with strong low-FPR preference)."""
        roc_auc = precomputed_auc if precomputed_auc is not None else _fast_roc_auc(y_true, scores)
        thresholds = np.unique(np.quantile(scores, np.linspace(0.05, 0.95, 91)))

        preds_mat = scores[:, None] >= thresholds[None, :]  # (N, T)
        pos_mask = (y_true == 1)[:, None]
        neg_mask = ~pos_mask

        tp_arr = np.sum(preds_mat & pos_mask, axis=0).astype(np.float64)
        fp_arr = np.sum(preds_mat & neg_mask, axis=0).astype(np.float64)
        fn_arr = np.sum((~preds_mat) & pos_mask, axis=0).astype(np.float64)
        n_neg = max(1.0, float(np.sum(neg_mask)))

        denom = 2.0 * tp_arr + fp_arr + fn_arr
        f1_arr = np.where(denom > 0, 2.0 * tp_arr / np.where(denom > 0, denom, 1.0), 0.0)
        fpr_arr = fp_arr / n_neg

        # Penalize FPR > 4% to protect normal human comments from false positives
        adjusted_obj = f1_arr - 0.35 * np.maximum(0.0, fpr_arr - 0.04)
        best_idx = int(np.argmax(adjusted_obj))
        best_tau = float(thresholds[best_idx])

        preds = (scores >= best_tau).astype(np.int32)
        tp = int(np.sum((preds == 1) & (y_true == 1)))
        fp = int(np.sum((preds == 1) & (y_true == 0)))
        tn = int(np.sum((preds == 0) & (y_true == 0)))
        fn = int(np.sum((preds == 0) & (y_true == 1)))

        n_total = max(1, len(y_true))
        acc = float((tp + tn) / n_total)
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        fpr = float(fp / max(1, (fp + tn)))

        return EvalMetrics(
            name=name,
            accuracy=round(acc, 4),
            precision=round(prec, 4),
            recall=round(rec, 4),
            f1=round(f1, 4),
            roc_auc=round(roc_auc, 4),
            fpr=round(fpr, 4),
            best_threshold=round(best_tau, 4),
            tp=tp,
            fp=fp,
            tn=tn,
            fn=fn,
        )
