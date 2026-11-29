"""Edge v1 core primitives: [NUM] atomization, char_atom TF-IDF, single-vector LinearSVC/LR,
and dual-sort K=30 co-page paraphrase clustering (`meta_lr | all_cluster`).

Designed for 1:1 numerical parity (< 1e-5 drift) with `userscript/bili-whale-filter.user.js`.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.svm import LinearSVC

from src.preprocessing.cleaner import (
    TextCleaner,
    compute_ai_rhetoric_score,
    compute_punctuation_norm_score,
)
from src.storage import CommentRecord, VideoRecord

SEED = 42

# Single-character PUA sentinels so [N]/[E]/[NUM] are never split by 2~4 char n-grams
CHAR_SENTINEL_N = "\uE000"
CHAR_SENTINEL_E = "\uE001"
CHAR_SENTINEL_NUM = "\uE002"

RE_ASCII_NUM = re.compile(r"\d+(?:[.,:/-]\d+)*(?:[万亿千百十余多%％]+)?")
RE_ZH_NUM_QUANT = re.compile(
    r"(?<![第每其这那某一千万])"
    r"(?:[二两三四五六七八九十百千万亿几]+[余多来]?\s*"
    r"(?:个半?|条|段|位|次|批|轮|种|家|名|句|篇|部|集|章|年|岁|个月|月|天|周|星期|礼拜|小时|分钟|秒钟?|倍|成|层|帧|步|波|回|场|款|套|件|张|份)"
    r"|一[余多来]?\s*(?:个月|年|天|周|星期|礼拜|小时|分钟|秒钟?|倍|半))"
)
RE_MULTI_WS = re.compile(r"\s+")
# Explicit ASCII alnum/underscore + CJK range matching JS /[A-Za-z0-9_\u4e00-\u9fff]/g
RE_CLUSTER_CHAR = re.compile(r"[A-Za-z0-9_\u4e00-\u9fff]")

SCALAR_FEATURES = ["s_rhetoric", "s_punct", "s_meta", "has_meta"]
SCALAR_DENOM = 2.0

# Phase 2 co-page clustering constants (locked to K=30, dual_pooled, all_cluster)
WINDOW_K = 30
MIN_POOL_TOTAL = 15
MIN_VALID_LONG = 5
MIN_COMMENT_LEN = 12
JACCARD_MAX_EXCLUDE = 0.70
JACCARD_BAND_MIN = 0.18
JACCARD_BAND_MAX = 0.65
CNT_SIM_THRESH = 0.62
HI_ANCHOR_P1 = 0.45
HI_SUM_SIM = 0.58
LIKE_INF_SIM = 0.55
LIKE_ADV_DECAY = 0.35
SHORT_PARA_MAX_LEN = 40
LOGIT_CLIP = 1e-4

CLUSTER_FEAT_NAMES = [
    "u_max_wc_f",
    "u_max_wc_band",
    "u_top2_wc_band",
    "u_max_dual_band",
    "u_cnt_para_band",
    "r_max_sim_x_p1",
    "r_band_sim_x_p1",
    "r_hi_anchor_sim",
    "r_hi_sum_p1",
    "g_like_inferior",
    "g_like_sup_band",
    "g_is_short_para",
]
META_LR_FEATURES = ["logit_p1", *CLUSTER_FEAT_NAMES]
META_C_GRID = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]


@dataclass(frozen=True)
class EdgeTierSpec:
    key: str
    model_family: str  # "linear_svc" | "logreg"
    C: float
    class_weight: str | dict[int, float]
    max_features: int | None
    wc_scale: float = 1.0
    ngram_scale: float = 2.5
    sw_mode: str = "sqrt_inv"
    min_comment_df: int = 2
    min_video_df: int | None = 3
    prune_mode: str = "video_df_boost"
    char_ngram_range: tuple[int, int] = (2, 4)
    use_num_mask: bool = True


EDGE_STANDARD_SPEC = EdgeTierSpec(
    key="standard",
    model_family="linear_svc",
    C=0.1,
    class_weight="balanced",
    max_features=None,
)

EDGE_COMPACT_1K_SPEC = EdgeTierSpec(
    key="compact_1k",
    model_family="logreg",
    C=0.25,
    class_weight={0: 3.0, 1: 1.0},
    max_features=1000,
)


def _identity(x: Any) -> Any:
    return x


def _round_list(arr: np.ndarray | list[float], ndigits: int = 6) -> list[float]:
    return [round(float(v), ndigits) for v in arr]


def sigmoid_clipped(x: np.ndarray | float) -> np.ndarray | float:
    if isinstance(x, np.ndarray):
        xc = np.clip(x, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-xc))
    xc_f = max(-30.0, min(30.0, float(x)))
    return 1.0 / (1.0 + math.exp(-xc_f))


def clip_logit(p: np.ndarray, eps: float = LOGIT_CLIP) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def apply_num_mask(masked_text: str) -> str:
    """Replace ASCII numbers/units and explicit Chinese numeric quantifiers with `[NUM]`."""
    if not masked_text:
        return ""
    s = RE_ASCII_NUM.sub("[NUM]", masked_text)
    return RE_ZH_NUM_QUANT.sub("[NUM]", s)


def preprocess_char_atom_num(masked_text: str, use_num: bool = True) -> str:
    """Normalize numbers to `[NUM]` and map `[N]`/`[E]`/`[NUM]` to single-char PUA sentinels."""
    s = apply_num_mask(masked_text) if use_num else (masked_text or "")
    s = (
        s.replace("[NUM]", CHAR_SENTINEL_NUM)
        .replace("[N]", CHAR_SENTINEL_N)
        .replace("[E]", CHAR_SENTINEL_E)
    )
    return RE_MULTI_WS.sub(" ", s).strip()


def compute_cluster_eff_len(clean_text: str) -> int:
    """Effective non-punctuation character count on repeat-collapsed cleaned text."""
    collapsed = TextCleaner.collapse_inline_repeats(clean_text or "")
    return TextCleaner.count_effective_chars(collapsed)


def extract_cluster_char_set(clean_text: str) -> set[str]:
    """Extract lowercase character set aligned 1:1 with JS `/[A-Za-z0-9_\\u4e00-\\u9fff]/g`."""
    collapsed = TextCleaner.collapse_inline_repeats(clean_text or "")
    return set(RE_CLUSTER_CHAR.findall(collapsed.lower()))


def l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    if len(mat) == 0:
        return mat.astype(np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return np.divide(
        mat,
        np.maximum(norms, 1e-12),
        out=np.zeros_like(mat, dtype=np.float32),
        where=norms > 1e-12,
    ).astype(np.float32)


def apply_mean_centering(mat: np.ndarray, mean_vec: np.ndarray) -> np.ndarray:
    if len(mat) == 0:
        return mat.astype(np.float32)
    return l2_normalize_rows(mat - mean_vec[None, :])


def compute_sample_weights(
    bvids: np.ndarray | list[str],
    y: np.ndarray,
    mode: str = "sqrt_inv",
) -> np.ndarray | None:
    """Compute per-(video, class) anti-skew sample weights normalized to mean 1.0."""
    if mode == "none":
        return None
    counts = Counter((str(b), int(lbl)) for b, lbl in zip(bvids, y, strict=True))
    w = np.ones(len(y), dtype=np.float64)
    for i, (b, lbl) in enumerate(zip(bvids, y, strict=True)):
        n_vc = float(counts[(str(b), int(lbl))])
        if mode == "sqrt_inv":
            w[i] = 1.0 / math.sqrt(max(1.0, n_vc))
        elif mode == "cap10":
            w[i] = min(10.0, n_vc) / max(1.0, n_vc)
        else:
            raise ValueError(f"Unsupported sample_weight_mode: {mode}")
    w *= float(len(w)) / max(1e-12, float(np.sum(w)))
    return w


def build_base_scalars(
    comments: list[CommentRecord],
    clean_texts: list[str],
    videos_by_bvid: dict[str, VideoRecord],
    s_meta: np.ndarray,
) -> np.ndarray:
    """Build 4-dim base scalar matrix `[s_rhetoric, s_punct, s_meta, has_meta]`."""
    n = len(comments)
    s_rhetoric = np.zeros(n, dtype=np.float32)
    s_punct = np.zeros(n, dtype=np.float32)
    s_meta_clipped = np.clip(np.asarray(s_meta, dtype=np.float32), -1.0, 1.0)
    has_meta = np.zeros(n, dtype=np.float32)

    for i, (c, ct) in enumerate(zip(comments, clean_texts, strict=True)):
        v = videos_by_bvid.get(c.bvid)
        v_title = v.title if v else ""
        s_rhetoric[i] = compute_ai_rhetoric_score(ct, c.raw_content, video_title=v_title)
        s_punct[i] = compute_punctuation_norm_score(ct)
        has_meta[i] = 1.0 if (v is not None and bool(v.title)) else 0.0

    return np.column_stack([s_rhetoric, s_punct, s_meta_clipped, has_meta]).astype(np.float32)


def fit_dense_stats_weighted(
    raw_struct: np.ndarray,
    raw_content: np.ndarray,
    scalars: np.ndarray,
    sw: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit weighted `(mean_s, mean_c, scalar_mean, scalar_std)` strictly on training data."""
    if sw is None:
        mean_s = np.mean(raw_struct, axis=0).astype(np.float32)
        mean_c = np.mean(raw_content, axis=0).astype(np.float32)
        mu = np.mean(scalars, axis=0).astype(np.float64)
        sd = np.maximum(1e-6, np.std(scalars, axis=0)).astype(np.float64)
    else:
        mean_s = np.average(raw_struct, axis=0, weights=sw).astype(np.float32)
        mean_c = np.average(raw_content, axis=0, weights=sw).astype(np.float32)
        mu = np.average(scalars, axis=0, weights=sw).astype(np.float64)
        var = np.average((scalars - mu) ** 2, axis=0, weights=sw)
        sd = np.maximum(1e-6, np.sqrt(var)).astype(np.float64)
    return mean_s, mean_c, mu, sd


def transform_dense_s1(
    raw_struct: np.ndarray,
    raw_content: np.ndarray,
    scalars: np.ndarray,
    mean_s: np.ndarray,
    mean_c: np.ndarray,
    scalar_mean: np.ndarray,
    scalar_std: np.ndarray,
    wc_scale: float = 1.0,
    scalar_denom: float = SCALAR_DENOM,
) -> np.ndarray:
    ws = apply_mean_centering(raw_struct, mean_s)
    wc = apply_mean_centering(raw_content, mean_c)
    zb = ((scalars.astype(np.float64) - scalar_mean) / scalar_std) / float(scalar_denom)
    return np.hstack([ws, float(wc_scale) * wc, zb]).astype(np.float64)


def fit_char_atom_tfidf(
    char_docs_tr: list[str],
    bvids_tr: np.ndarray,
    *,
    ngram_range: tuple[int, int] = (2, 4),
    min_comment_df: int = 2,
    min_video_df: int | None = 3,
    max_features: int | None = None,
    prune_mode: str = "video_df_boost",
) -> tuple[TfidfVectorizer, list[str], np.ndarray]:
    """Fit anti-skew `char_atom` TF-IDF vectorizer with sentinel-preserving `vocab`."""
    init_min_df = min_comment_df if min_video_df is None else 2
    cnt_vec = TfidfVectorizer(
        preprocessor=_identity,
        analyzer="char",
        lowercase=False,
        ngram_range=ngram_range,
        min_df=init_min_df,
        binary=True,
        use_idf=False,
        norm=None,
        dtype=np.float64,
    )
    try:
        x_bin = cnt_vec.fit_transform(char_docs_tr)
    except ValueError:
        # Tiny synthetic corpus fallback when no char n-gram appears in >=2 docs
        cnt_vec = TfidfVectorizer(
            preprocessor=_identity,
            analyzer="char",
            lowercase=False,
            ngram_range=ngram_range,
            min_df=1,
            binary=True,
            use_idf=False,
            norm=None,
            dtype=np.float64,
        )
        x_bin = cnt_vec.fit_transform(char_docs_tr)

    raw_names = cnt_vec.get_feature_names_out()
    comment_df = np.asarray(x_bin.sum(axis=0)).ravel()

    uniq_b, inv = np.unique(bvids_tr, return_inverse=True)
    b_mat = sp.csr_matrix(
        (np.ones(len(bvids_tr), dtype=np.float64), (inv, np.arange(len(bvids_tr)))),
        shape=(len(uniq_b), len(bvids_tr)),
    )
    video_df = np.asarray(((b_mat @ x_bin) > 0).sum(axis=0)).ravel()

    if min_video_df is not None:
        keep_mask = video_df >= float(min_video_df)
    else:
        keep_mask = comment_df >= float(min_comment_df)

    if not np.any(keep_mask):
        keep_mask = comment_df >= 2.0
    if not np.any(keep_mask):
        keep_mask = comment_df >= 1.0

    cand_idx = np.flatnonzero(keep_mask)

    if max_features is not None and len(cand_idx) > max_features:
        if prune_mode == "comment_df":
            scored_cdf = [
                (comment_df[j], video_df[j], str(raw_names[j]), int(j)) for j in cand_idx
            ]
            scored_cdf.sort(key=lambda t: (-t[0], -t[1], t[2]))
            cand_idx = np.array([t[3] for t in scored_cdf[:max_features]], dtype=np.int64)
        elif prune_mode == "video_df_boost":
            scored = []
            for j in cand_idx:
                tok_str = str(raw_names[j])
                has_atom = (CHAR_SENTINEL_N in tok_str) or (CHAR_SENTINEL_NUM in tok_str)
                boost = 1.5 if has_atom else 1.0
                scored.append((video_df[j] * boost, video_df[j], comment_df[j], tok_str, int(j)))
            scored.sort(key=lambda t: (-t[0], -t[1], -t[2], t[3]))
            cand_idx = np.array([t[4] for t in scored[:max_features]], dtype=np.int64)
        else:
            raise ValueError(f"Unsupported prune_mode: {prune_mode}")

    kept_terms = sorted(str(raw_names[j]) for j in cand_idx)
    tfidf = TfidfVectorizer(
        preprocessor=_identity,
        analyzer="char",
        lowercase=False,
        ngram_range=ngram_range,
        vocabulary=kept_terms,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float64,
    )
    tfidf.fit(char_docs_tr)
    return tfidf, kept_terms, tfidf.idf_.astype(np.float64)


def make_group_splits(
    y: np.ndarray,
    bvids: np.ndarray,
    n_splits: int = 5,
    seed: int = SEED,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build `StratifiedGroupKFold` splits, gracefully falling back for tiny synthetic DBs."""
    uniq_groups = np.unique(bvids)
    eff_k = min(int(n_splits), len(uniq_groups))
    if eff_k >= 2:
        sgkf = StratifiedGroupKFold(n_splits=eff_k, shuffle=True, random_state=seed)
        splits = list(sgkf.split(y, y, bvids))
        valid = all(
            len(tr) > 0 and len(va) > 0 and len(np.unique(y[tr])) >= 2 for tr, va in splits
        )
        if valid:
            return splits

    min_cls = min(int(np.sum(y == 1)), int(np.sum(y == 0)))
    skf_k = max(2, min(int(n_splits), min_cls))
    skf = StratifiedKFold(n_splits=skf_k, shuffle=True, random_state=seed)
    return list(skf.split(y, y))


def make_pass1_estimator(spec: EdgeTierSpec) -> Any:
    if spec.model_family == "linear_svc":
        return LinearSVC(
            C=spec.C,
            dual="auto",
            class_weight=spec.class_weight,
            max_iter=10000,
            random_state=SEED,
        )
    if spec.model_family == "logreg":
        return LogisticRegression(
            C=spec.C,
            solver="lbfgs",
            class_weight=spec.class_weight,
            max_iter=2000,
            random_state=SEED,
        )
    raise ValueError(f"Unsupported model_family: {spec.model_family}")


def fit_platt_sigmoid_1d(
    margins: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> tuple[float, float]:
    """Fit 1D Platt Sigmoid `p = sigmoid(A * d + B)` via near-unregularized LogisticRegression."""
    m = np.asarray(margins, dtype=np.float64).reshape(-1, 1)
    y_arr = np.asarray(y, dtype=np.int32)
    if len(np.unique(y_arr)) < 2 or float(np.std(m)) < 1e-12:
        return 1.0, 0.0
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000, random_state=SEED)
    lr.fit(m, y_arr, sample_weight=sample_weight)
    a = float(lr.coef_[0, 0])
    b = float(lr.intercept_[0])
    return a, b


def _fit_collapsed_calibrated_linear_svc(
    spec: EdgeTierSpec,
    x_tr: sp.csr_matrix,
    y_tr: np.ndarray,
    bvids_tr: np.ndarray,
    sw_tr: np.ndarray | None,
    n_folds: int,
) -> tuple[np.ndarray, float, float, float, CalibratedClassifierCV]:
    """Fit `CalibratedClassifierCV(LinearSVC, method='sigmoid')` and distill its K calibrated
    linear classifiers into ONE single hyperplane `(w_bar, b_bar)` + Platt `(platt_a, platt_b)`.

    1. Collapse the K fold LinearSVCs via equal-weight averaging `(w_bar, b_bar) = mean_k(w_k, b_k)`
       (zero JSON overhead, avoids noisy fold-slope reweighting).
    2. Project the ensemble probability distribution `p_ens = cal.predict_proba(x_tr)[:, 1]` onto
       the 1D Platt family `q(d) = sigmoid(A * d + B)` by minimizing strictly convex KL/cross-entropy:
           `L(A, B) = mean(logaddexp(0, A*d + B) - p_ens * (A*d + B))`
       This removes Jensen's concave upper-tail probability inflation when collapsing an ensemble
       into a single linear hyperplane, matching `CalibratedClassifierCV` across `[0, 1]`.
    """
    splits = make_group_splits(y_tr, bvids_tr, n_splits=n_folds, seed=SEED)
    cal = CalibratedClassifierCV(
        make_pass1_estimator(spec),
        method="sigmoid",
        cv=splits,
    )
    cal.fit(x_tr, y_tr, sample_weight=sw_tr)

    w_sum = np.zeros(x_tr.shape[1], dtype=np.float64)
    b_sum = 0.0
    alpha_sum = 0.0
    beta_sum = 0.0
    for cc in cal.calibrated_classifiers_:
        w_sum += cc.estimator.coef_[0].astype(np.float64)
        b_sum += float(cc.estimator.intercept_[0])
        alpha_sum += -float(cc.calibrators[0].a_)
        beta_sum += -float(cc.calibrators[0].b_)

    k = float(len(cal.calibrated_classifiers_))
    w_bar = w_sum / k
    b_bar = b_sum / k
    a0 = alpha_sum / k
    b0 = beta_sum / k

    d_bar = np.asarray(x_tr @ w_bar + b_bar, dtype=np.float64)
    if float(np.std(d_bar)) < 1e-12:
        return w_bar, b_bar, a0, b0, cal

    p_ens = np.clip(cal.predict_proba(x_tr)[:, 1].astype(np.float64), 1e-6, 1.0 - 1e-6)

    def _kl_loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        z = np.clip(params[0] * d_bar + params[1], -30.0, 30.0)
        q = 1.0 / (1.0 + np.exp(-z))
        loss = float(np.mean(np.logaddexp(0.0, z) - p_ens * z))
        diff = q - p_ens
        grad = np.array([float(np.mean(diff * d_bar)), float(np.mean(diff))], dtype=np.float64)
        return loss, grad

    res = minimize(_kl_loss_and_grad, np.array([a0, b0], dtype=np.float64), method="BFGS", jac=True)
    if res.success and np.all(np.isfinite(res.x)) and float(res.x[0]) > 0.0:
        return w_bar, b_bar, float(res.x[0]), float(res.x[1]), cal
    return w_bar, b_bar, a0, b0, cal


def compute_exact_threshold_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Exact ROC-AUC, PR-AUC, Recall@FPR<=2%, Recall@FPR<=0.5%, Recall@Prec>=95%, F1_opt."""
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))

    roc_auc = float(roc_auc_score(y, s)) if (n_pos > 0 and n_neg > 0) else 0.5
    pr_auc = float(average_precision_score(y, s)) if (n_pos > 0 and n_neg > 0) else 0.0

    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    tp_cum = np.cumsum(y_sorted == 1)
    fp_cum = np.cumsum(y_sorted == 0)
    distinct_end = np.r_[np.flatnonzero(s_sorted[:-1] != s_sorted[1:]), len(s_sorted) - 1]

    tps = tp_cum[distinct_end].astype(np.float64)
    fps = fp_cum[distinct_end].astype(np.float64)
    taus = s_sorted[distinct_end]

    tprs = tps / max(1, n_pos)
    fprs = fps / max(1, n_neg)
    precs = tps / np.maximum(1.0, tps + fps)
    accs = (tps + (n_neg - fps)) / max(1, n_pos + n_neg)
    denom = precs + tprs
    f1s = np.where(denom > 0, 2.0 * precs * tprs / np.maximum(denom, 1e-12), 0.0)

    def _pick_at_fpr(max_fpr: float) -> tuple[float, float, float, float]:
        valid = np.flatnonzero(fprs <= max_fpr + 1e-12)
        if len(valid) > 0:
            best_i = max(valid, key=lambda idx: (tprs[idx], precs[idx], taus[idx]))
            return (
                float(tprs[best_i]),
                float(precs[best_i]),
                float(fprs[best_i]),
                float(taus[best_i]),
            )
        return 0.0, 1.0, 0.0, float(min(0.99, float(np.max(s)) + 1e-6))

    rec_fpr2, prec_fpr2, fpr_fpr2, tau_fpr2 = _pick_at_fpr(0.02)
    rec_fpr05, _, _, tau_fpr05 = _pick_at_fpr(0.005)

    valid_prec = np.flatnonzero((precs >= 0.95 - 1e-12) & (tps >= 1))
    if len(valid_prec) > 0:
        best_j = max(valid_prec, key=lambda idx: (tprs[idx], precs[idx], -fprs[idx]))
        rec_p95 = float(tprs[best_j])
        prec_p95 = float(precs[best_j])
        fpr_p95 = float(fprs[best_j])
        tau_p95 = float(taus[best_j])
    else:
        rec_p95, prec_p95, fpr_p95, tau_p95 = 0.0, 0.0, 0.0, float(min(0.99, float(np.max(s)) + 1e-6))

    best_f1_idx = int(np.argmax(f1s))
    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "rec_fpr2": rec_fpr2,
        "prec_at_fpr2": prec_fpr2,
        "fpr_at_fpr2": fpr_fpr2,
        "tau_fpr2": tau_fpr2,
        "rec_fpr05": rec_fpr05,
        "tau_fpr05": tau_fpr05,
        "rec_p95": rec_p95,
        "prec_at_p95": prec_p95,
        "fpr_at_p95": fpr_p95,
        "tau_p95": tau_p95,
        "f1_opt": float(f1s[best_f1_idx]),
        "acc_at_f1_opt": float(accs[best_f1_idx]),
        "prec_at_f1_opt": float(precs[best_f1_idx]),
        "rec_at_f1_opt": float(tprs[best_f1_idx]),
        "fpr_at_f1_opt": float(fprs[best_f1_idx]),
        "tau_f1_opt": float(taus[best_f1_idx]),
    }


def calibrate_v1_thresholds(y_true: np.ndarray, oof_probs: np.ndarray) -> tuple[dict[str, float], dict[str, float]]:
    """Calibrate `(tau_low, tau_opt, tau_strict)` on OOF probabilities (`tau_opt = tau@FPR<=2%`)."""
    metrics = compute_exact_threshold_metrics(y_true, oof_probs)
    tau_opt = round(max(0.05, min(0.98, float(metrics["tau_fpr2"]))), 4)
    tau_strict_raw = float(metrics["tau_fpr05"])
    tau_strict = round(min(0.99, max(0.85, tau_opt + 0.05, tau_strict_raw)), 4)
    tau_low = round(max(0.20, min(0.35, tau_opt - 0.15)), 4)
    thresholds = {
        "tau_low": tau_low,
        "tau_opt": tau_opt,
        "tau_strict": tau_strict,
    }
    return thresholds, metrics


def eval_threshold_at_tau(y_true: np.ndarray, scores: np.ndarray, tau: float) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pred = (s >= tau).astype(np.int32)
    tp = int(np.sum((y == 1) & (pred == 1)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "recall": tp / max(1, n_pos),
        "fpr": fp / max(1, n_neg),
        "precision": tp / max(1, tp + fp),
    }


def build_window_partitions(n: int, window_k: int | None = WINDOW_K) -> list[tuple[int, int]]:
    """Split a video's ordered comments `[0..n)` into disjoint browser windows `[start, end)`."""
    if window_k is None or n <= window_k:
        return [(0, n)]
    parts: list[tuple[int, int]] = []
    start = 0
    while start < n:
        end = min(n, start + window_k)
        parts.append((start, end))
        start = end
    return parts


def compute_pool_cluster_features(
    pool_by_bvid: dict[str, list[CommentRecord]],
    pool_rpid_to_pos: dict[int, int],
    wc_cen_pool: np.ndarray,
    ws_cen_pool: np.ndarray,
    char_sets_pool: list[set[str]],
    eff_lens_pool: np.ndarray,
    likes_pool: np.ndarray,
    p1_pool: np.ndarray,
    target_comments: list[CommentRecord],
    window_k: int | None = WINDOW_K,
) -> np.ndarray:
    """Compute the 12-dim `all_cluster` feature matrix for `target_comments` under `window_k`."""
    n_t = len(target_comments)
    out = np.zeros((n_t, len(CLUSTER_FEAT_NAMES)), dtype=np.float32)
    target_rpid_to_idx = {c.rpid: i for i, c in enumerate(target_comments)}

    for clist in pool_by_bvid.values():
        n_v = len(clist)
        if n_v < MIN_POOL_TOTAL:
            continue
        pos_list = np.array([pool_rpid_to_pos[c.rpid] for c in clist], dtype=np.int32)
        target_slots = [target_rpid_to_idx.get(c.rpid, -1) for c in clist]
        if all(s < 0 for s in target_slots):
            continue

        for w_s, w_e in build_window_partitions(n_v, window_k):
            if (w_e - w_s) < MIN_POOL_TOTAL:
                continue
            g_idx = pos_list[w_s:w_e]
            w_lens = eff_lens_pool[g_idx]
            valid_local = np.flatnonzero(w_lens >= MIN_COMMENT_LEN)
            if len(valid_local) < MIN_VALID_LONG:
                continue

            vg_idx = g_idx[valid_local]
            vwc = wc_cen_pool[vg_idx]
            vws = ws_cen_pool[vg_idx]
            sim_wc = vwc @ vwc.T
            sim_ws = vws @ vws.T
            vp1 = p1_pool[vg_idx]
            vlikes = likes_pool[vg_idx]
            vlens = w_lens[valid_local]
            vcsets = [char_sets_pool[int(gi)] for gi in vg_idx]

            m_valid = len(vg_idx)
            for a_i in range(m_valid):
                local_in_vid = w_s + int(valid_local[a_i])
                t_slot = target_slots[local_in_vid]
                if t_slot < 0:
                    continue

                sa = vcsets[a_i]
                max_wc_f = 0.0
                max_wc_band = 0.0
                band_sims: list[float] = []
                max_dual_band = 0.0
                cnt_para_band = 0
                r_max_f = 0.0
                r_max_band = 0.0
                r_hi_anchor = 0.0
                r_hi_sum = 0.0
                best_para_like = -1.0
                best_para_sim = 0.0

                for b_j in range(m_valid):
                    if b_j == a_i:
                        continue
                    sb = vcsets[b_j]
                    union_n = len(sa | sb)
                    cj = len(sa & sb) / union_n if union_n > 0 else 0.0
                    if cj >= JACCARD_MAX_EXCLUDE:
                        continue

                    sw_val = float(sim_wc[a_i, b_j])
                    ss_val = float(sim_ws[a_i, b_j])
                    pj = float(vp1[b_j])

                    if sw_val > max_wc_f:
                        max_wc_f = sw_val
                    rp_f = max(0.0, sw_val) * pj
                    if rp_f > r_max_f:
                        r_max_f = rp_f
                    if sw_val >= HI_SUM_SIM:
                        r_hi_sum += pj

                    if JACCARD_BAND_MIN <= cj <= JACCARD_BAND_MAX:
                        if sw_val > max_wc_band:
                            max_wc_band = sw_val
                            best_para_like = float(vlikes[b_j])
                            best_para_sim = sw_val
                        band_sims.append(sw_val)
                        du = 0.5 * (sw_val + ss_val)
                        if du > max_dual_band:
                            max_dual_band = du
                        if sw_val >= CNT_SIM_THRESH:
                            cnt_para_band += 1
                        if rp_f > r_max_band:
                            r_max_band = rp_f
                        if pj >= HI_ANCHOR_P1 and sw_val > r_hi_anchor:
                            r_hi_anchor = sw_val

                band_sims.sort(reverse=True)
                if len(band_sims) >= 2:
                    top2_wc_band = 0.5 * (band_sims[0] + band_sims[1])
                elif band_sims:
                    top2_wc_band = band_sims[0]
                else:
                    top2_wc_band = 0.0

                like_i = float(vlikes[a_i])
                if best_para_like >= 0.0 and best_para_sim >= LIKE_INF_SIM:
                    g_like_inf = max(0.0, math.log1p(best_para_like) - math.log1p(like_i))
                else:
                    g_like_inf = 0.0

                if best_para_like >= 0.0:
                    like_adv = max(0.0, math.log1p(like_i) - math.log1p(best_para_like))
                    g_like_sup = max(0.0, max_wc_band) * math.exp(-LIKE_ADV_DECAY * like_adv)
                else:
                    g_like_sup = 0.0

                g_short = max(0.0, max_wc_band) if int(vlens[a_i]) <= SHORT_PARA_MAX_LEN else 0.0

                out[t_slot, 0] = max(0.0, max_wc_f)
                out[t_slot, 1] = max(0.0, max_wc_band)
                out[t_slot, 2] = max(0.0, top2_wc_band)
                out[t_slot, 3] = max(0.0, max_dual_band)
                out[t_slot, 4] = math.log1p(cnt_para_band)
                out[t_slot, 5] = r_max_f
                out[t_slot, 6] = r_max_band
                out[t_slot, 7] = max(0.0, r_hi_anchor)
                out[t_slot, 8] = math.log1p(r_hi_sum)
                out[t_slot, 9] = g_like_inf
                out[t_slot, 10] = g_like_sup
                out[t_slot, 11] = g_short

    return out


def _fit_pass1_single_and_predict(
    spec: EdgeTierSpec,
    rs_tr: np.ndarray,
    rc_tr: np.ndarray,
    sc_tr: np.ndarray,
    ch_tr: list[str],
    y_tr: np.ndarray,
    bvids_tr: np.ndarray,
    rs_ev: np.ndarray,
    rc_ev: np.ndarray,
    sc_ev: np.ndarray,
    ch_ev: list[str],
    *,
    return_margins: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit Pass-1 model on `(tr)` and score `(ev)`; returns `(scores, mean_s, mean_c)`.

    For `linear_svc`:
      - if `return_margins=True`, returns raw `decision_function` margins.
      - if `return_margins=False`, returns calibrated probabilities via single-model inner-OOF Platt.
    For `logreg`: always returns probabilities.
    """
    sw_tr = compute_sample_weights(bvids_tr, y_tr, spec.sw_mode)
    mean_s, mean_c, sc_mu, sc_sd = fit_dense_stats_weighted(rs_tr, rc_tr, sc_tr, sw_tr)
    xd_tr = transform_dense_s1(rs_tr, rc_tr, sc_tr, mean_s, mean_c, sc_mu, sc_sd, spec.wc_scale)
    xd_ev = transform_dense_s1(rs_ev, rc_ev, sc_ev, mean_s, mean_c, sc_mu, sc_sd, spec.wc_scale)

    tfidf, _, _ = fit_char_atom_tfidf(
        ch_tr,
        bvids_tr,
        ngram_range=spec.char_ngram_range,
        min_comment_df=spec.min_comment_df,
        min_video_df=spec.min_video_df,
        max_features=spec.max_features,
        prune_mode=spec.prune_mode,
    )
    xs_tr = tfidf.transform(ch_tr)
    xs_ev = tfidf.transform(ch_ev)

    x_tr = sp.hstack([sp.csr_matrix(xd_tr), xs_tr * spec.ngram_scale], format="csr")
    x_ev = sp.hstack([sp.csr_matrix(xd_ev), xs_ev * spec.ngram_scale], format="csr")

    if spec.model_family == "logreg":
        clf = make_pass1_estimator(spec)
        clf.fit(x_tr, y_tr, sample_weight=sw_tr)
        return clf.predict_proba(x_ev)[:, 1].astype(np.float64), mean_s, mean_c

    w_eff, b_eff, pa, pb, _ = _fit_collapsed_calibrated_linear_svc(
        spec, x_tr, y_tr, bvids_tr, sw_tr, n_folds=3
    )
    dec_ev = np.asarray(x_ev @ w_eff + b_eff, dtype=np.float64)
    if return_margins:
        return dec_ev, mean_s, mean_c

    probs = np.asarray(sigmoid_clipped(pa * dec_ev + pb), dtype=np.float64)
    return probs, mean_s, mean_c


def train_edge_v1_tier(
    spec: EdgeTierSpec,
    *,
    tr_comments: list[CommentRecord],
    rs_tr: np.ndarray,
    rc_tr: np.ndarray,
    sc_tr: np.ndarray,
    ch_tr: list[str],
    y_tr: np.ndarray,
    bvids_tr: np.ndarray,
    pool_comments: list[CommentRecord],
    pool_like_by_bvid: dict[str, list[CommentRecord]],
    pool_time_by_bvid: dict[str, list[CommentRecord]],
    rs_pool: np.ndarray,
    rc_pool: np.ndarray,
    rc_col_pool: np.ndarray,
    sc_pool: np.ndarray,
    ch_pool: list[str],
    csets_pool: list[set[str]],
    elens_pool: np.ndarray,
    likes_pool: np.ndarray,
    check_calcv_fidelity: bool = True,
) -> dict[str, Any]:
    """Train a complete v1 tier (Pass-1 single vector + Pass-2 dual_pooled K=30 Meta-LR)."""
    dim = int(rs_tr.shape[1])
    n_tr = len(y_tr)
    pool_rpid_to_pos = {c.rpid: i for i, c in enumerate(pool_comments)}
    outer_splits = make_group_splits(y_tr, bvids_tr, n_splits=5, seed=SEED)

    # ------------------------------------------------------------------
    # 1. Pass-1 5-fold leak-free OOF + inner 3-fold pool `p1` (for Pass-2)
    # ------------------------------------------------------------------
    oof_p1_tr = np.zeros(n_tr, dtype=np.float64)
    oof_p1_calcv = np.zeros(n_tr, dtype=np.float64)
    p1_pool_oof = np.zeros(len(pool_comments), dtype=np.float64)

    fold_p1_pool: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    fold_p1_tr_eval: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    for fid, (ti, vi) in enumerate(outer_splits):
        va_bvids = set(bvids_tr[vi].tolist())
        va_pool_idx = [i for i, c in enumerate(pool_comments) if c.bvid in va_bvids]
        if not va_pool_idx:
            # Fallback if synthetic pool lacked va videos
            va_pool_idx = []

        # Outer-fold raw margin & calibrated p1 for validation pool + validation labeled rows
        if spec.model_family == "linear_svc":
            # Build outer-fold feature matrices once to compute both raw margin & optional CalCV check
            sw_f = compute_sample_weights(bvids_tr[ti], y_tr[ti], spec.sw_mode)
            ms_f, mc_f, smu_f, ssd_f = fit_dense_stats_weighted(rs_tr[ti], rc_tr[ti], sc_tr[ti], sw_f)
            xd_ti = transform_dense_s1(rs_tr[ti], rc_tr[ti], sc_tr[ti], ms_f, mc_f, smu_f, ssd_f, spec.wc_scale)
            xd_vi = transform_dense_s1(rs_tr[vi], rc_tr[vi], sc_tr[vi], ms_f, mc_f, smu_f, ssd_f, spec.wc_scale)
            tfidf_f, _, _ = fit_char_atom_tfidf(
                [ch_tr[i] for i in ti],
                bvids_tr[ti],
                ngram_range=spec.char_ngram_range,
                min_comment_df=spec.min_comment_df,
                min_video_df=spec.min_video_df,
                max_features=spec.max_features,
                prune_mode=spec.prune_mode,
            )
            xs_ti = tfidf_f.transform([ch_tr[i] for i in ti])
            xs_vi = tfidf_f.transform([ch_tr[i] for i in vi])
            x_ti = sp.hstack([sp.csr_matrix(xd_ti), xs_ti * spec.ngram_scale], format="csr")
            x_vi = sp.hstack([sp.csr_matrix(xd_vi), xs_vi * spec.ngram_scale], format="csr")

            w_eff_f, b_eff_f, pa_f, pb_f, cal_f = _fit_collapsed_calibrated_linear_svc(
                spec, x_ti, y_tr[ti], bvids_tr[ti], sw_f, n_folds=3
            )
            dec_vi = np.asarray(x_vi @ w_eff_f + b_eff_f, dtype=np.float64)
            p1_vi = np.asarray(sigmoid_clipped(pa_f * dec_vi + pb_f), dtype=np.float64)
            oof_p1_tr[vi] = p1_vi

            if check_calcv_fidelity:
                oof_p1_calcv[vi] = cal_f.predict_proba(x_vi)[:, 1]
            else:
                oof_p1_calcv[vi] = p1_vi

            p1_pf = np.zeros(len(pool_comments), dtype=np.float64)
            if va_pool_idx:
                xd_vp = transform_dense_s1(
                    rs_pool[va_pool_idx],
                    rc_pool[va_pool_idx],
                    sc_pool[va_pool_idx],
                    ms_f,
                    mc_f,
                    smu_f,
                    ssd_f,
                    spec.wc_scale,
                )
                xs_vp = tfidf_f.transform([ch_pool[i] for i in va_pool_idx])
                x_vp = sp.hstack([sp.csr_matrix(xd_vp), xs_vp * spec.ngram_scale], format="csr")
                dec_vp = np.asarray(x_vp @ w_eff_f + b_eff_f, dtype=np.float64)
                p1_vp = np.asarray(sigmoid_clipped(pa_f * dec_vp + pb_f), dtype=np.float64)
                p1_pf[va_pool_idx] = p1_vp
                p1_pool_oof[va_pool_idx] = p1_vp
        else:
            p1_vi, ms_f, mc_f = _fit_pass1_single_and_predict(
                spec,
                rs_tr[ti],
                rc_tr[ti],
                sc_tr[ti],
                [ch_tr[i] for i in ti],
                y_tr[ti],
                bvids_tr[ti],
                rs_tr[vi],
                rc_tr[vi],
                sc_tr[vi],
                [ch_tr[i] for i in vi],
                return_margins=False,
            )
            oof_p1_tr[vi] = p1_vi
            oof_p1_calcv[vi] = p1_vi
            p1_pf = np.zeros(len(pool_comments), dtype=np.float64)
            if va_pool_idx:
                p1_vp, _, _ = _fit_pass1_single_and_predict(
                    spec,
                    rs_tr[ti],
                    rc_tr[ti],
                    sc_tr[ti],
                    [ch_tr[i] for i in ti],
                    y_tr[ti],
                    bvids_tr[ti],
                    rs_pool[va_pool_idx],
                    rc_pool[va_pool_idx],
                    sc_pool[va_pool_idx],
                    [ch_pool[i] for i in va_pool_idx],
                    return_margins=False,
                )
                p1_pf[va_pool_idx] = p1_vp
                p1_pool_oof[va_pool_idx] = p1_vp

        # Inner 3-fold leak-free `p1` for ALL comments in `ti` videos (for Phase 2 training fold)
        va_rpid_set = {tr_comments[i].rpid for i in vi}
        inner_splits_p2 = make_group_splits(y_tr[ti], bvids_tr[ti], n_splits=3, seed=SEED)
        for itr, iva in inner_splits_p2:
            g_tr, g_va = ti[itr], ti[iva]
            in_va_bvids = set(bvids_tr[g_va].tolist())
            in_va_p_idx = [
                i
                for i, c in enumerate(pool_comments)
                if c.bvid in in_va_bvids and c.rpid not in va_rpid_set
            ]
            if not in_va_p_idx:
                continue
            p1_in, _, _ = _fit_pass1_single_and_predict(
                spec,
                rs_tr[g_tr],
                rc_tr[g_tr],
                sc_tr[g_tr],
                [ch_tr[i] for i in g_tr],
                y_tr[g_tr],
                bvids_tr[g_tr],
                rs_pool[in_va_p_idx],
                rc_pool[in_va_p_idx],
                sc_pool[in_va_p_idx],
                [ch_pool[i] for i in in_va_p_idx],
                return_margins=False,
            )
            p1_pf[in_va_p_idx] = p1_in

        # Ensure validation target rows always keep exact outer-fold p1
        for i_val in vi:
            p_pos = pool_rpid_to_pos.get(tr_comments[i_val].rpid)
            if p_pos is not None:
                p1_pf[p_pos] = oof_p1_tr[i_val]
                p1_pool_oof[p_pos] = oof_p1_tr[i_val]

        fold_p1_pool[fid] = (p1_pf, ms_f, mc_f)
        p1_t_vec = np.array(
            [p1_pf[pool_rpid_to_pos[tr_comments[i].rpid]] for i in ti], dtype=np.float64
        )
        p1_v_vec = oof_p1_tr[vi].copy()
        fold_p1_tr_eval[fid] = (p1_t_vec, p1_v_vec)

    # Global Platt parameters (Step A) and full single-vector export (Step B)
    sw_all = compute_sample_weights(bvids_tr, y_tr, spec.sw_mode)
    mean_s_all, mean_c_all, sc_mu_all, sc_sd_all = fit_dense_stats_weighted(
        rs_tr, rc_tr, sc_tr, sw_all
    )
    xd_all = transform_dense_s1(
        rs_tr, rc_tr, sc_tr, mean_s_all, mean_c_all, sc_mu_all, sc_sd_all, spec.wc_scale
    )
    tfidf_all, vocab_list, idf_arr = fit_char_atom_tfidf(
        ch_tr,
        bvids_tr,
        ngram_range=spec.char_ngram_range,
        min_comment_df=spec.min_comment_df,
        min_video_df=spec.min_video_df,
        max_features=spec.max_features,
        prune_mode=spec.prune_mode,
    )
    xs_all = tfidf_all.transform(ch_tr)
    x_all = sp.hstack([sp.csr_matrix(xd_all), xs_all * spec.ngram_scale], format="csr")

    if spec.model_family == "linear_svc":
        # Collapse 5-fold CalibratedClassifierCV(LinearSVC, method='sigmoid') into ONE single
        # linear hyperplane `(coef, bias)` + `(platt_a, platt_b)` in calibrated logit space.
        coef, bias, platt_a, platt_b, full_cal = _fit_collapsed_calibrated_linear_svc(
            spec, x_all, y_tr, bvids_tr, sw_all, n_folds=5
        )
        oof_p1_eval = oof_p1_tr.copy()
        full_clf = full_cal
    else:
        full_clf = make_pass1_estimator(spec)
        full_clf.fit(x_all, y_tr, sample_weight=sw_all)
        coef = full_clf.coef_[0].astype(np.float64)
        bias = float(full_clf.intercept_[0])
        platt_a, platt_b = 1.0, 0.0
        oof_p1_eval = oof_p1_tr.copy()

    pass1_thresholds, pass1_oof_metrics = calibrate_v1_thresholds(y_tr, oof_p1_eval)
    calcv_oof_metrics = compute_exact_threshold_metrics(y_tr, oof_p1_calcv)

    w_struct = coef[:dim]
    w_content = coef[dim : 2 * dim]
    w_scalars = coef[2 * dim : 2 * dim + 4]
    w_ngram = coef[2 * dim + 4 :]

    # ------------------------------------------------------------------
    # 2. Pass-2 `dual_pooled @ K=30` `meta_lr | all_cluster`
    # ------------------------------------------------------------------
    fold_cl_like: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    fold_cl_time: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for fid, (ti, vi) in enumerate(outer_splits):
        p1_pf, ms_f, mc_f = fold_p1_pool[fid]
        wc_col_f = apply_mean_centering(rc_col_pool, mc_f)
        ws_f = apply_mean_centering(rs_pool, ms_f)
        tr_c_f = [tr_comments[i] for i in ti]
        va_c_f = [tr_comments[i] for i in vi]
        fold_cl_like[fid] = (
            compute_pool_cluster_features(
                pool_like_by_bvid, pool_rpid_to_pos, wc_col_f, ws_f, csets_pool, elens_pool, likes_pool, p1_pf, tr_c_f, WINDOW_K
            ),
            compute_pool_cluster_features(
                pool_like_by_bvid, pool_rpid_to_pos, wc_col_f, ws_f, csets_pool, elens_pool, likes_pool, p1_pf, va_c_f, WINDOW_K
            ),
        )
        fold_cl_time[fid] = (
            compute_pool_cluster_features(
                pool_time_by_bvid, pool_rpid_to_pos, wc_col_f, ws_f, csets_pool, elens_pool, likes_pool, p1_pf, tr_c_f, WINDOW_K
            ),
            compute_pool_cluster_features(
                pool_time_by_bvid, pool_rpid_to_pos, wc_col_f, ws_f, csets_pool, elens_pool, likes_pool, p1_pf, va_c_f, WINDOW_K
            ),
        )

    oof_dual_like = np.zeros(n_tr, dtype=np.float64)
    oof_dual_time = np.zeros(n_tr, dtype=np.float64)
    fold_meta_cs: list[float] = []

    for fid, (ti, vi) in enumerate(outer_splits):
        inner_splits = make_group_splits(y_tr[ti], bvids_tr[ti], n_splits=3, seed=SEED)
        p1_t, p1_v = fold_p1_tr_eval[fid]
        xt_l = np.column_stack([clip_logit(p1_t), fold_cl_like[fid][0]])
        xt_t = np.column_stack([clip_logit(p1_t), fold_cl_time[fid][0]])
        xv_l = np.column_stack([clip_logit(p1_v), fold_cl_like[fid][1]])
        xv_t = np.column_stack([clip_logit(p1_v), fold_cl_time[fid][1]])
        xt_both = np.vstack([xt_l, xt_t])
        yt_both = np.concatenate([y_tr[ti], y_tr[ti]])

        best_mc, best_ap = 0.25, -1.0
        for mc in META_C_GRID:
            aps: list[float] = []
            for itr, iva in inner_splits:
                xi_tr = np.vstack([xt_l[itr], xt_t[itr]])
                yi_tr = np.concatenate([y_tr[ti][itr], y_tr[ti][itr]])
                xi_va = np.vstack([xt_l[iva], xt_t[iva]])
                yi_va = np.concatenate([y_tr[ti][iva], y_tr[ti][iva]])
                mi = np.mean(xi_tr, axis=0)
                si = np.maximum(1e-6, np.std(xi_tr, axis=0))
                ci = LogisticRegression(
                    C=mc,
                    solver="lbfgs",
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=SEED,
                )
                ci.fit((xi_tr - mi) / si, yi_tr)
                probs_in = ci.predict_proba((xi_va - mi) / si)[:, 1]
                aps.append(float(average_precision_score(yi_va, probs_in)))
            mean_ap = float(np.mean(aps))
            if mean_ap > best_ap:
                best_ap = mean_ap
                best_mc = mc

        fold_meta_cs.append(best_mc)
        mu_f = np.mean(xt_both, axis=0)
        sd_f = np.maximum(1e-6, np.std(xt_both, axis=0))
        cm = LogisticRegression(
            C=best_mc,
            solver="lbfgs",
            class_weight="balanced",
            max_iter=1000,
            random_state=SEED,
        )
        cm.fit((xt_both - mu_f) / sd_f, yt_both)
        oof_dual_like[vi] = cm.predict_proba((xv_l - mu_f) / sd_f)[:, 1]
        oof_dual_time[vi] = cm.predict_proba((xv_t - mu_f) / sd_f)[:, 1]

    # Fit final production 13-dim Meta-LR using full leak-free OOF `p1_pool_oof`
    sel_meta_c = float(np.median(fold_meta_cs)) if fold_meta_cs else 0.25
    wc_col_all = apply_mean_centering(rc_col_pool, mean_c_all)
    ws_all_pool = apply_mean_centering(rs_pool, mean_s_all)
    full_cl_like = compute_pool_cluster_features(
        pool_like_by_bvid, pool_rpid_to_pos, wc_col_all, ws_all_pool, csets_pool, elens_pool, likes_pool, p1_pool_oof, tr_comments, WINDOW_K
    )
    full_cl_time = compute_pool_cluster_features(
        pool_time_by_bvid, pool_rpid_to_pos, wc_col_all, ws_all_pool, csets_pool, elens_pool, likes_pool, p1_pool_oof, tr_comments, WINDOW_K
    )
    p1_tr_for_meta = np.array(
        [p1_pool_oof[pool_rpid_to_pos[c.rpid]] for c in tr_comments], dtype=np.float64
    )
    xf_like = np.column_stack([clip_logit(p1_tr_for_meta), full_cl_like])
    xf_time = np.column_stack([clip_logit(p1_tr_for_meta), full_cl_time])
    xf_both = np.vstack([xf_like, xf_time])
    yf_both = np.concatenate([y_tr, y_tr])

    meta_scaler_mean = np.mean(xf_both, axis=0)
    meta_scaler_std = np.maximum(1e-6, np.std(xf_both, axis=0))
    meta_clf = LogisticRegression(
        C=sel_meta_c,
        solver="lbfgs",
        class_weight="balanced",
        max_iter=1000,
        random_state=SEED,
    )
    meta_clf.fit((xf_both - meta_scaler_mean) / meta_scaler_std, yf_both)

    # Calibrate unified Phase-2 thresholds on pooled dual-view OOF
    dual_y = np.concatenate([y_tr, y_tr])
    dual_oof = np.concatenate([oof_dual_like, oof_dual_time])
    pass2_thresholds, pass2_dual_metrics = calibrate_v1_thresholds(dual_y, dual_oof)
    pass2_like_metrics = compute_exact_threshold_metrics(y_tr, oof_dual_like)
    pass2_time_metrics = compute_exact_threshold_metrics(y_tr, oof_dual_time)

    # ------------------------------------------------------------------
    # 3. Assemble schema_version: 1 payload sections
    # ------------------------------------------------------------------
    cw_serialized: Any = (
        spec.class_weight
        if isinstance(spec.class_weight, str)
        else {str(k): float(v) for k, v in spec.class_weight.items()}
    )

    pass1_linear = {
        "model_family": spec.model_family,
        "C": float(spec.C),
        "class_weight": cw_serialized,
        "wc_scale": float(spec.wc_scale),
        "ngram_scale": float(spec.ngram_scale),
        "scalar_features": list(SCALAR_FEATURES),
        "scalar_mean": _round_list(sc_mu_all),
        "scalar_std": _round_list(sc_sd_all),
        "scalar_denom": float(SCALAR_DENOM),
        "w_struct": _round_list(w_struct),
        "w_content": _round_list(w_content),
        "w_scalars": _round_list(w_scalars),
        "bias": round(bias, 6),
        "platt_a": round(float(platt_a), 6),
        "platt_b": round(float(platt_b), 6),
        "preprocessing": {
            "collapse_repeats": True,
            "use_num_mask": bool(spec.use_num_mask),
            "char_ngram_range": [int(spec.char_ngram_range[0]), int(spec.char_ngram_range[1])],
            "min_comment_df": int(spec.min_comment_df),
            "min_video_df": int(spec.min_video_df) if spec.min_video_df is not None else None,
            "max_features": int(spec.max_features) if spec.max_features is not None else None,
            "sentinels": {
                "N": CHAR_SENTINEL_N,
                "E": CHAR_SENTINEL_E,
                "NUM": CHAR_SENTINEL_NUM,
            },
        },
        "vocab": vocab_list,
        "idf": _round_list(idf_arr),
        "w_ngram": _round_list(w_ngram),
    }

    pass2_copage = {
        "enabled": True,
        "fusion_mode": "meta_lr",
        "feature_group": "all_cluster",
        "train_regime": "dual_pooled",
        "meta_C": round(sel_meta_c, 6),
        "window_k": WINDOW_K,
        "min_pool_total": MIN_POOL_TOTAL,
        "min_valid_long": MIN_VALID_LONG,
        "min_comment_len": MIN_COMMENT_LEN,
        "jaccard_max_exclude": JACCARD_MAX_EXCLUDE,
        "jaccard_band": [JACCARD_BAND_MIN, JACCARD_BAND_MAX],
        "cnt_sim_thresh": CNT_SIM_THRESH,
        "hi_anchor_p1": HI_ANCHOR_P1,
        "hi_sum_sim": HI_SUM_SIM,
        "like_inf_sim": LIKE_INF_SIM,
        "like_adv_decay": LIKE_ADV_DECAY,
        "short_para_max_len": SHORT_PARA_MAX_LEN,
        "logit_clip": LOGIT_CLIP,
        "features": list(META_LR_FEATURES),
        "scaler_mean": _round_list(meta_scaler_mean),
        "scaler_std": _round_list(meta_scaler_std),
        "weights": _round_list(meta_clf.coef_[0]),
        "bias": round(float(meta_clf.intercept_[0]), 6),
    }

    stage2_sub_compat = {
        "enabled": False,
        "mode": "gray_zone_residual",
        "features": ["s_sub_global", "s_spread"],
        "feature_stats": {
            "s_sub_global": {"mean": 0.0, "std": 1.0},
            "s_spread": {"mean": 0.0, "std": 1.0},
        },
        "weights": [0.0, 0.0],
        "residual_scale": 0.0,
    }

    cv_metrics = {
        "n_samples": int(n_tr),
        "n_pos": int(np.sum(y_tr == 1)),
        "n_neg": int(np.sum(y_tr == 0)),
        "n_videos": int(len(set(bvids_tr.tolist()))),
        "vocab_size": int(len(vocab_list)),
        # Top-level summary fields aligned with primary Phase-2 dual_pooled operating point
        "roc_auc": round(float(pass2_dual_metrics["roc_auc"]), 4),
        "pr_auc": round(float(pass2_dual_metrics["pr_auc"]), 4),
        "rec_fpr2": round(float(pass2_dual_metrics["rec_fpr2"]), 4),
        "fpr": round(float(pass2_dual_metrics["fpr_at_fpr2"]), 4),
        "f1": round(float(pass2_dual_metrics["f1_opt"]), 4),
        "pass1_oof": {
            "roc_auc": round(float(pass1_oof_metrics["roc_auc"]), 4),
            "pr_auc": round(float(pass1_oof_metrics["pr_auc"]), 4),
            "rec_fpr2": round(float(pass1_oof_metrics["rec_fpr2"]), 4),
            "fpr_at_fpr2": round(float(pass1_oof_metrics["fpr_at_fpr2"]), 4),
            "rec_p95": round(float(pass1_oof_metrics["rec_p95"]), 4),
            "f1_opt": round(float(pass1_oof_metrics["f1_opt"]), 4),
            "tau_fpr2": round(float(pass1_oof_metrics["tau_fpr2"]), 4),
        },
        "pass1_calcv_fidelity": {
            "calcv_pr_auc": round(float(calcv_oof_metrics["pr_auc"]), 4),
            "calcv_rec_fpr2": round(float(calcv_oof_metrics["rec_fpr2"]), 4),
            "pr_auc_diff": round(abs(float(pass1_oof_metrics["pr_auc"]) - float(calcv_oof_metrics["pr_auc"])), 6),
            "rec_fpr2_diff_pp": round(
                abs(float(pass1_oof_metrics["rec_fpr2"]) - float(calcv_oof_metrics["rec_fpr2"])) * 100.0,
                4,
            ),
        },
        "pass2_oof_like": {
            "roc_auc": round(float(pass2_like_metrics["roc_auc"]), 4),
            "pr_auc": round(float(pass2_like_metrics["pr_auc"]), 4),
            "rec_fpr2": round(float(pass2_like_metrics["rec_fpr2"]), 4),
            "fpr_at_fpr2": round(float(pass2_like_metrics["fpr_at_fpr2"]), 4),
        },
        "pass2_oof_ctime": {
            "roc_auc": round(float(pass2_time_metrics["roc_auc"]), 4),
            "pr_auc": round(float(pass2_time_metrics["pr_auc"]), 4),
            "rec_fpr2": round(float(pass2_time_metrics["rec_fpr2"]), 4),
            "fpr_at_fpr2": round(float(pass2_time_metrics["fpr_at_fpr2"]), 4),
        },
        "pass2_meta_fold_cs": [round(float(c), 4) for c in fold_meta_cs],
        "pass2_meta_selected_c": round(sel_meta_c, 4),
    }

    return {
        "edge_tier": spec.key,
        "dim": dim,
        "mean_s": _round_list(mean_s_all),
        "mean_c": _round_list(mean_c_all),
        "pass1_linear": pass1_linear,
        "pass2_copage": pass2_copage,
        "pass1_thresholds": pass1_thresholds,
        "thresholds": pass2_thresholds,
        "stage2_sub_compat": stage2_sub_compat,
        "cv_metrics": cv_metrics,
        "_oof_p1": oof_p1_eval,
        "_oof_dual_like": oof_dual_like,
        "_oof_dual_time": oof_dual_time,
        "_tfidf": tfidf_all,
        "_full_clf": full_clf,
    }


# ============================================================================
# Pure-Python Exact Inference Reference (1:1 Mirror of Browser JS Engine)
# ============================================================================


def score_pass1_v1_from_metadata(
    meta: dict[str, Any],
    s_vec: np.ndarray,
    c_vec: np.ndarray,
    masked_text: str,
    raw_scalars: list[float] | tuple[float, float, float, float],
) -> dict[str, Any]:
    """Exact Pass-1 inference directly from exported `schema_version: 1` metadata JSON."""
    p1_cfg = meta["pass1_linear"]
    mean_s = np.asarray(meta["mean_s"], dtype=np.float32)
    mean_c = np.asarray(meta["mean_c"], dtype=np.float32)

    ws = apply_mean_centering(np.asarray(s_vec, dtype=np.float32)[None, :], mean_s)[0]
    wc = apply_mean_centering(np.asarray(c_vec, dtype=np.float32)[None, :], mean_c)[0]

    w_struct = np.asarray(p1_cfg["w_struct"], dtype=np.float64)
    w_content = np.asarray(p1_cfg["w_content"], dtype=np.float64)
    w_scalars = np.asarray(p1_cfg["w_scalars"], dtype=np.float64)
    sc_mu = np.asarray(p1_cfg["scalar_mean"], dtype=np.float64)
    sc_sd = np.asarray(p1_cfg["scalar_std"], dtype=np.float64)
    sc_denom = float(p1_cfg.get("scalar_denom", SCALAR_DENOM))
    wc_scale = float(p1_cfg.get("wc_scale", 1.0))
    ng_scale = float(p1_cfg.get("ngram_scale", 2.5))

    sc_arr = np.asarray(raw_scalars, dtype=np.float64)
    z_base = ((sc_arr - sc_mu) / np.maximum(1e-6, sc_sd)) / sc_denom

    prep = p1_cfg.get("preprocessing", {})
    use_num = bool(prep.get("use_num_mask", True))
    n_min, n_max = prep.get("char_ngram_range", [2, 4])
    atom_str = preprocess_char_atom_num(masked_text or "", use_num=use_num)

    vocab_list: list[str] = p1_cfg["vocab"]
    vocab_idx = {tok: idx for idx, tok in enumerate(vocab_list)}
    idf = p1_cfg["idf"]
    w_ng = p1_cfg["w_ngram"]

    tf_counts: dict[int, int] = {}
    str_len = len(atom_str)
    for n in range(int(n_min), int(n_max) + 1):
        if str_len < n:
            continue
        for i in range(str_len - n + 1):
            gram = atom_str[i : i + n]
            tid = vocab_idx.get(gram)
            if tid is not None:
                tf_counts[tid] = tf_counts.get(tid, 0) + 1

    ngram_score = 0.0
    if tf_counts:
        sum_sq = 0.0
        raw_dot = 0.0
        for tid, tf in tf_counts.items():
            v_t = (1.0 + math.log(float(tf))) * float(idf[tid])
            sum_sq += v_t * v_t
            raw_dot += float(w_ng[tid]) * v_t
        if sum_sq > 0.0:
            ngram_score = ng_scale * (raw_dot / math.sqrt(sum_sq))

    d1 = (
        float(p1_cfg["bias"])
        + float(np.dot(w_struct, ws.astype(np.float64)))
        + wc_scale * float(np.dot(w_content, wc.astype(np.float64)))
        + float(np.dot(w_scalars, z_base))
        + ngram_score
    )
    platt_a = float(p1_cfg.get("platt_a", 1.0))
    platt_b = float(p1_cfg.get("platt_b", 0.0))
    p1 = float(sigmoid_clipped(platt_a * d1 + platt_b))

    p1_th = meta.get("pass1_thresholds") or meta["thresholds"]
    return {
        "d1": d1,
        "p1": p1,
        "ngram_score": ngram_score,
        "ngram_hits": len(tf_counts),
        "ws": ws,
        "wc": wc,
        "is_ai": p1 >= float(p1_th["tau_opt"]),
        "is_strict_ai": p1 >= float(p1_th["tau_strict"]),
    }


def score_pass2_window_v1_from_metadata(
    meta: dict[str, Any],
    window_items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Exact single-window Pass-2 inference mirroring JS `scorePass2Window`.

    Each item in `window_items` must contain:
      `rpid`, `ws` (float32[dim]), `wc_collapsed` (float32[dim]), `ch_set` (set[str]),
      `eff_len` (int), `like_count` (float), `p1` (float), `can_pass2` (bool).
    """
    p2_cfg = meta.get("pass2_copage") or {}
    p1_th = meta.get("pass1_thresholds") or meta["thresholds"]
    p2_th = meta["thresholds"]

    n_total = len(window_items)
    results: list[dict[str, Any]] = []
    for item in window_items:
        p1 = float(item["p1"])
        results.append(
            {
                "rpid": item["rpid"],
                "p1": p1,
                "p2": None,
                "prob": p1,
                "pass2_applied": False,
                "is_ai": p1 >= float(p1_th["tau_opt"]),
                "is_strict_ai": p1 >= float(p1_th["tau_strict"]),
                "cluster_feats": [0.0] * 12,
                "u_max_wc_band": 0.0,
            }
        )

    if not p2_cfg.get("enabled", False):
        return results

    min_total = int(p2_cfg.get("min_pool_total", MIN_POOL_TOTAL))
    min_long = int(p2_cfg.get("min_valid_long", MIN_VALID_LONG))
    min_len = int(p2_cfg.get("min_comment_len", MIN_COMMENT_LEN))
    if n_total < min_total:
        return results

    valid_idx = [i for i, it in enumerate(window_items) if int(it["eff_len"]) >= min_len]
    m_valid = len(valid_idx)
    if m_valid < min_long:
        return results

    cj_max_ex = float(p2_cfg.get("jaccard_max_exclude", JACCARD_MAX_EXCLUDE))
    cj_lo, cj_hi = p2_cfg.get("jaccard_band", [JACCARD_BAND_MIN, JACCARD_BAND_MAX])
    cnt_sim_th = float(p2_cfg.get("cnt_sim_thresh", CNT_SIM_THRESH))
    hi_anc_p1 = float(p2_cfg.get("hi_anchor_p1", HI_ANCHOR_P1))
    hi_sum_sim = float(p2_cfg.get("hi_sum_sim", HI_SUM_SIM))
    like_inf_sim = float(p2_cfg.get("like_inf_sim", LIKE_INF_SIM))
    like_decay = float(p2_cfg.get("like_adv_decay", LIKE_ADV_DECAY))
    short_max = int(p2_cfg.get("short_para_max_len", SHORT_PARA_MAX_LEN))
    logit_eps = float(p2_cfg.get("logit_clip", LOGIT_CLIP))

    scaler_mean = p2_cfg["scaler_mean"]
    scaler_std = p2_cfg["scaler_std"]
    weights = p2_cfg["weights"]
    meta_bias = float(p2_cfg["bias"])

    vwc = np.vstack([np.asarray(window_items[i]["wc_collapsed"], dtype=np.float32) for i in valid_idx])
    vws = np.vstack([np.asarray(window_items[i]["ws"], dtype=np.float32) for i in valid_idx])
    sim_wc = vwc @ vwc.T
    sim_ws = vws @ vws.T

    for a_i, orig_a in enumerate(valid_idx):
        it_a = window_items[orig_a]
        if not it_a.get("can_pass2", True):
            continue

        sa: set[str] = it_a["ch_set"]
        max_wc_f = 0.0
        max_wc_band = 0.0
        band_sims: list[float] = []
        max_dual_band = 0.0
        cnt_para_band = 0
        r_max_f = 0.0
        r_max_band = 0.0
        r_hi_anchor = 0.0
        r_hi_sum = 0.0
        best_para_like = -1.0
        best_para_sim = 0.0

        for b_j, orig_b in enumerate(valid_idx):
            if b_j == a_i:
                continue
            it_b = window_items[orig_b]
            sb: set[str] = it_b["ch_set"]
            union_n = len(sa | sb)
            cj = len(sa & sb) / union_n if union_n > 0 else 0.0
            if cj >= cj_max_ex:
                continue

            sw_val = float(sim_wc[a_i, b_j])
            ss_val = float(sim_ws[a_i, b_j])
            pj = float(it_b["p1"])

            if sw_val > max_wc_f:
                max_wc_f = sw_val
            rp_f = max(0.0, sw_val) * pj
            if rp_f > r_max_f:
                r_max_f = rp_f
            if sw_val >= hi_sum_sim:
                r_hi_sum += pj

            if float(cj_lo) <= cj <= float(cj_hi):
                if sw_val > max_wc_band:
                    max_wc_band = sw_val
                    best_para_like = float(max(0.0, it_b["like_count"]))
                    best_para_sim = sw_val
                band_sims.append(sw_val)
                du = 0.5 * (sw_val + ss_val)
                if du > max_dual_band:
                    max_dual_band = du
                if sw_val >= cnt_sim_th:
                    cnt_para_band += 1
                if rp_f > r_max_band:
                    r_max_band = rp_f
                if pj >= hi_anc_p1 and sw_val > r_hi_anchor:
                    r_hi_anchor = sw_val

        band_sims.sort(reverse=True)
        if len(band_sims) >= 2:
            top2_wc_band = 0.5 * (band_sims[0] + band_sims[1])
        elif band_sims:
            top2_wc_band = band_sims[0]
        else:
            top2_wc_band = 0.0

        like_i = float(max(0.0, it_a["like_count"]))
        if best_para_like >= 0.0 and best_para_sim >= like_inf_sim:
            g_like_inf = max(0.0, math.log1p(best_para_like) - math.log1p(like_i))
        else:
            g_like_inf = 0.0

        if best_para_like >= 0.0:
            like_adv = max(0.0, math.log1p(like_i) - math.log1p(best_para_like))
            g_like_sup = max(0.0, max_wc_band) * math.exp(-like_decay * like_adv)
        else:
            g_like_sup = 0.0

        g_short = max(0.0, max_wc_band) if int(it_a["eff_len"]) <= short_max else 0.0

        c_feats = [
            max(0.0, max_wc_f),
            max(0.0, max_wc_band),
            max(0.0, top2_wc_band),
            max(0.0, max_dual_band),
            math.log1p(cnt_para_band),
            r_max_f,
            r_max_band,
            max(0.0, r_hi_anchor),
            math.log1p(r_hi_sum),
            g_like_inf,
            g_like_sup,
            g_short,
        ]

        p1_clamped = max(logit_eps, min(1.0 - logit_eps, float(it_a["p1"])))
        x_meta = [math.log(p1_clamped / (1.0 - p1_clamped)), *c_feats]
        z_dot = meta_bias
        for k in range(13):
            sd_k = float(scaler_std[k])
            if abs(sd_k) < 1e-9:
                sd_k = 1.0
            z_dot += float(weights[k]) * ((x_meta[k] - float(scaler_mean[k])) / sd_k)
        p2 = float(sigmoid_clipped(z_dot))

        results[orig_a].update(
            {
                "p2": p2,
                "prob": p2,
                "pass2_applied": True,
                "is_ai": p2 >= float(p2_th["tau_opt"]),
                "is_strict_ai": p2 >= float(p2_th["tau_strict"]),
                "cluster_feats": c_feats,
                "u_max_wc_band": c_feats[1],
            }
        )

    return results
