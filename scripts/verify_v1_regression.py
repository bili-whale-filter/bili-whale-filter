"""Offline regression and model-fidelity verification for Edge v1.

Validates:
1. Single-model LinearSVC + OOF Platt vs 5-fold CalibratedClassifierCV fidelity
   (OOF & holdout PR-AUC diff < 0.002, OOF R@FPR<=2% diff < 0.3 pp).
2. Exported schema_version=1 JSON structural integrity across tiers.
3. Optional holdout performance and gzip size gates when thresholds are supplied.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
from safetensors import safe_open
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_userscript_bundle import _load_non_discarded_pools, _resolve_model_dir
from src.config import load_anchor_rules, resolve_project_path
from src.detector.edge_v1 import (
    EDGE_COMPACT_1K_SPEC,
    EDGE_STANDARD_SPEC,
    WINDOW_K,
    apply_mean_centering,
    build_base_scalars,
    build_window_partitions,
    compute_cluster_eff_len,
    compute_exact_threshold_metrics,
    compute_sample_weights,
    eval_threshold_at_tau,
    extract_cluster_char_set,
    fit_char_atom_tfidf,
    fit_dense_stats_weighted,
    make_group_splits,
    make_pass1_estimator,
    preprocess_char_atom_num,
    score_pass1_v1_from_metadata,
    score_pass2_window_v1_from_metadata,
    train_edge_v1_tier,
    transform_dense_s1,
)
from src.embedding.base import build_video_meta_text
from src.embedding.wordpiece import encode_with_wordpiece_f32
from src.preprocessing.cleaner import TextCleaner
from src.preprocessing.masker import StructuralMasker
from src.storage import CommentRecord, StorageDB, VideoRecord


def _encode_pool_bundle(
    comments: list[CommentRecord],
    videos_by_bvid: dict[str, VideoRecord],
    cleaner: TextCleaner,
    masker: StructuralMasker,
    title_words_by_bvid: dict[str, set[str]],
    emb_f32: np.ndarray,
    vocab: dict[str, int],
    unk_id: int,
) -> dict[str, Any]:
    dim = int(emb_f32.shape[1])
    clean_texts: list[str] = []
    col_texts: list[str] = []
    masked_texts: list[str] = []
    for c in comments:
        ct = cleaner.clean(c.raw_content) or c.clean_content or c.raw_content
        mt = c.masked_content or masker.mask_deterministic(ct, title_words_by_bvid.get(c.bvid))
        clean_texts.append(ct)
        col_texts.append(TextCleaner.collapse_inline_repeats(ct))
        masked_texts.append(mt)

    rs = encode_with_wordpiece_f32(
        [mt or ct for mt, ct in zip(masked_texts, clean_texts, strict=True)],
        emb_f32,
        vocab,
        unk_id=unk_id,
    )
    rc = encode_with_wordpiece_f32(clean_texts, emb_f32, vocab, unk_id=unk_id)
    rc_col = encode_with_wordpiece_f32(col_texts, emb_f32, vocab, unk_id=unk_id)

    needed_b = sorted({c.bvid for c in comments if c.bvid in videos_by_bvid})
    meta_vecs = (
        encode_with_wordpiece_f32(
            [build_video_meta_text(videos_by_bvid[b]) for b in needed_b],
            emb_f32,
            vocab,
            unk_id=unk_id,
        )
        if needed_b
        else np.zeros((0, dim), dtype=np.float32)
    )
    meta_map = {b: meta_vecs[i] for i, b in enumerate(needed_b)}
    s_meta = np.array(
        [
            float(rc[i] @ meta_map[c.bvid]) if c.bvid in meta_map else 0.0
            for i, c in enumerate(comments)
        ],
        dtype=np.float32,
    )
    sc = build_base_scalars(comments, clean_texts, videos_by_bvid, s_meta)
    ch = [
        preprocess_char_atom_num(mt or ct, use_num=True)
        for mt, ct in zip(masked_texts, clean_texts, strict=True)
    ]
    csets = [extract_cluster_char_set(ct) for ct in clean_texts]
    elens = np.array([compute_cluster_eff_len(ct) for ct in clean_texts], dtype=np.int32)
    likes = np.array([float(max(0, c.like_count)) for c in comments], dtype=np.float32)
    return {
        "clean_texts": clean_texts,
        "masked_texts": masked_texts,
        "rs": rs,
        "rc": rc,
        "rc_col": rc_col,
        "sc": sc,
        "ch": ch,
        "csets": csets,
        "elens": elens,
        "likes": likes,
    }


def _evaluate_holdout_using_exported_json(
    meta: dict[str, Any],
    gold_comments: list[CommentRecord],
    y_gold: np.ndarray,
    pool_comments: list[CommentRecord],
    pool_by_bvid: dict[str, list[CommentRecord]],
    pool_enc: dict[str, Any],
) -> dict[str, Any]:
    """Run exact exported-JSON Pass-1 and Pass-2 inference on unseen holdout videos."""
    rpid_to_pos = {c.rpid: i for i, c in enumerate(pool_comments)}
    mean_c = np.asarray(meta["mean_c"], dtype=np.float32)
    wc_col_cen = apply_mean_centering(pool_enc["rc_col"], mean_c)

    # 1. Exact Pass-1 on all unseen pool comments
    p1_by_rpid: dict[int, dict[str, Any]] = {}
    for i, c in enumerate(pool_comments):
        res1 = score_pass1_v1_from_metadata(
            meta,
            s_vec=pool_enc["rs"][i],
            c_vec=pool_enc["rc"][i],
            masked_text=pool_enc["masked_texts"][i] or pool_enc["clean_texts"][i],
            raw_scalars=pool_enc["sc"][i].tolist(),
        )
        p1_by_rpid[c.rpid] = res1

    # 2. Exact Pass-2 on each K=30 window (layered dual-threshold production logic)
    final_prob_by_rpid: dict[int, float] = {r: d["p1"] for r, d in p1_by_rpid.items()}
    final_pred_by_rpid: dict[int, bool] = {r: bool(d["is_ai"]) for r, d in p1_by_rpid.items()}
    rank_by_rpid: dict[int, int] = {}

    for clist in pool_by_bvid.values():
        for idx, c in enumerate(clist):
            rank_by_rpid[c.rpid] = idx
        for w_s, w_e in build_window_partitions(len(clist), WINDOW_K):
            win_slice = clist[w_s:w_e]
            win_items = []
            for c in win_slice:
                pos = rpid_to_pos[c.rpid]
                r1 = p1_by_rpid[c.rpid]
                win_items.append(
                    {
                        "rpid": c.rpid,
                        "ws": r1["ws"],
                        "wc_collapsed": wc_col_cen[pos],
                        "ch_set": pool_enc["csets"][pos],
                        "eff_len": int(pool_enc["elens"][pos]),
                        "like_count": float(pool_enc["likes"][pos]),
                        "p1": float(r1["p1"]),
                        "can_pass2": True,
                    }
                )
            win_out = score_pass2_window_v1_from_metadata(meta, win_items)
            for item_out in win_out:
                final_prob_by_rpid[item_out["rpid"]] = float(item_out["prob"])
                final_pred_by_rpid[item_out["rpid"]] = bool(item_out["is_ai"])

    p1_gold = np.array([p1_by_rpid[c.rpid]["p1"] for c in gold_comments], dtype=np.float64)
    p2_gold = np.array([final_prob_by_rpid[c.rpid] for c in gold_comments], dtype=np.float64)
    pred_layered = np.array([1 if final_pred_by_rpid[c.rpid] else 0 for c in gold_comments], dtype=np.int32)
    ranks_gold = np.array([rank_by_rpid[c.rpid] for c in gold_comments], dtype=np.int32)

    p1_orc = compute_exact_threshold_metrics(y_gold, p1_gold)
    p1_frz = eval_threshold_at_tau(y_gold, p1_gold, float(meta["pass1_thresholds"]["tau_opt"]))

    p2_orc = compute_exact_threshold_metrics(y_gold, p2_gold)
    p2_frz_single_tau = eval_threshold_at_tau(y_gold, p2_gold, float(meta["thresholds"]["tau_opt"]))

    # Layered dual-threshold operating point (Pass-1 tau for non-Pass-2 rows, Pass-2 tau for Pass-2 rows)
    n_pos = int(np.sum(y_gold == 1))
    n_neg = int(np.sum(y_gold == 0))
    tp_l = int(np.sum((y_gold == 1) & (pred_layered == 1)))
    fp_l = int(np.sum((y_gold == 0) & (pred_layered == 1)))

    front_mask = ranks_gold < WINDOW_K
    fp_front_layered = int(np.sum((y_gold[front_mask] == 0) & (pred_layered[front_mask] == 1)))
    tp_front_layered = int(np.sum((y_gold[front_mask] == 1) & (pred_layered[front_mask] == 1)))

    return {
        "pass1": {
            "roc_auc": round(float(p1_orc["roc_auc"]), 4),
            "pr_auc": round(float(p1_orc["pr_auc"]), 4),
            "oracle_rec_fpr2": round(float(p1_orc["rec_fpr2"]), 4),
            "frozen_recall": round(float(p1_frz["recall"]), 4),
            "frozen_fpr": round(float(p1_frz["fpr"]), 4),
            "frozen_tp": int(p1_frz["tp"]),
            "frozen_fp": int(p1_frz["fp"]),
        },
        "pass2_layered": {
            "roc_auc": round(float(p2_orc["roc_auc"]), 4),
            "pr_auc": round(float(p2_orc["pr_auc"]), 4),
            "oracle_rec_fpr2": round(float(p2_orc["rec_fpr2"]), 4),
            "frozen_recall": round(tp_l / max(1, n_pos), 4),
            "frozen_fpr": round(fp_l / max(1, n_neg), 4),
            "frozen_tp": tp_l,
            "frozen_fp": fp_l,
            "frontpage_tp": tp_front_layered,
            "frontpage_fp": fp_front_layered,
            "single_tau_recall": round(float(p2_frz_single_tau["recall"]), 4),
            "single_tau_fpr": round(float(p2_frz_single_tau["fpr"]), 4),
            "single_tau_fp": int(p2_frz_single_tau["fp"]),
        },
    }


DEFAULT_OUTPUT_REPORT = PROJECT_ROOT / "data" / "reports" / "v1_regression_verification.json"
FIDELITY_MAX_PR_AUC_DIFF = 0.002
FIDELITY_MAX_REC_FPR2_DIFF_PP = 0.3


def _all_numbers_finite(value: Any) -> bool:
    """Recursively verify that all float values in a JSON-like structure are finite."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return True
    if isinstance(value, int):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, list | tuple):
        return all(_all_numbers_finite(item) for item in value)
    if isinstance(value, dict):
        return all(_all_numbers_finite(v) for v in value.values())
    return False


def _check_tier_structural_integrity(meta: dict[str, Any], spec: Any, gz_kb: float) -> bool:
    """Verify exported Edge v1 JSON structure, dimensions, and numerical finiteness."""
    if meta.get("schema_version") != 1 or meta.get("architecture") != "linear_copage_v1":
        return False
    if meta.get("edge_tier") != spec.key or gz_kb <= 0.0:
        return False

    dim = int(meta.get("dim", 0))
    if dim <= 0 or len(meta.get("mean_s", [])) != dim or len(meta.get("mean_c", [])) != dim:
        return False

    p1 = meta.get("pass1_linear")
    p2 = meta.get("pass2_copage")
    if not isinstance(p1, dict) or not isinstance(p2, dict):
        return False

    if (
        len(p1.get("w_struct", [])) != dim
        or len(p1.get("w_content", [])) != dim
        or len(p1.get("w_scalars", [])) != 4
    ):
        return False
    n_vocab = len(p1.get("vocab", []))
    if n_vocab <= 0 or len(p1.get("idf", [])) != n_vocab or len(p1.get("w_ngram", [])) != n_vocab:
        return False
    if spec.max_features is not None and n_vocab > spec.max_features:
        return False

    if not p2.get("enabled", False):
        return False
    if any(
        len(p2.get(k, [])) != 13
        for k in ("features", "scaler_mean", "scaler_std", "weights")
    ):
        return False

    for th_key in ("pass1_thresholds", "thresholds"):
        th = meta.get(th_key)
        if not isinstance(th, dict):
            return False
        if not {"tau_low", "tau_opt", "tau_strict"}.issubset(th):
            return False
        tau_low = float(th["tau_low"])
        tau_opt = float(th["tau_opt"])
        tau_strict = float(th["tau_strict"])
        if not (0.0 <= tau_low <= 1.0 and 0.0 <= tau_opt <= tau_strict <= 1.0):
            return False

    return _all_numbers_finite(meta)


def _load_split_from_manifest(
    split_path: Path,
    all_pos: list[CommentRecord],
    all_neg: list[CommentRecord],
    videos_by_bvid: dict[str, VideoRecord],
) -> tuple[list[CommentRecord], list[CommentRecord], list[CommentRecord], list[CommentRecord], set[str]]:
    """Load train and holdout splits from a JSON manifest file."""
    resolved = resolve_project_path(split_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Split manifest not found: {resolved}")

    obj = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"Split manifest must be a JSON object: {resolved}")

    train_rpids = {int(r) for r in obj.get("train_rpids", [])}
    holdout_rpids = {int(r) for r in obj.get("holdout_rpids", [])}
    train_bvids = {str(b) for b in obj.get("train_bvids", []) if str(b)}
    holdout_bvids = {str(b) for b in obj.get("holdout_bvids", []) if str(b)}

    if not train_rpids and not train_bvids:
        raise ValueError(
            f"Split manifest {resolved} must define non-empty `train_bvids` or `train_rpids`."
        )

    if train_rpids:
        train_pos = sorted([c for c in all_pos if c.rpid in train_rpids], key=lambda c: c.rpid)
        train_neg = sorted([c for c in all_neg if c.rpid in train_rpids], key=lambda c: c.rpid)
    else:
        train_pos = sorted([c for c in all_pos if c.bvid in train_bvids], key=lambda c: c.rpid)
        train_neg = sorted([c for c in all_neg if c.bvid in train_bvids], key=lambda c: c.rpid)

    train_bvid_set = train_bvids | {c.bvid for c in train_pos} | {c.bvid for c in train_neg}

    if holdout_rpids:
        gold_pos = sorted(
            [c for c in all_pos if c.rpid in holdout_rpids and c.bvid not in train_bvid_set],
            key=lambda c: c.rpid,
        )
        gold_neg = sorted(
            [c for c in all_neg if c.rpid in holdout_rpids and c.bvid not in train_bvid_set],
            key=lambda c: c.rpid,
        )
    else:
        target_holdout_bvids = (
            holdout_bvids - train_bvid_set
            if holdout_bvids
            else set(videos_by_bvid.keys()) - train_bvid_set
        )
        gold_pos = sorted(
            [c for c in all_pos if c.bvid in target_holdout_bvids],
            key=lambda c: c.rpid,
        )
        gold_neg = sorted(
            [c for c in all_neg if c.bvid in target_holdout_bvids],
            key=lambda c: c.rpid,
        )

    return train_pos, train_neg, gold_pos, gold_neg, train_bvid_set


def _build_deterministic_group_split(
    all_pos: list[CommentRecord],
    all_neg: list[CommentRecord],
    *,
    holdout_ratio: float,
    seed: int,
) -> tuple[list[CommentRecord], list[CommentRecord], list[CommentRecord], list[CommentRecord], set[str]]:
    """Deterministically split labeled comments into video-disjoint train and holdout sets."""
    if not (0.0 < holdout_ratio < 1.0):
        raise ValueError(f"holdout_ratio must be in (0, 1), got {holdout_ratio}")

    all_labeled = sorted(all_pos + all_neg, key=lambda c: c.rpid)
    if not all_labeled:
        raise ValueError("No labeled comments available for splitting.")

    y_all = np.array([1 if c.label == 1 else 0 for c in all_labeled], dtype=np.int32)
    bvids_all = np.array([c.bvid for c in all_labeled])
    unique_bvids = np.unique(bvids_all)
    if len(unique_bvids) < 2:
        raise ValueError("Need at least 2 distinct videos for a video-disjoint holdout split.")

    n_splits = max(2, min(len(unique_bvids), round(1.0 / holdout_ratio)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    best_split: tuple[np.ndarray, np.ndarray] | None = None
    best_diff = float("inf")
    for tr_idx, va_idx in sgkf.split(y_all, y_all, bvids_all):
        if len(np.unique(y_all[tr_idx])) < 2 or len(np.unique(y_all[va_idx])) < 2:
            continue
        va_frac = len(va_idx) / len(all_labeled)
        diff = abs(va_frac - holdout_ratio)
        if diff < best_diff:
            best_diff = diff
            best_split = (tr_idx, va_idx)

    if best_split is None:
        raise ValueError(
            "Unable to construct a stratified video-disjoint split with both classes in train and holdout."
        )

    tr_idx, va_idx = best_split
    train_set = [all_labeled[int(i)] for i in tr_idx]
    holdout_set = [all_labeled[int(i)] for i in va_idx]

    train_pos = sorted([c for c in train_set if c.label == 1], key=lambda c: c.rpid)
    train_neg = sorted([c for c in train_set if c.label == 0], key=lambda c: c.rpid)
    gold_pos = sorted([c for c in holdout_set if c.label == 1], key=lambda c: c.rpid)
    gold_neg = sorted([c for c in holdout_set if c.label == 0], key=lambda c: c.rpid)
    train_bvid_set = {c.bvid for c in train_set}
    return train_pos, train_neg, gold_pos, gold_neg, train_bvid_set


def run_regression_verification(
    db_path: Path | str = PROJECT_ROOT / "data" / "storage.db",
    split_file: Path | str | None = None,
    model_dir: Path | str | None = None,
    output_path: Path | str | None = DEFAULT_OUTPUT_REPORT,
    *,
    version: str = "v0.2.0",
    verified_only: bool = True,
    holdout_ratio: float = 0.2,
    seed: int = 42,
    min_pass1_pr_auc: float | None = None,
    min_pass2_pr_auc: float | None = None,
    max_holdout_fpr: float | None = None,
    max_standard_gzip_kb: float | None = None,
    max_compact_gzip_kb: float | None = None,
) -> dict[str, Any]:
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    t0 = time.perf_counter()

    resolved_db = resolve_project_path(db_path)
    resolved_model = _resolve_model_dir(model_dir)

    rules = load_anchor_rules()
    cleaner = TextCleaner(rules)
    masker = StructuralMasker(rules)
    db = StorageDB(resolved_db)

    videos_by_bvid = {v.bvid: v for v in db.get_all_videos(infected_only=False)}
    title_words_by_bvid = {
        b: masker.extract_title_words(v.title) if v.title else set()
        for b, v in videos_by_bvid.items()
    }

    all_pos = db.get_comments(label=1, verified_only=verified_only, exclude_discarded=True)
    all_neg = db.get_comments(label=0, verified_only=verified_only, exclude_discarded=True)

    if split_file is not None and str(split_file).strip():
        train_pos, train_neg, gold_pos, gold_neg, train_bvid_set = _load_split_from_manifest(
            Path(split_file), all_pos, all_neg, videos_by_bvid
        )
        split_source = f"manifest:{resolve_project_path(split_file).name}"
    else:
        train_pos, train_neg, gold_pos, gold_neg, train_bvid_set = _build_deterministic_group_split(
            all_pos, all_neg, holdout_ratio=holdout_ratio, seed=seed
        )
        split_source = f"stratified_group_holdout(ratio={holdout_ratio},seed={seed})"

    train_comments = train_pos + train_neg
    if not train_pos or not train_neg:
        raise ValueError(
            f"Training split requires both positive ({len(train_pos)}) and negative ({len(train_neg)}) comments."
        )
    y_train = np.array([1] * len(train_pos) + [0] * len(train_neg), dtype=np.int32)
    bvids_train = np.array([c.bvid for c in train_comments])

    gold_comments = gold_pos + gold_neg
    if not gold_pos or not gold_neg:
        raise ValueError(
            f"Holdout split requires both positive ({len(gold_pos)}) and negative ({len(gold_neg)}) comments."
        )
    y_gold = np.array([1] * len(gold_pos) + [0] * len(gold_neg), dtype=np.int32)
    gold_bvid_set = {c.bvid for c in gold_comments}
    if not train_bvid_set.isdisjoint(gold_bvid_set):
        raise ValueError("Train and holdout splits share overlapping videos.")

    tok_json = json.loads((resolved_model / "tokenizer.json").read_text(encoding="utf-8"))
    vocab: dict[str, int] = tok_json["model"]["vocab"]
    unk_id = int(vocab.get(tok_json["model"].get("unk_token", "[UNK]"), 100))
    with safe_open(resolved_model / "model.safetensors", framework="numpy") as f:
        emb_f32 = f.get_tensor("embeddings").astype(np.float32)

    pool_tr_all, pool_tr_like, pool_tr_time = _load_non_discarded_pools(resolved_db, train_bvid_set)
    pool_gd_all, pool_gd_like, pool_gd_time = _load_non_discarded_pools(resolved_db, gold_bvid_set)

    enc_tr_pool = _encode_pool_bundle(
        pool_tr_all, videos_by_bvid, cleaner, masker, title_words_by_bvid, emb_f32, vocab, unk_id
    )
    enc_gd_pool = _encode_pool_bundle(
        pool_gd_all, videos_by_bvid, cleaner, masker, title_words_by_bvid, emb_f32, vocab, unk_id
    )

    tr_rpid_to_pos = {c.rpid: i for i, c in enumerate(pool_tr_all)}
    tr_pos_idx = np.array([tr_rpid_to_pos[c.rpid] for c in train_comments], dtype=np.int32)
    rs_tr = enc_tr_pool["rs"][tr_pos_idx]
    rc_tr = enc_tr_pool["rc"][tr_pos_idx]
    sc_tr = enc_tr_pool["sc"][tr_pos_idx]
    ch_tr = [enc_tr_pool["ch"][int(i)] for i in tr_pos_idx]

    gd_rpid_to_pos = {c.rpid: i for i, c in enumerate(pool_gd_all)}
    gd_pos_idx = np.array([gd_rpid_to_pos[c.rpid] for c in gold_comments], dtype=np.int32)

    results: dict[str, Any] = {
        "dataset": {
            "split_source": split_source,
            "verified_only": bool(verified_only),
            "n_train": len(train_comments),
            "n_train_pos": len(train_pos),
            "n_train_neg": len(train_neg),
            "n_train_videos": len(train_bvid_set),
            "n_gold": len(gold_comments),
            "n_gold_pos": len(gold_pos),
            "n_gold_neg": len(gold_neg),
            "n_gold_videos": len(gold_bvid_set),
        },
        "tiers": {},
    }

    tier_structural_ok: dict[str, bool] = {}
    for spec in (EDGE_STANDARD_SPEC, EDGE_COMPACT_1K_SPEC):
        trained = train_edge_v1_tier(
            spec,
            tr_comments=train_comments,
            rs_tr=rs_tr,
            rc_tr=rc_tr,
            sc_tr=sc_tr,
            ch_tr=ch_tr,
            y_tr=y_train,
            bvids_tr=bvids_train,
            pool_comments=pool_tr_all,
            pool_like_by_bvid=pool_tr_like,
            pool_time_by_bvid=pool_tr_time,
            rs_pool=enc_tr_pool["rs"],
            rc_pool=enc_tr_pool["rc"],
            rc_col_pool=enc_tr_pool["rc_col"],
            sc_pool=enc_tr_pool["sc"],
            ch_pool=enc_tr_pool["ch"],
            csets_pool=enc_tr_pool["csets"],
            elens_pool=enc_tr_pool["elens"],
            likes_pool=enc_tr_pool["likes"],
            check_calcv_fidelity=(spec.model_family == "linear_svc"),
        )
        meta = {
            "schema_version": 1,
            "version": str(version),
            "architecture": "linear_copage_v1",
            "edge_tier": spec.key,
            "dim": int(emb_f32.shape[1]),
            "mean_s": trained["mean_s"],
            "mean_c": trained["mean_c"],
            "pass1_linear": trained["pass1_linear"],
            "pass2_copage": trained["pass2_copage"],
            "pass1_thresholds": trained["pass1_thresholds"],
            "thresholds": trained["thresholds"],
        }
        raw_bytes = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        gz_kb = round(len(gzip.compress(raw_bytes, compresslevel=9)) / 1024.0, 2)
        tier_structural_ok[spec.key] = _check_tier_structural_integrity(meta, spec, gz_kb)

        ev_like = _evaluate_holdout_using_exported_json(
            meta, gold_comments, y_gold, pool_gd_all, pool_gd_like, enc_gd_pool
        )
        ev_time = _evaluate_holdout_using_exported_json(
            meta, gold_comments, y_gold, pool_gd_all, pool_gd_time, enc_gd_pool
        )

        # Holdout fidelity comparison vs 5-fold CalibratedClassifierCV for LinearSVC
        holdout_calcv_diff: dict[str, float] | None = None
        if spec.model_family == "linear_svc":
            outer_splits = make_group_splits(y_train, bvids_train, n_splits=5)
            sw_all = compute_sample_weights(bvids_train, y_train, spec.sw_mode)
            ms_a, mc_a, smu_a, ssd_a = fit_dense_stats_weighted(rs_tr, rc_tr, sc_tr, sw_all)
            xd_tr_a = transform_dense_s1(rs_tr, rc_tr, sc_tr, ms_a, mc_a, smu_a, ssd_a, spec.wc_scale)
            xd_gd_a = transform_dense_s1(
                enc_gd_pool["rs"][gd_pos_idx],
                enc_gd_pool["rc"][gd_pos_idx],
                enc_gd_pool["sc"][gd_pos_idx],
                ms_a,
                mc_a,
                smu_a,
                ssd_a,
                spec.wc_scale,
            )
            tf_a, _, _ = fit_char_atom_tfidf(
                ch_tr,
                bvids_train,
                ngram_range=spec.char_ngram_range,
                min_comment_df=spec.min_comment_df,
                min_video_df=spec.min_video_df,
                max_features=spec.max_features,
                prune_mode=spec.prune_mode,
            )
            x_tr_a = sp.hstack([sp.csr_matrix(xd_tr_a), tf_a.transform(ch_tr) * spec.ngram_scale], format="csr")
            ch_gd = [enc_gd_pool["ch"][int(i)] for i in gd_pos_idx]
            x_gd_a = sp.hstack([sp.csr_matrix(xd_gd_a), tf_a.transform(ch_gd) * spec.ngram_scale], format="csr")
            cal_full = CalibratedClassifierCV(
                make_pass1_estimator(spec),
                method="sigmoid",
                cv=outer_splits,
            )
            cal_full.fit(x_tr_a, y_train, sample_weight=sw_all)
            cal_gd_probs = cal_full.predict_proba(x_gd_a)[:, 1]
            cal_gd_m = compute_exact_threshold_metrics(y_gold, cal_gd_probs)
            holdout_calcv_diff = {
                "calcv_holdout_pr_auc": round(float(cal_gd_m["pr_auc"]), 4),
                "single_holdout_pr_auc": ev_like["pass1"]["pr_auc"],
                "holdout_pr_auc_diff": round(abs(float(cal_gd_m["pr_auc"]) - ev_like["pass1"]["pr_auc"]), 6),
            }

        results["tiers"][spec.key] = {
            "vocab_size": len(trained["pass1_linear"]["vocab"]),
            "gzip_kb": gz_kb,
            "cv_metrics": trained["cv_metrics"],
            "pass1_thresholds": trained["pass1_thresholds"],
            "thresholds": trained["thresholds"],
            "holdout_like": ev_like,
            "holdout_ctime": ev_time,
            "holdout_calcv_fidelity": holdout_calcv_diff,
        }

    # Always-on hard gates: model fidelity + structural integrity
    eb = results["tiers"]["standard"]
    ec = results["tiers"]["compact_1k"]
    oof_fid = eb["cv_metrics"]["pass1_calcv_fidelity"]
    hd_fid = eb["holdout_calcv_fidelity"]
    gates: dict[str, bool] = {
        "train_holdout_video_disjoint": train_bvid_set.isdisjoint(gold_bvid_set),
        "standard_structural_integrity": tier_structural_ok["standard"],
        "compact_1k_structural_integrity": tier_structural_ok["compact_1k"],
        "report_metrics_finite": _all_numbers_finite(results["tiers"]),
        "oof_single_vs_calcv_pr_auc": oof_fid["pr_auc_diff"] < FIDELITY_MAX_PR_AUC_DIFF,
        "oof_single_vs_calcv_rec_fpr2": oof_fid["rec_fpr2_diff_pp"] < FIDELITY_MAX_REC_FPR2_DIFF_PP,
        "holdout_single_vs_calcv_pr_auc": (
            hd_fid["holdout_pr_auc_diff"] < FIDELITY_MAX_PR_AUC_DIFF if hd_fid else True
        ),
    }

    # Optional dataset-dependent gates enabled only when explicitly supplied
    if min_pass1_pr_auc is not None:
        gates["holdout_pass1_pr_auc_min"] = eb["holdout_like"]["pass1"]["pr_auc"] >= min_pass1_pr_auc
    if min_pass2_pr_auc is not None:
        gates["holdout_pass2_like_pr_auc_min"] = (
            eb["holdout_like"]["pass2_layered"]["pr_auc"] >= min_pass2_pr_auc
        )
        gates["holdout_pass2_ctime_pr_auc_min"] = (
            eb["holdout_ctime"]["pass2_layered"]["pr_auc"] >= min_pass2_pr_auc
        )
    if max_holdout_fpr is not None:
        gates["holdout_pass2_like_fpr_max"] = (
            eb["holdout_like"]["pass2_layered"]["frozen_fpr"] <= max_holdout_fpr
        )
        gates["holdout_pass2_ctime_fpr_max"] = (
            eb["holdout_ctime"]["pass2_layered"]["frozen_fpr"] <= max_holdout_fpr
        )
    if max_standard_gzip_kb is not None:
        gates["standard_gzip_kb_max"] = eb["gzip_kb"] <= max_standard_gzip_kb
    if max_compact_gzip_kb is not None:
        gates["compact_1k_gzip_kb_max"] = ec["gzip_kb"] <= max_compact_gzip_kb

    results["gates"] = gates
    results["all_gates_passed"] = all(gates.values())
    results["elapsed_sec"] = round(time.perf_counter() - t0, 2)

    if output_path is not None and str(output_path).strip():
        out_path = resolve_project_path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify Edge v1 model fidelity, structural integrity, and optional holdout gates"
    )
    parser.add_argument("--db-path", default="data/storage.db", help="Path to SQLite database")
    parser.add_argument(
        "--split-file",
        default=None,
        help="Optional JSON split manifest (`train_bvids` / `train_rpids`, optional `holdout_*`); "
        "uses a deterministic video-grouped holdout split when omitted",
    )
    parser.add_argument("--model-dir", default=None, help="Local Model2Vec path or HF repo ID")
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_REPORT.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        help="Output JSON report path (pass empty string to skip writing)",
    )
    parser.add_argument("--version", default="v0.2.0", help="Metadata version string for exported check payloads")
    parser.add_argument(
        "--include-unreviewed",
        action="store_true",
        help="Include unreviewed (reviewed=0) labeled comments alongside reviewed=1",
    )
    parser.add_argument(
        "--holdout-ratio",
        type=float,
        default=0.2,
        help="Target holdout ratio when --split-file is omitted (default: 0.2)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic video-grouped holdout split (default: 42)",
    )
    parser.add_argument("--min-pass1-pr-auc", type=float, default=None, help="Optional minimum Pass-1 holdout PR-AUC gate")
    parser.add_argument("--min-pass2-pr-auc", type=float, default=None, help="Optional minimum Pass-2 holdout PR-AUC gate")
    parser.add_argument("--max-holdout-fpr", type=float, default=None, help="Optional maximum Pass-2 holdout FPR gate")
    parser.add_argument("--max-standard-gzip-kb", type=float, default=None, help="Optional maximum standard gzip KB gate")
    parser.add_argument("--max-compact-gzip-kb", type=float, default=None, help="Optional maximum compact_1k gzip KB gate")
    args = parser.parse_args()

    res = run_regression_verification(
        db_path=args.db_path,
        split_file=args.split_file,
        model_dir=args.model_dir,
        output_path=args.output,
        version=args.version,
        verified_only=not args.include_unreviewed,
        holdout_ratio=args.holdout_ratio,
        seed=args.seed,
        min_pass1_pr_auc=args.min_pass1_pr_auc,
        min_pass2_pr_auc=args.min_pass2_pr_auc,
        max_holdout_fpr=args.max_holdout_fpr,
        max_standard_gzip_kb=args.max_standard_gzip_kb,
        max_compact_gzip_kb=args.max_compact_gzip_kb,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if not res["all_gates_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
