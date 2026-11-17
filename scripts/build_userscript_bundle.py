"""Offline calibration and Hugging Face standard-asset exporter for Bilibili Whale Filter.

Produces standard open formats (zero custom binary protocols) under `<output-dir>/hf_dataset/`:
- `pool.safetensors`: Whitened dual-view pools (`full_int8` or `proto_f32`) + `mean_s`, `mean_c`
- `metadata.json`: Z-score stats, Stage-1 & Stage-2 LR parameters, thresholds, corpus lexicon, CV metrics
- `corpus.jsonl`: Desensitized text & scalar-feature research corpus (no rpid, bvid, uname, or @mentions)
- `README.md`: Hugging Face dataset card

Also syncs `userscript/bili-whale-filter.user.js` & `config/anchor_rules.json` into `<output-dir>/`
for local testing, and supports `--push-hf` upload via `huggingface_hub`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import jieba
import jieba.posseg as pseg
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file
from sklearn.cluster import MiniBatchKMeans

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_anchor_rules, load_settings, resolve_project_path
from src.detector.evaluator import (
    calibrate_low_fpr_thresholds,
    fit_standardized_oof_logistic_regression,
)
from src.embedding.base import build_video_meta_text, split_subtitle_chunks
from src.embedding.wordpiece import encode_with_wordpiece_f32
from src.preprocessing.cleaner import (
    TextCleaner,
    compute_ai_rhetoric_score,
    compute_punctuation_norm_score,
)
from src.storage import StorageDB

_MENTION_RE = re.compile(r"@[\w\u4e00-\u9fa5_\-]+")


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    if len(mat) == 0:
        return mat.astype(np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return np.divide(
        mat,
        np.maximum(norms, 1e-12),
        out=np.zeros_like(mat, dtype=np.float32),
        where=norms > 1e-12,
    ).astype(np.float32)


def _apply_mean_centering(mat: np.ndarray, mean_vec: np.ndarray) -> np.ndarray:
    if len(mat) == 0:
        return mat.astype(np.float32)
    return _l2_normalize_rows(mat - mean_vec[None, :])


def _topk_mean_sim(query_mat: np.ndarray, pool_mat: np.ndarray, top_k: int) -> np.ndarray:
    if len(pool_mat) == 0 or len(query_mat) == 0:
        return np.zeros((len(query_mat),), dtype=np.float32)
    k = min(max(1, top_k), len(pool_mat))
    sims = query_mat @ pool_mat.T
    if k == 1:
        return np.max(sims, axis=1).astype(np.float32)
    part = np.partition(sims, -k, axis=1)[:, -k:]
    return np.mean(part, axis=1).astype(np.float32)


def _loo_topk_mean_sim(
    vecs: np.ndarray,
    pool_mat: np.ndarray,
    y_true: np.ndarray,
    target_class: int,
    top_k: int,
) -> np.ndarray:
    """Strict self-excluding k-NN similarity when pool_mat is built from class rows."""
    n = len(vecs)
    if len(pool_mat) == 0 or n == 0:
        return np.zeros((n,), dtype=np.float32)
    sims = vecs @ pool_mat.T
    same_mask = y_true == target_class
    same_indices = np.flatnonzero(same_mask)
    if len(same_indices) != len(pool_mat):
        return _topk_mean_sim(vecs, pool_mat, top_k)

    # Mask diagonal entries belonging to the row's own vector in pool_mat
    for col_idx, row_idx in enumerate(same_indices):
        sims[row_idx, col_idx] = -2.0

    valid_k = np.where(same_mask, min(top_k, max(1, len(pool_mat) - 1)), min(top_k, len(pool_mat)))
    out = np.zeros((n,), dtype=np.float32)
    for row_idx in range(n):
        k = max(1, int(valid_k[row_idx]))
        row_sims = sims[row_idx]
        if k == 1:
            out[row_idx] = float(np.max(row_sims))
        else:
            part = np.partition(row_sims, -k)[-k:]
            out[row_idx] = float(np.mean(part))
    return out


def _fit_prototypes(vecs: np.ndarray, n_clusters: int = 32) -> np.ndarray:
    if len(vecs) == 0:
        return vecs.astype(np.float32)
    k = min(n_clusters, len(vecs))
    if k == len(vecs):
        return _l2_normalize_rows(vecs.astype(np.float32))
    km = MiniBatchKMeans(
        n_clusters=k,
        batch_size=min(256, len(vecs)),
        n_init=10,
        random_state=42,
    )
    km.fit(vecs)
    return _l2_normalize_rows(km.cluster_centers_.astype(np.float32))


def _quantize_unit_rows_int8(mat: np.ndarray, scale: float = 127.0) -> np.ndarray:
    """Quantize L2-normalized rows in [-1, 1] into int8 [-127, 127]."""
    if len(mat) == 0:
        return np.zeros(mat.shape, dtype=np.int8)
    scaled = np.clip(np.round(mat * scale), -127, 127)
    return scaled.astype(np.int8)


def _dequantize_rows(mat_i8: np.ndarray, scale: float = 127.0) -> np.ndarray:
    """Dequantize int8 rows using fixed scale to match browser dot product 1:1."""
    if len(mat_i8) == 0:
        return mat_i8.astype(np.float32)
    return (mat_i8.astype(np.float32) / scale).astype(np.float32)


def _extract_corpus_lexicon(
    clean_texts: list[str],
    keep_whitelist: set[str],
    max_nouns: int = 2000,
    max_non_nouns: int = 1200,
) -> tuple[list[str], list[str]]:
    noun_counts: Counter[str] = Counter()
    non_noun_counts: Counter[str] = Counter()
    noun_tags = ("n", "nr", "ns", "nt", "nz", "nw", "eng")

    for text in clean_texts:
        for word, flag in pseg.cut(text):
            w = word.strip()
            if len(w) <= 1 or w in keep_whitelist:
                continue
            is_noun = (
                w.isascii() and any(ch.isalpha() for ch in w)
            ) or any(flag.startswith(t) for t in noun_tags)
            if is_noun:
                noun_counts[w] += 1
            else:
                non_noun_counts[w] += 1

    corpus_nouns = [
        w
        for w, cnt in noun_counts.most_common(max_nouns)
        if cnt >= 2 and non_noun_counts[w] <= cnt
    ]
    corpus_non_nouns = [
        w
        for w, cnt in non_noun_counts.most_common(max_non_nouns)
        if cnt >= 2 and noun_counts[w] < cnt
    ]
    return corpus_nouns, corpus_non_nouns


def mask_text_deterministic(
    clean_text: str,
    corpus_nouns: set[str],
    corpus_non_nouns: set[str],
    keep_whitelist: set[str],
    title_words: set[str] | None = None,
) -> str:
    """Deterministic greedy RMM structural masker aligned 1:1 with JS engine."""
    if not clean_text:
        return ""
    text = re.sub(r"\[[^\]]{1,12}\]", "[E]", clean_text)
    tokens: list[str] = []
    out_parts: list[str] = []

    idx = 0
    n = len(text)
    max_w_len = 8
    while idx < n:
        ch = text[idx]
        if ch.isascii() and (ch.isalnum() or ch in "-_."):
            j = idx + 1
            while j < n and text[j].isascii() and (text[j].isalnum() or text[j] in "-_."):
                j += 1
            word = text[idx:j]
            tokens.append(word)
            idx = j
            continue

        matched: str | None = None
        for span in range(min(max_w_len, n - idx), 1, -1):
            cand = text[idx : idx + span]
            if cand in corpus_nouns or cand in corpus_non_nouns or cand in keep_whitelist or (
                title_words and cand in title_words
            ):
                matched = cand
                break
        if matched is not None:
            tokens.append(matched)
            idx += len(matched)
        else:
            tokens.append(ch)
            idx += 1

    # Merge contiguous single chars only through jieba fallback if needed, or mask per matched word
    for tok in tokens:
        if len(tok) > 1 and (
            (tok.isascii() and any(c.isalpha() for c in tok))
            or tok in corpus_nouns
            or (title_words and tok in title_words and tok not in keep_whitelist)
        ):
            if tok in keep_whitelist or tok in corpus_non_nouns:
                out_parts.append(tok)
            elif not out_parts or out_parts[-1] != "[N]":
                out_parts.append("[N]")
        else:
            out_parts.append(tok)
    return "".join(out_parts)


def _resolve_model_dir(model_source: Path | str | None) -> Path:
    """Locate local Model2Vec directory or download snapshot from HF Hub."""
    default_local = PROJECT_ROOT / "data" / "models" / "ritrieve-zh-v1-m2v"
    default_repo = "bili-whale-filter/ritrieve-zh-v1-m2v"

    if model_source is not None:
        cand = resolve_project_path(model_source)
        if (cand / "model.safetensors").exists() and (cand / "tokenizer.json").exists():
            return cand
    if (default_local / "model.safetensors").exists() and (default_local / "tokenizer.json").exists():
        return default_local

    repo_id = str(model_source or default_repo)
    from huggingface_hub import snapshot_download

    try:
        return Path(snapshot_download(repo_id=repo_id, local_files_only=True))
    except Exception:
        return Path(snapshot_download(repo_id=repo_id, local_files_only=False))


def _compute_video_features(
    videos_by_bvid: dict[str, Any],
    comments: list[Any],
    content_vecs: np.ndarray,
    emb_f32: np.ndarray,
    vocab: dict[str, int],
    unk_id: int,
    emb_cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute s_meta, s_sub_global, s_spread, has_subtitle for all comments using F16->F32 WordPiece."""
    chunk_chars = int(emb_cfg.get("subtitle_chunk_chars", 300))
    max_chunks = int(emb_cfg.get("max_subtitle_chunks", 24))

    needed_bvids = sorted({c.bvid for c in comments if c.bvid in videos_by_bvid})
    video_ctx: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, bool]] = {}

    if needed_bvids:
        flat_docs: list[str] = []
        slices: list[tuple[str, int, int, int]] = []
        for bvid in needed_bvids:
            v = videos_by_bvid[bvid]
            m_idx = len(flat_docs)
            flat_docs.append(build_video_meta_text(v))
            sub_chunks = split_subtitle_chunks(
                v.subtitle_text or "", chunk_chars=chunk_chars, max_chunks=max_chunks
            )
            c_start = len(flat_docs)
            flat_docs.extend(sub_chunks)
            slices.append((bvid, m_idx, c_start, len(sub_chunks)))

        doc_vecs = encode_with_wordpiece_f32(flat_docs, emb_f32, vocab, unk_id=unk_id)
        for bvid, m_idx, c_start, n_chunks in slices:
            meta_vec = doc_vecs[m_idx]
            if n_chunks > 0:
                chunk_vecs = doc_vecs[c_start : c_start + n_chunks]
                raw_mean = np.mean(chunk_vecs, axis=0)
                norm = float(np.linalg.norm(raw_mean))
                sub_global = (
                    (raw_mean / norm).astype(np.float32) if norm > 1e-12 else raw_mean
                )
                video_ctx[bvid] = (meta_vec, sub_global, chunk_vecs, True)
            else:
                empty_chunks = np.zeros((0, emb_f32.shape[1]), dtype=np.float32)
                empty_sub = np.zeros((emb_f32.shape[1],), dtype=np.float32)
                video_ctx[bvid] = (meta_vec, empty_sub, empty_chunks, False)

    n = len(comments)
    s_meta = np.zeros(n, dtype=np.float32)
    s_sub_global = np.zeros(n, dtype=np.float32)
    s_spread = np.zeros(n, dtype=np.float32)
    has_subtitle = np.zeros(n, dtype=np.float32)

    for idx, c in enumerate(comments):
        ctx = video_ctx.get(c.bvid)
        if ctx is None:
            continue
        meta_vec, sub_global, chunk_vecs, has_sub = ctx
        cv = content_vecs[idx]
        s_meta[idx] = float(cv @ meta_vec)
        if has_sub and len(chunk_vecs) > 0:
            s_sub_global[idx] = float(cv @ sub_global)
            s_spread[idx] = float(np.mean((chunk_vecs @ cv) > 0.30))
            has_subtitle[idx] = 1.0

    return s_meta, s_sub_global, s_spread, has_subtitle


def _scrub_for_public_corpus(text: str) -> str:
    return _MENTION_RE.sub("", text or "").strip()


def _write_hf_dataset_card(
    card_path: Path,
    metadata: dict[str, Any],
    corpus_rows: int,
) -> None:
    m = metadata["cv_metrics"]
    th = metadata["thresholds"]
    lines = [
        "---",
        "license: mit",
        "language:",
        "- zh",
        "task_categories:",
        "- text-classification",
        "pretty_name: Bilibili Whale Filter Standard Feature Pool & Corpus",
        "---",
        "",
        "# Bilibili Whale Filter Standard Assets (`bili-whale-filter-data`)",
        "",
        "This dataset contains standard-format, privacy-scrubbed calibration artifacts and feature corpus",
        "for [`bili-whale-filter`](https://github.com/bili-whale-filter/bili-whale-filter).",
        "",
        "## Files",
        "",
        "- `pool.safetensors`: Dual-view whitened vector pool (`mean_s`, `mean_c`, and `pos_struct`/`neg_struct`/`pos_content`/`neg_content` or `proto_*`). Contains **zero raw comment text, zero user IDs, zero video IDs, and zero usernames**.",
        "- `metadata.json`: Feature Z-score statistics, Stage-1/Stage-2 logistic regression parameters, probability thresholds, corpus nouns, and 5-fold OOF metrics.",
        f"- `corpus.jsonl`: Desensitized text + scalar features (`clean_content`, `masked_content`, `label`, scalar coupling features; `{corpus_rows}` rows, stripped of `rpid`, `bvid`, `uname`, and `@mentions`).",
        "",
        "## Summary",
        "",
        f"- Version: `{metadata['version']}`",
        f"- Pool Mode: `{metadata['pool_mode']}` (`dim={metadata['dim']}`, pos={metadata['n_pos']}, neg={metadata['n_neg']})",
        f"- Stage-1 5-Fold OOF: `AUC={m['roc_auc']:.4f}`, `F1={m['f1']:.4f}`, `FPR={m['fpr']*100:.2f}%`",
        f"- Calibrated Thresholds: `tau_low={th['tau_low']}`, `tau_opt={th['tau_opt']}`, `tau_strict={th['tau_strict']}`",
    ]
    card_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_hf_token_env() -> None:
    if os.environ.get("HF_TOKEN"):
        return
    for candidate in (PROJECT_ROOT / "HF_token.env", PROJECT_ROOT / ".env"):
        if candidate.exists():
            for line in candidate.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                if s.startswith("HF_TOKEN="):
                    val = s.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        os.environ["HF_TOKEN"] = val
                        return
                elif "=" not in s:
                    os.environ["HF_TOKEN"] = s
                    return


def build_userscript_bundle(
    output_dir: Path | str = PROJECT_ROOT / "dist",
    model_dir: Path | str | None = PROJECT_ROOT / "data" / "models" / "ritrieve-zh-v1-m2v",
    db_path: Path | str = PROJECT_ROOT / "data" / "storage.db",
    pool_mode: str = "full_int8",
    hf_repo: str | None = None,
    push_hf: bool = False,
    export_corpus: bool = True,
) -> dict[str, Any]:
    """Calibrate dual-stage hybrid LR and export standard Safetensors/JSON/JSONL assets."""
    if pool_mode not in ("full_int8", "proto_f32"):
        raise ValueError(f"Unsupported pool_mode '{pool_mode}'. Expected 'full_int8' or 'proto_f32'.")

    t0 = time.perf_counter()
    out_dir = resolve_project_path(output_dir)
    dataset_dir = out_dir / "hf_dataset"
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    resolved_model_dir = _resolve_model_dir(model_dir)
    settings = load_settings()
    rules = load_anchor_rules()
    cleaner = TextCleaner(rules)
    emb_cfg = settings.get("embedding", {})
    det_cfg = settings.get("detector", {})
    base_model_repo = str(emb_cfg.get("m2v_model_name_or_path", "bili-whale-filter/ritrieve-zh-v1-m2v"))
    dataset_repo = str(
        hf_repo or settings.get("huggingface", {}).get("dataset_repo", "bili-whale-filter/bili-whale-filter-data")
    )

    tok_json = json.loads((resolved_model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    vocab: dict[str, int] = tok_json["model"]["vocab"]
    unk_token = tok_json["model"].get("unk_token", "[UNK]")
    unk_id = int(vocab.get(unk_token, 100))

    with safe_open(resolved_model_dir / "model.safetensors", framework="numpy") as f:
        emb_f16 = f.get_tensor("embeddings")
    emb_f32 = emb_f16.astype(np.float32)
    dim = int(emb_f32.shape[1])

    db = StorageDB(resolve_project_path(db_path))
    pos_comments = db.get_comments(label=1, exclude_discarded=True)
    neg_comments = db.get_comments(label=0, exclude_discarded=True)
    if not pos_comments or not neg_comments:
        raise RuntimeError(
            f"SQLite `{db_path}` lacks labeled positive ({len(pos_comments)}) or negative ({len(neg_comments)}) comments."
        )

    videos = db.get_all_videos(infected_only=False)
    videos_by_bvid = {v.bvid: v for v in videos}

    all_comments = pos_comments + neg_comments
    y = np.array([1] * len(pos_comments) + [0] * len(neg_comments), dtype=np.int32)
    clean_texts = [cleaner.clean(c.raw_content) or c.clean_content for c in all_comments]
    raw_texts = [c.raw_content for c in all_comments]

    keep_whitelist = set(
        rules.get("structural_masking", {}).get("keep_words_whitelist", [])
    )
    corpus_nouns_list, corpus_non_nouns_list = _extract_corpus_lexicon(
        clean_texts, keep_whitelist=keep_whitelist
    )
    corpus_nouns_set = set(corpus_nouns_list)
    corpus_non_nouns_set = set(corpus_non_nouns_list)

    masked_texts: list[str] = []
    for c, ct in zip(all_comments, clean_texts, strict=True):
        v = videos_by_bvid.get(c.bvid)
        title_words = (
            {w.strip() for w in jieba.lcut(v.title) if len(w.strip()) > 1}
            if v and v.title
            else None
        )
        masked_texts.append(
            c.masked_content
            or mask_text_deterministic(
                ct,
                corpus_nouns=corpus_nouns_set,
                corpus_non_nouns=corpus_non_nouns_set,
                keep_whitelist=keep_whitelist,
                title_words=title_words,
            )
        )

    struct_vecs = encode_with_wordpiece_f32(masked_texts, emb_f32, vocab, unk_id=unk_id)
    content_vecs = encode_with_wordpiece_f32(clean_texts, emb_f32, vocab, unk_id=unk_id)

    n_pos = len(pos_comments)
    pos_struct_raw, neg_struct_raw = struct_vecs[:n_pos], struct_vecs[n_pos:]
    pos_content_raw, neg_content_raw = content_vecs[:n_pos], content_vecs[n_pos:]

    mean_s = np.mean(np.vstack([pos_struct_raw, neg_struct_raw]), axis=0).astype(np.float32)
    mean_c = np.mean(np.vstack([pos_content_raw, neg_content_raw]), axis=0).astype(np.float32)

    ws_pos_f32 = _apply_mean_centering(pos_struct_raw, mean_s)
    ws_neg_f32 = _apply_mean_centering(neg_struct_raw, mean_s)
    wc_pos_f32 = _apply_mean_centering(pos_content_raw, mean_c)
    wc_neg_f32 = _apply_mean_centering(neg_content_raw, mean_c)

    ws_all = _apply_mean_centering(struct_vecs, mean_s)
    wc_all = _apply_mean_centering(content_vecs, mean_c)

    alpha = float(det_cfg.get("contrastive_alpha", 0.85))
    quant_scale = 127.0
    if pool_mode == "full_int8":
        top_k = min(15, max(1, min(len(ws_pos_f32) - 1, len(ws_neg_f32) - 1)))
        pos_s_i8 = _quantize_unit_rows_int8(ws_pos_f32, quant_scale)
        neg_s_i8 = _quantize_unit_rows_int8(ws_neg_f32, quant_scale)
        pos_c_i8 = _quantize_unit_rows_int8(wc_pos_f32, quant_scale)
        neg_c_i8 = _quantize_unit_rows_int8(wc_neg_f32, quant_scale)

        sim_s_pos = _loo_topk_mean_sim(ws_all, _dequantize_rows(pos_s_i8, quant_scale), y, 1, top_k)
        sim_s_neg = _loo_topk_mean_sim(ws_all, _dequantize_rows(neg_s_i8, quant_scale), y, 0, top_k)
        sim_c_pos = _loo_topk_mean_sim(wc_all, _dequantize_rows(pos_c_i8, quant_scale), y, 1, top_k)
        sim_c_neg = _loo_topk_mean_sim(wc_all, _dequantize_rows(neg_c_i8, quant_scale), y, 0, top_k)

        pool_tensors: dict[str, np.ndarray] = {
            "mean_s": mean_s.astype(np.float32),
            "mean_c": mean_c.astype(np.float32),
            "pos_struct": pos_s_i8,
            "neg_struct": neg_s_i8,
            "pos_content": pos_c_i8,
            "neg_content": neg_c_i8,
        }
    else:
        n_proto = 32
        proto_s_pos = _fit_prototypes(ws_pos_f32, n_clusters=n_proto)
        proto_s_neg = _fit_prototypes(ws_neg_f32, n_clusters=n_proto)
        proto_c_pos = _fit_prototypes(wc_pos_f32, n_clusters=n_proto)
        proto_c_neg = _fit_prototypes(wc_neg_f32, n_clusters=n_proto)
        top_k = min(5, max(1, min(len(proto_s_pos), len(proto_s_neg))))

        sim_s_pos = _topk_mean_sim(ws_all, proto_s_pos, top_k)
        sim_s_neg = _topk_mean_sim(ws_all, proto_s_neg, top_k)
        sim_c_pos = _topk_mean_sim(wc_all, proto_c_pos, top_k)
        sim_c_neg = _topk_mean_sim(wc_all, proto_c_neg, top_k)

        pool_tensors = {
            "mean_s": mean_s.astype(np.float32),
            "mean_c": mean_c.astype(np.float32),
            "proto_s_pos": proto_s_pos.astype(np.float32),
            "proto_s_neg": proto_s_neg.astype(np.float32),
            "proto_c_pos": proto_c_pos.astype(np.float32),
            "proto_c_neg": proto_c_neg.astype(np.float32),
        }

    delta_struct = (sim_s_pos - alpha * sim_s_neg).astype(np.float32)
    delta_content = (sim_c_pos - alpha * sim_c_neg).astype(np.float32)

    s_rhetoric = np.array(
        [compute_ai_rhetoric_score(ct, rt) for ct, rt in zip(clean_texts, raw_texts, strict=True)],
        dtype=np.float32,
    )
    s_punct = np.array([compute_punctuation_norm_score(ct) for ct in clean_texts], dtype=np.float32)
    s_meta, s_sub_global, s_spread, has_sub = _compute_video_features(
        videos_by_bvid=videos_by_bvid,
        comments=all_comments,
        content_vecs=content_vecs,
        emb_f32=emb_f32,
        vocab=vocab,
        unk_id=unk_id,
        emb_cfg=emb_cfg,
    )
    has_meta = np.array(
        [1.0 if (c.bvid in videos_by_bvid and videos_by_bvid[c.bvid].title) else 0.0 for c in all_comments],
        dtype=np.float32,
    )

    stage1_features = [
        "delta_struct",
        "delta_content",
        "s_rhetoric",
        "s_punct",
        "s_meta",
        "has_meta",
    ]
    x_s1_raw = np.column_stack(
        [delta_struct, delta_content, s_rhetoric, s_punct, s_meta, has_meta]
    ).astype(np.float32)

    clf_s1, feature_stats_s1, oof_s1 = fit_standardized_oof_logistic_regression(
        x_s1_raw, y, stage1_features
    )
    thresholds, m_s1 = calibrate_low_fpr_thresholds(y, oof_s1)

    stage2_features = [
        "delta_struct",
        "delta_content",
        "s_rhetoric",
        "s_punct",
        "s_meta",
        "s_sub_global",
        "s_spread",
    ]
    sub_mask = has_sub > 0.5
    n_sub = int(np.sum(sub_mask))
    if n_sub >= 12 and len(np.unique(y[sub_mask])) >= 2:
        x_s2_raw = np.column_stack(
            [delta_struct, delta_content, s_rhetoric, s_punct, s_meta, s_sub_global, s_spread]
        )[sub_mask].astype(np.float32)
        y_s2 = y[sub_mask]
        clf_s2, stats_s2, oof_s2 = fit_standardized_oof_logistic_regression(
            x_s2_raw, y_s2, stage2_features
        )
        _, m_s2 = calibrate_low_fpr_thresholds(y_s2, oof_s2)
    else:
        clf_s2 = clf_s1
        stats_s2 = feature_stats_s1
        m_s2 = {
            "roc_auc": m_s1["roc_auc"],
            "f1": m_s1["f1"],
            "fpr": m_s1["fpr"],
        }

    feature_stats = dict(feature_stats_s1)
    for k in ("s_sub_global", "s_spread"):
        if k in stats_s2:
            feature_stats[k] = stats_s2[k]
        else:
            feature_stats[k] = {"mean": 0.0, "std": 1.0}

    stage1_lr = {
        "features": stage1_features,
        "weights": [round(float(w), 6) for w in clf_s1.coef_[0]],
        "bias": round(float(clf_s1.intercept_[0]), 6),
    }
    stage2_lr = {
        "features": stage2_features if len(clf_s2.coef_[0]) == len(stage2_features) else stage1_features,
        "weights": [round(float(w), 6) for w in clf_s2.coef_[0]],
        "bias": round(float(clf_s2.intercept_[0]), 6),
    }

    cv_metrics = {
        **m_s1,
        "n_with_subtitle": n_sub,
        "stage2_roc_auc": m_s2["roc_auc"],
        "stage2_f1": m_s2["f1"],
        "stage2_fpr": m_s2["fpr"],
    }

    pool_path = dataset_dir / "pool.safetensors"
    save_file(pool_tensors, str(pool_path))
    pool_bytes = pool_path.stat().st_size

    now_utc = datetime.now(timezone.utc)
    version_tag = now_utc.strftime("v2.%Y%m%d.%H%M%S")
    metadata = {
        "schema_version": 2,
        "version": version_tag,
        "created_at": now_utc.isoformat(),
        "base_model_repo": base_model_repo,
        "dataset_repo": dataset_repo,
        "pool_mode": pool_mode,
        "dim": dim,
        "n_pos": int(n_pos),
        "n_neg": int(len(neg_comments)),
        "top_k": int(top_k),
        "contrastive_alpha": alpha,
        "pool_quant_scale": quant_scale,
        "thresholds": thresholds,
        "feature_stats": feature_stats,
        "stage1_lr": stage1_lr,
        "stage2_lr": stage2_lr,
        "corpus_nouns": corpus_nouns_list,
        "corpus_non_nouns": corpus_non_nouns_list,
        "cv_metrics": cv_metrics,
    }
    metadata_path = dataset_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    corpus_path: Path | None = None
    corpus_rows = 0
    if export_corpus:
        corpus_path = dataset_dir / "corpus.jsonl"
        with corpus_path.open("w", encoding="utf-8") as cf:
            for idx in range(len(all_comments)):
                row = {
                    "clean_content": _scrub_for_public_corpus(clean_texts[idx]),
                    "masked_content": _scrub_for_public_corpus(masked_texts[idx]),
                    "label": int(y[idx]),
                    "s_rhetoric": round(float(s_rhetoric[idx]), 4),
                    "s_punct": round(float(s_punct[idx]), 4),
                    "s_meta": round(float(s_meta[idx]), 4),
                    "s_sub_global": round(float(s_sub_global[idx]), 4),
                    "s_spread": round(float(s_spread[idx]), 4),
                    "has_subtitle": int(has_sub[idx] > 0.5),
                }
                cf.write(json.dumps(row, ensure_ascii=False) + "\n")
                corpus_rows += 1

    _write_hf_dataset_card(dataset_dir / "README.md", metadata, corpus_rows)

    userscript_src = PROJECT_ROOT / "userscript" / "bili-whale-filter.user.js"
    userscript_synced = False
    if userscript_src.exists():
        shutil.copy2(userscript_src, out_dir / "bili-whale-filter.user.js")
        userscript_synced = True

    rules_src = PROJECT_ROOT / "config" / "anchor_rules.json"
    rules_synced = False
    if rules_src.exists():
        shutil.copy2(rules_src, out_dir / "anchor_rules.json")
        rules_synced = True

    hf_pushed: str | None = None
    if push_hf:
        _load_hf_token_env()
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=dataset_repo, repo_type="dataset", exist_ok=True)
        api.upload_folder(
            folder_path=str(dataset_dir),
            repo_id=dataset_repo,
            repo_type="dataset",
            commit_message=f"Publish {version_tag} ({pool_mode}, n_pos={n_pos}, n_neg={len(neg_comments)})",
        )
        hf_pushed = dataset_repo

    report = {
        "schema_version": 2,
        "version": version_tag,
        "pool_mode": pool_mode,
        "dataset_dir": str(dataset_dir),
        "pool_safetensors_path": str(pool_path),
        "pool_bytes": pool_bytes,
        "pool_mb": round(pool_bytes / (1024 * 1024), 3),
        "metadata_path": str(metadata_path),
        "corpus_jsonl_path": str(corpus_path) if corpus_path else None,
        "corpus_rows": corpus_rows,
        "userscript_synced": userscript_synced,
        "rules_synced": rules_synced,
        "hf_pushed": hf_pushed,
        "vocab_size": len(vocab),
        "dim": dim,
        "corpus_nouns_count": len(corpus_nouns_list),
        "corpus_non_nouns_count": len(corpus_non_nouns_list),
        "thresholds": thresholds,
        "cv_metrics": cv_metrics,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    reports_dir = PROJECT_ROOT / "data" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "userscript_bundle_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export standard Safetensors/JSON/JSONL assets for Bilibili Whale Filter."
    )
    parser.add_argument("--output-dir", default="dist", help="Output directory (default: dist)")
    parser.add_argument(
        "--model-dir",
        default="data/models/ritrieve-zh-v1-m2v",
        help="Model2Vec local directory or HF Repo ID",
    )
    parser.add_argument("--db-path", default="data/storage.db", help="SQLite DB path")
    parser.add_argument(
        "--pool-mode",
        choices=["full_int8", "proto_f32"],
        default="full_int8",
        help="Vector pool storage mode (default: full_int8)",
    )
    parser.add_argument("--hf-repo", default=None, help="Target HF Dataset repo ID")
    parser.add_argument("--push-hf", action="store_true", help="Upload dataset folder to Hugging Face")
    parser.add_argument("--no-corpus", action="store_true", help="Skip exporting corpus.jsonl")
    args = parser.parse_args()

    res = build_userscript_bundle(
        output_dir=args.output_dir,
        model_dir=args.model_dir,
        db_path=args.db_path,
        pool_mode=args.pool_mode,
        hf_repo=args.hf_repo,
        push_hf=args.push_hf,
        export_corpus=not args.no_corpus,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
