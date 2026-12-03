"""Offline calibration and Hugging Face standard-asset exporter for Bilibili Whale Filter.

Produces pure open JSON assets (no `pool.safetensors`, zero custom binary protocols) under
`<output-dir>/hf_dataset/`:
- `metadata.json`: `schema_version: 1` standard tier (`standard`, full vocab + co-page calibration)
- `metadata_compact_1k.json`: optional compact 1K vocab tier (`compact_1k`)
- `corpus.jsonl`: desensitized text & scalar-feature research corpus (no rpid, bvid, mid, uname, @mentions)
- `README.md`: Hugging Face dataset card

Also syncs `userscript/bili-whale-filter.user.js` & `config/anchor_rules.json` into `<output-dir>/`
for local testing, and supports `--push-hf` upload via `huggingface_hub`.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import sqlite3
import sys
import time
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import jieba.posseg as pseg
import numpy as np
from safetensors import safe_open
from sklearn.exceptions import ConvergenceWarning

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_anchor_rules, load_settings, resolve_project_path
from src.detector.edge_v1 import (
    EDGE_COMPACT_1K_SPEC,
    EDGE_STANDARD_SPEC,
    EdgeTierSpec,
    build_base_scalars,
    compute_cluster_eff_len,
    extract_cluster_char_set,
    preprocess_char_atom_num,
    train_edge_v1_tier,
)
from src.embedding.base import build_video_meta_text
from src.embedding.wordpiece import encode_with_wordpiece_f32
from src.preprocessing.cleaner import TextCleaner
from src.preprocessing.masker import StructuralMasker
from src.storage import CommentRecord, StorageDB, VideoRecord


def _extract_corpus_lexicon(
    clean_texts: list[str],
    keep_whitelist: set[str],
    max_nouns: int = 2000,
    max_non_nouns: int = 1200,
) -> tuple[list[str], list[str]]:
    """Extract fallback RMM lexicon for browsers before `jieba-wasm` finishes loading."""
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


def _resolve_model_dir(model_source: Path | str | None) -> Path:
    """Locate local Model2Vec directory or download snapshot from HF Hub."""
    default_local = PROJECT_ROOT / "data" / "models" / "ritrieve-zh-v1-m2v"
    default_repo = "bili-whale-filter/ritrieve-zh-v1-m2v"
    cleaned_source = str(model_source).strip() if model_source is not None else ""

    if cleaned_source:
        cand = resolve_project_path(cleaned_source)
        if (cand / "model.safetensors").exists() and (cand / "tokenizer.json").exists():
            return cand
    if (default_local / "model.safetensors").exists() and (default_local / "tokenizer.json").exists():
        return default_local

    repo_id = cleaned_source or default_repo
    from huggingface_hub import snapshot_download

    try:
        return Path(snapshot_download(repo_id=repo_id, local_files_only=True))
    except Exception:
        return Path(snapshot_download(repo_id=repo_id, local_files_only=False))


def _scrub_for_public_corpus(text: str) -> str:
    return TextCleaner.strip_mentions(text or "").strip()


def _load_non_discarded_pools(
    db_path: Path,
    allowed_bvids: set[str],
) -> tuple[list[CommentRecord], dict[str, list[CommentRecord]], dict[str, list[CommentRecord]]]:
    """Load ALL `label != -2` comments for `allowed_bvids` into `like_desc` & `ctime_desc` pools."""
    if not allowed_bvids:
        return [], {}, {}

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    sorted_bvids = sorted(allowed_bvids)
    placeholders = ",".join(["?"] * len(sorted_bvids))
    sql = f"SELECT * FROM comments WHERE label != -2 AND bvid IN ({placeholders}) ORDER BY rpid ASC"
    all_rows: list[CommentRecord] = []
    for row in conn.execute(sql, sorted_bvids):
        all_rows.append(
            CommentRecord(
                rpid=int(row["rpid"]),
                bvid=str(row["bvid"]),
                aid=int(row["aid"]),
                mid=int(row["mid"]),
                uname=str(row["uname"] or ""),
                user_level=int(row["user_level"]),
                like_count=int(row["like_count"]),
                ctime=int(row["ctime"]),
                raw_content=str(row["raw_content"] or ""),
                clean_content=str(row["clean_content"] or ""),
                masked_content=str(row["masked_content"] or ""),
                label=int(row["label"]),
                label_source=str(row["label_source"] or "unlabeled"),
                reviewed=int(row["reviewed"]) if "reviewed" in row.keys() else 0,
                features=json.loads(row["features_json"]) if row["features_json"] else {},
                created_at=int(row["created_at"]),
            )
        )
    conn.close()

    by_bvid: dict[str, list[CommentRecord]] = {b: [] for b in sorted_bvids}
    for rec in all_rows:
        by_bvid[rec.bvid].append(rec)

    like_by_bvid: dict[str, list[CommentRecord]] = {}
    time_by_bvid: dict[str, list[CommentRecord]] = {}
    for bvid, clist in by_bvid.items():
        like_by_bvid[bvid] = sorted(clist, key=lambda c: (-c.like_count, -c.ctime, c.rpid))
        time_by_bvid[bvid] = sorted(clist, key=lambda c: (-c.ctime, -c.rpid))

    return all_rows, like_by_bvid, time_by_bvid


def _write_hf_dataset_card(
    card_path: Path,
    metadata: dict[str, Any],
    compact_meta: dict[str, Any] | None,
    meta_gz_kb: float,
    compact_gz_kb: float | None,
    corpus_rows: int,
) -> None:
    """Write a bilingual Hugging Face Dataset Card (`README.md`) for exported assets."""
    m = metadata["cv_metrics"]
    p1_m = m["pass1_oof"]
    th1 = metadata["pass1_thresholds"]
    th2 = metadata["thresholds"]
    base_model_repo = str(metadata.get("base_model_repo") or "bili-whale-filter/ritrieve-zh-v1-m2v")
    dataset_repo = str(metadata.get("dataset_repo") or "bili-whale-filter/bili-whale-filter-data")
    project_url = "https://github.com/bili-whale-filter/bili-whale-filter"
    base_model_url = f"https://huggingface.co/{base_model_repo}"
    verified_scope = "Reviewed-only (`reviewed=1`)" if metadata.get("verified_only", True) else "All labeled (`reviewed=0/1`)"
    verified_scope_zh = "仅人工复核锁定样本（`reviewed=1`）" if metadata.get("verified_only", True) else "包含未复核样本（`reviewed=0/1`）"

    files_lines = [
        (
            f"- `metadata.json`: Standard `schema_version: 1` classifier (`{metadata['edge_tier']}`, vocab={m['vocab_size']}, ~`{meta_gz_kb:.1f} KB` gzip) containing Stage-1 linear/char-ngram weights and Stage-2 co-page clustering re-scoring weights. Contains **zero raw comment text, zero user IDs, zero video IDs, and zero usernames**.\n"
            f"  标准版 `schema_version: 1` 分类器权重（vocab={m['vocab_size']}，Gzip 约 `{meta_gz_kb:.1f} KB`），含单条初筛与同页聚合复判权重，**不含任何原始评论文本、用户 ID、视频 BV 号或用户名**。"
        ),
    ]
    if compact_meta is not None and compact_gz_kb is not None:
        cm = compact_meta["cv_metrics"]
        files_lines.append(
            f"- `metadata_compact_1k.json`: Compact 1K-vocab `schema_version: 1` classifier (`{compact_meta['edge_tier']}`, vocab={cm['vocab_size']}, ~`{compact_gz_kb:.1f} KB` gzip) for low-bandwidth browser use.\n"
            f"  轻量 1K 词表分类器（vocab={cm['vocab_size']}，Gzip 约 `{compact_gz_kb:.1f} KB`），适用于低带宽浏览器环境。"
        )
    if corpus_rows > 0:
        files_lines.append(
            f"- `corpus.jsonl`: Desensitized text + scalar features (`clean_content`, `masked_content`, `label`, `s_rhetoric`, `s_punct`, `s_meta`, `has_meta`; `{corpus_rows}` rows, stripped of `rpid`, `bvid`, `mid`, `uname`, and `@mentions`).\n"
            f"  脱敏语料与标量特征（共 `{corpus_rows}` 条；仅含清洗文本、`[N]` 骨架文本、标签及修辞/标点/元信息标量，已彻底去除 `rpid`、`bvid`、`mid`、`uname` 与 `@提及`）。"
        )

    privacy_corpus_note = (
        " In `corpus.jsonl`, comment IDs (`rpid`), video IDs (`bvid`, `aid`), user IDs (`mid`), usernames (`uname`), and `@mentions` have been stripped."
        if corpus_rows > 0
        else ""
    )

    lines = [
        "---",
        "license: mit",
        "language:",
        "- zh",
        "task_categories:",
        "- text-classification",
        "pretty_name: Bilibili Whale Filter Calibration Assets & Corpus",
        "tags:",
        "- bilibili",
        "- ai-generated-text-detection",
        "- text-classification",
        "- bili-whale-filter",
        "---",
        "",
        "# Bilibili Whale Filter Standard Assets (`bili-whale-filter-data`)",
        "",
        f"This dataset hosts pure-JSON (`schema_version: 1`) classifier calibration weights and a desensitized feature corpus for [`bili-whale-filter`]({project_url}), paired with the base static embedding model [`{base_model_repo}`]({base_model_url}).",
        "",
        f"本数据集为 [`bili-whale-filter`]({project_url}) 提供纯 JSON（`schema_version: 1`）轻量化分类模型权重与脱敏研究语料，需与静态词向量底模 [`{base_model_repo}`]({base_model_url}) 配套使用。",
        "",
        "## Architecture / 检测架构",
        "",
        "- **Pass-1 (Single-Comment Classifier / 单条文本初筛)**: Combines dual-view static embeddings (`Model2Vec`), `[N]`/`[NUM]`-masked char n-gram TF-IDF weights, and rhetoric/punctuation/video-meta scalars.",
        "- **Pass-2 (Co-Page Re-Scoring / 同页相似评论聚合复判)**: Re-scores long comments inside a local `K=30` page window (supporting both hot/like and latest/time sort orders) to catch paraphrased AI comment clusters while protecting high-like human originals.",
        "",
        "## Files / 文件清单",
        "",
        *files_lines,
        "",
        "## Summary & Offline CV Metrics / 构建摘要与交叉验证指标",
        "",
        f"- **Version / 版本**: `{metadata['version']}` (`schema_version={metadata['schema_version']}`, architecture=`{metadata['architecture']}`, generated_at=`{metadata.get('generated_at', '')}`)",
        f"- **Base Embedding Model / 配套词向量底模**: [`{base_model_repo}`]({base_model_url}) (`dim={metadata['dim']}`)",
        f"- **Training Pool / 训练样本池**: `n_videos={metadata['n_videos']}`, `n_pos={metadata['n_pos']}`, `n_neg={metadata['n_neg']}` (`sample_weight_mode={metadata['sample_weight_mode']}`, {verified_scope} / {verified_scope_zh})",
        f"- **Stage-1 5-Fold Group OOF**: `ROC-AUC={p1_m['roc_auc']:.4f}`, `PR-AUC={p1_m['pr_auc']:.4f}`, `Recall@FPR<=2%={p1_m['rec_fpr2']*100:.2f}%`",
        f"- **Co-Page Re-Score OOF**: `PR-AUC={m['pr_auc']:.4f}`, `Recall@FPR<=2%` (`like={m['pass2_oof_like']['rec_fpr2']*100:.2f}%` / `ctime={m['pass2_oof_ctime']['rec_fpr2']*100:.2f}%`)",
        f"- **Stage-1 Thresholds / 初筛阈值**: `tau_low={th1['tau_low']}`, `tau_opt={th1['tau_opt']}`, `tau_strict={th1['tau_strict']}`",
        f"- **Co-Page Thresholds / 复判阈值**: `tau_low={th2['tau_low']}`, `tau_opt={th2['tau_opt']}`, `tau_strict={th2['tau_strict']}`",
        "",
        "## Usage & Reproduction / 使用与复现方式",
        "",
        f"- **Browser Userscript / 油猴脚本自动加载**: Install [`userscript/bili-whale-filter.user.js`]({project_url}/raw/main/userscript/bili-whale-filter.user.js); it automatically fetches `metadata.json` (Standard) or `metadata_compact_1k.json` (Compact 1K) from Hugging Face (`hf-mirror.com` / `huggingface.co`) and caches it in `IndexedDB`.",
        "- **Local Build & Publish / 本地训练导出与推送**:",
        "",
        "```bash",
        f"python -m src.cli export-assets --version {metadata['version']} --hf-repo {dataset_repo} --push-hf",
        "```",
        "",
        "## Privacy, Desensitization & Intended Use / 隐私脱敏与使用边界声明",
        "",
        f"- **Privacy Scrubbing / 隐私保护**: All classifier files (`metadata.json`, `metadata_compact_1k.json`) contain only numerical weights and pruned character n-gram vocabularies.{privacy_corpus_note}",
        "- **Intended Use / 适用边界**: Released under the **MIT License** strictly for academic research, model reproducibility, and client-side filtering of automated AI summary comments. Do not use this dataset to target, harass, or identify individual users.",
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


def _write_compact_json_with_gzip_stats(path: Path, payload: dict[str, Any]) -> tuple[int, int]:
    raw_str = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
    raw_bytes = raw_str.encode("utf-8")
    path.write_bytes(raw_bytes)
    gz_bytes = gzip.compress(raw_bytes, compresslevel=9)
    return len(raw_bytes), len(gz_bytes)


def build_userscript_bundle(
    output_dir: Path | str = PROJECT_ROOT / "dist",
    model_dir: Path | str | None = PROJECT_ROOT / "data" / "models" / "ritrieve-zh-v1-m2v",
    db_path: Path | str = PROJECT_ROOT / "data" / "storage.db",
    version: str = "v0.2.0",
    hf_repo: str | None = None,
    push_hf: bool = False,
    export_corpus: bool = True,
    export_compact_1k: bool = True,
    verified_only: bool = True,
    allowed_bvids: set[str] | None = None,
    report_path: Path | str | None = None,
) -> dict[str, Any]:
    """Train Pass-1 + Pass-2 models and export pure JSON assets (`schema_version: 1`)."""
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    t0 = time.perf_counter()

    out_dir = resolve_project_path(output_dir)
    dataset_dir = out_dir / "hf_dataset"
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # Remove stale legacy pool.safetensors if present in target output directory
    stale_pool = dataset_dir / "pool.safetensors"
    if stale_pool.exists():
        stale_pool.unlink()

    resolved_model_dir = _resolve_model_dir(model_dir)
    resolved_db_path = resolve_project_path(db_path)
    settings = load_settings()
    rules = load_anchor_rules()
    cleaner = TextCleaner(rules)
    masker = StructuralMasker(rules)
    emb_cfg = settings.get("embedding", {})
    base_model_repo = (
        str(emb_cfg.get("m2v_model_name_or_path") or "").strip()
        or "bili-whale-filter/ritrieve-zh-v1-m2v"
    )
    dataset_repo = (
        str(hf_repo or "").strip()
        or str(settings.get("huggingface", {}).get("dataset_repo") or "").strip()
        or "bili-whale-filter/bili-whale-filter-data"
    )

    tok_json = json.loads((resolved_model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    vocab: dict[str, int] = tok_json["model"]["vocab"]
    unk_token = tok_json["model"].get("unk_token", "[UNK]")
    unk_id = int(vocab.get(unk_token, 100))

    with safe_open(resolved_model_dir / "model.safetensors", framework="numpy") as f:
        emb_f16 = f.get_tensor("embeddings")
    emb_f32 = emb_f16.astype(np.float32)
    dim = int(emb_f32.shape[1])

    db = StorageDB(resolved_db_path)
    pos_comments = db.get_comments(label=1, verified_only=verified_only, exclude_discarded=True)
    neg_comments = db.get_comments(label=0, verified_only=verified_only, exclude_discarded=True)
    if allowed_bvids is not None:
        pos_comments = [c for c in pos_comments if c.bvid in allowed_bvids]
        neg_comments = [c for c in neg_comments if c.bvid in allowed_bvids]

    pos_comments.sort(key=lambda c: c.rpid)
    neg_comments.sort(key=lambda c: c.rpid)

    if not pos_comments or not neg_comments:
        mode_hint = "reviewed=1" if verified_only else "labeled"
        raise RuntimeError(
            f"SQLite `{db_path}` lacks {mode_hint} positive ({len(pos_comments)}) "
            f"or negative ({len(neg_comments)}) comments."
        )

    tr_comments = pos_comments + neg_comments
    y_tr = np.array([1] * len(pos_comments) + [0] * len(neg_comments), dtype=np.int32)
    bvids_tr = np.array([c.bvid for c in tr_comments])
    tr_bvid_set = set(bvids_tr.tolist())

    videos = db.get_all_videos(infected_only=False)
    videos_by_bvid: dict[str, VideoRecord] = {v.bvid: v for v in videos}
    title_words_by_bvid: dict[str, set[str]] = {
        b: masker.extract_title_words(v.title) if v.title else set()
        for b, v in videos_by_bvid.items()
    }

    # Load ALL non-discarded comments (`label != -2`) in training videos for leak-free Pass-2 window pools
    pool_comments, pool_like_by_bvid, pool_time_by_bvid = _load_non_discarded_pools(
        resolved_db_path, tr_bvid_set
    )
    pool_rpid_to_pos = {c.rpid: i for i, c in enumerate(pool_comments)}

    # Prepare clean, repeat-collapsed, and deterministic masked texts ONCE for the full pool
    pool_clean_texts: list[str] = []
    pool_collapsed_texts: list[str] = []
    pool_masked_texts: list[str] = []
    for c in pool_comments:
        ct = cleaner.clean(c.raw_content) or c.clean_content or c.raw_content
        col_ct = TextCleaner.collapse_inline_repeats(ct)
        mt = c.masked_content or masker.mask_deterministic(ct, title_words_by_bvid.get(c.bvid))
        pool_clean_texts.append(ct)
        pool_collapsed_texts.append(col_ct)
        pool_masked_texts.append(mt)

    # Encode full pool ONCE with F16->F32 WordPiece
    rs_pool = encode_with_wordpiece_f32(
        [mt or ct for mt, ct in zip(pool_masked_texts, pool_clean_texts, strict=True)],
        emb_f32,
        vocab,
        unk_id=unk_id,
    )
    rc_pool = encode_with_wordpiece_f32(pool_clean_texts, emb_f32, vocab, unk_id=unk_id)
    rc_col_pool = encode_with_wordpiece_f32(pool_collapsed_texts, emb_f32, vocab, unk_id=unk_id)

    needed_bvids = sorted({c.bvid for c in pool_comments if c.bvid in videos_by_bvid})
    meta_vecs = (
        encode_with_wordpiece_f32(
            [build_video_meta_text(videos_by_bvid[b]) for b in needed_bvids],
            emb_f32,
            vocab,
            unk_id=unk_id,
        )
        if needed_bvids
        else np.zeros((0, dim), dtype=np.float32)
    )
    meta_map = {b: meta_vecs[i] for i, b in enumerate(needed_bvids)}

    s_meta_pool = np.array(
        [
            float(rc_pool[i] @ meta_map[c.bvid]) if c.bvid in meta_map else 0.0
            for i, c in enumerate(pool_comments)
        ],
        dtype=np.float32,
    )
    sc_pool = build_base_scalars(pool_comments, pool_clean_texts, videos_by_bvid, s_meta_pool)
    ch_pool = [
        preprocess_char_atom_num(mt or ct, use_num=True)
        for mt, ct in zip(pool_masked_texts, pool_clean_texts, strict=True)
    ]
    csets_pool = [extract_cluster_char_set(ct) for ct in pool_clean_texts]
    elens_pool = np.array([compute_cluster_eff_len(ct) for ct in pool_clean_texts], dtype=np.int32)
    likes_pool = np.array([float(max(0, c.like_count)) for c in pool_comments], dtype=np.float32)

    # Slice training rows directly from pool arrays (zero duplicate encoding)
    tr_pos_in_pool = np.array([pool_rpid_to_pos[c.rpid] for c in tr_comments], dtype=np.int32)
    rs_tr = rs_pool[tr_pos_in_pool]
    rc_tr = rc_pool[tr_pos_in_pool]
    sc_tr = sc_pool[tr_pos_in_pool]
    ch_tr = [ch_pool[int(i)] for i in tr_pos_in_pool]
    tr_clean_texts = [pool_clean_texts[int(i)] for i in tr_pos_in_pool]
    tr_masked_texts = [pool_masked_texts[int(i)] for i in tr_pos_in_pool]

    keep_whitelist = set(rules.get("structural_masking", {}).get("keep_words_whitelist", []))
    corpus_nouns_list, corpus_non_nouns_list = _extract_corpus_lexicon(
        tr_clean_texts, keep_whitelist=keep_whitelist, max_nouns=500, max_non_nouns=300
    )

    now_utc = datetime.now(timezone.utc)
    generated_at = now_utc.isoformat()

    def _build_metadata_doc(spec: EdgeTierSpec, *, include_lexicon: bool = True) -> dict[str, Any]:
        trained = train_edge_v1_tier(
            spec,
            tr_comments=tr_comments,
            rs_tr=rs_tr,
            rc_tr=rc_tr,
            sc_tr=sc_tr,
            ch_tr=ch_tr,
            y_tr=y_tr,
            bvids_tr=bvids_tr,
            pool_comments=pool_comments,
            pool_like_by_bvid=pool_like_by_bvid,
            pool_time_by_bvid=pool_time_by_bvid,
            rs_pool=rs_pool,
            rc_pool=rc_pool,
            rc_col_pool=rc_col_pool,
            sc_pool=sc_pool,
            ch_pool=ch_pool,
            csets_pool=csets_pool,
            elens_pool=elens_pool,
            likes_pool=likes_pool,
            check_calcv_fidelity=(spec.model_family == "linear_svc"),
        )
        return {
            "schema_version": 1,
            "version": str(version),
            "generated_at": generated_at,
            "base_model_repo": base_model_repo,
            "dataset_repo": dataset_repo,
            "architecture": "linear_copage_v1",
            "edge_tier": trained["edge_tier"],
            "dim": dim,
            "n_pos": int(len(pos_comments)),
            "n_neg": int(len(neg_comments)),
            "n_videos": int(len(tr_bvid_set)),
            "verified_only": bool(verified_only),
            "sample_weight_mode": spec.sw_mode,
            "corpus_nouns": corpus_nouns_list if include_lexicon else [],
            "corpus_non_nouns": corpus_non_nouns_list if include_lexicon else [],
            "mean_s": trained["mean_s"],
            "mean_c": trained["mean_c"],
            "pass1_linear": trained["pass1_linear"],
            "pass2_copage": trained["pass2_copage"],
            "pass1_thresholds": trained["pass1_thresholds"],
            "thresholds": trained["thresholds"],
            "stage2_sub_compat": trained["stage2_sub_compat"],
            "cv_metrics": trained["cv_metrics"],
        }

    primary_meta = _build_metadata_doc(EDGE_STANDARD_SPEC, include_lexicon=True)
    metadata_path = dataset_dir / "metadata.json"
    meta_bytes, meta_gz_bytes = _write_compact_json_with_gzip_stats(metadata_path, primary_meta)

    compact_meta: dict[str, Any] | None = None
    compact_path: Path | None = None
    compact_bytes = 0
    compact_gz_bytes = 0
    if export_compact_1k:
        compact_meta = _build_metadata_doc(EDGE_COMPACT_1K_SPEC, include_lexicon=False)
        compact_path = dataset_dir / "metadata_compact_1k.json"
        compact_bytes, compact_gz_bytes = _write_compact_json_with_gzip_stats(
            compact_path, compact_meta
        )

    corpus_path: Path | None = None
    corpus_rows = 0
    if export_corpus:
        corpus_path = dataset_dir / "corpus.jsonl"
        with corpus_path.open("w", encoding="utf-8") as cf:
            for idx in range(len(tr_comments)):
                row = {
                    "clean_content": _scrub_for_public_corpus(tr_clean_texts[idx]),
                    "masked_content": _scrub_for_public_corpus(tr_masked_texts[idx]),
                    "label": int(y_tr[idx]),
                    "s_rhetoric": round(float(sc_tr[idx, 0]), 4),
                    "s_punct": round(float(sc_tr[idx, 1]), 4),
                    "s_meta": round(float(sc_tr[idx, 2]), 4),
                    "has_meta": int(sc_tr[idx, 3] > 0.5),
                }
                cf.write(json.dumps(row, ensure_ascii=False) + "\n")
                corpus_rows += 1

    _write_hf_dataset_card(
        dataset_dir / "README.md",
        metadata=primary_meta,
        compact_meta=compact_meta,
        meta_gz_kb=meta_gz_bytes / 1024.0,
        compact_gz_kb=(compact_gz_bytes / 1024.0) if compact_meta is not None else None,
        corpus_rows=corpus_rows,
    )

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
            commit_message=(
                f"Publish {version} (schema_v1, n_videos={len(tr_bvid_set)}, "
                f"n_pos={len(pos_comments)}, n_neg={len(neg_comments)})"
            ),
        )
        hf_pushed = dataset_repo

    report = {
        "schema_version": 1,
        "version": str(version),
        "generated_at": generated_at,
        "architecture": "linear_copage_v1",
        "edge_tier": EDGE_STANDARD_SPEC.key,
        "verified_only": bool(verified_only),
        "dataset_dir": str(dataset_dir),
        "pool_safetensors_path": None,
        "metadata_path": str(metadata_path),
        "metadata_bytes": meta_bytes,
        "metadata_gzip_bytes": meta_gz_bytes,
        "metadata_gzip_kb": round(meta_gz_bytes / 1024.0, 2),
        "compact_metadata_path": str(compact_path) if compact_path else None,
        "compact_metadata_bytes": compact_bytes if compact_path else 0,
        "compact_metadata_gzip_bytes": compact_gz_bytes if compact_path else 0,
        "compact_metadata_gzip_kb": round(compact_gz_bytes / 1024.0, 2) if compact_path else None,
        "corpus_jsonl_path": str(corpus_path) if corpus_path else None,
        "corpus_rows": corpus_rows,
        "userscript_synced": userscript_synced,
        "rules_synced": rules_synced,
        "hf_pushed": hf_pushed,
        "base_vocab_size": len(vocab),
        "ngram_vocab_size": len(primary_meta["pass1_linear"]["vocab"]),
        "compact_ngram_vocab_size": (
            len(compact_meta["pass1_linear"]["vocab"]) if compact_meta is not None else None
        ),
        "dim": dim,
        "n_videos": len(tr_bvid_set),
        "n_pos": len(pos_comments),
        "n_neg": len(neg_comments),
        "pool_total_comments": len(pool_comments),
        "corpus_nouns_count": len(corpus_nouns_list),
        "corpus_non_nouns_count": len(corpus_non_nouns_list),
        "pass1_thresholds": primary_meta["pass1_thresholds"],
        "thresholds": primary_meta["thresholds"],
        "cv_metrics": primary_meta["cv_metrics"],
        "compact_cv_metrics": compact_meta["cv_metrics"] if compact_meta is not None else None,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    if report_path is not None:
        resolved_report_path = resolve_project_path(report_path)
    elif out_dir.resolve() == (PROJECT_ROOT / "dist").resolve():
        resolved_report_path = PROJECT_ROOT / "data" / "reports" / "userscript_bundle_report.json"
    else:
        resolved_report_path = out_dir / "userscript_bundle_report.json"

    resolved_report_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build pure-JSON classifier assets (metadata.json / metadata_compact_1k.json / corpus.jsonl)"
    )
    parser.add_argument("--output-dir", default="dist", help="Output root directory")
    parser.add_argument("--model-dir", default=None, help="Local Model2Vec path or HF repo ID")
    parser.add_argument("--db-path", default="data/storage.db", help="Path to SQLite database")
    parser.add_argument("--version", default="v0.2.0", help="Dataset version tag (default: v0.2.0)")
    parser.add_argument("--hf-repo", default=None, help="Target HF Dataset repo ID")
    parser.add_argument("--push-hf", action="store_true", help="Upload dataset folder to Hugging Face")
    parser.add_argument("--no-corpus", action="store_true", help="Skip exporting corpus.jsonl")
    parser.add_argument(
        "--no-compact-1k",
        action="store_true",
        help="Skip exporting metadata_compact_1k.json",
    )
    parser.add_argument(
        "--include-unreviewed",
        action="store_true",
        help="Include unreviewed (reviewed=0) labeled comments alongside reviewed=1",
    )
    args = parser.parse_args()

    res = build_userscript_bundle(
        output_dir=args.output_dir,
        model_dir=args.model_dir,
        db_path=args.db_path,
        version=args.version,
        hf_repo=args.hf_repo,
        push_hf=args.push_hf,
        export_corpus=not args.no_corpus,
        export_compact_1k=not args.no_compact_1k,
        verified_only=not args.include_unreviewed,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
