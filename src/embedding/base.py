"""Shared dual-view embedding utilities, video context caching, and coupling computations."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.preprocessing.cleaner import (
    compute_ai_rhetoric_score,
    compute_punctuation_norm_score,
)
from src.storage import CommentRecord, VideoRecord

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int], None]


@dataclass
class VideoContextVectors:
    """Precomputed and shared video metadata & subtitle embeddings for all comments under `bvid`."""

    bvid: str
    fingerprint: str
    meta_vec: np.ndarray
    sub_global_vec: np.ndarray
    sub_chunk_vecs: np.ndarray
    has_subtitle: bool


def split_subtitle_chunks(
    subtitle_text: str,
    chunk_chars: int = 300,
    max_chunks: int = 24,
) -> list[str]:
    """Split full video subtitle text into roughly `chunk_chars`-sized segments."""
    text = (subtitle_text or "").strip()
    if not text:
        return []

    sentences = [
        s.strip()
        for s in text.replace("！", "。").replace("？", "。").split("。")
        if s.strip()
    ]
    chunks: list[str] = []
    current_buf: list[str] = []
    current_len = 0

    for sent in sentences:
        if current_len + len(sent) > chunk_chars and current_buf:
            chunks.append("。".join(current_buf) + "。")
            if len(chunks) >= max_chunks:
                return chunks
            current_buf = [sent]
            current_len = len(sent)
        else:
            current_buf.append(sent)
            current_len += len(sent)

    if current_buf and len(chunks) < max_chunks:
        chunks.append("。".join(current_buf) + "。")

    return chunks


def build_video_meta_text(video: VideoRecord) -> str:
    """Assemble shared video title, tags, and description (plus optional uploader when present)."""
    parts: list[str] = []
    if video.title:
        parts.append(f"标题：{video.title}")
    if video.tags:
        tags_str = (
            "、".join(str(t) for t in video.tags[:12] if t)
            if isinstance(video.tags, list)
            else str(video.tags).strip()
        )
        if tags_str:
            parts.append(f"标签：{tags_str}")
    desc = (video.desc or "").strip()
    if desc and desc != "-":
        parts.append(f"简介：{desc[:500]}")
    uploader = getattr(video, "uploader", "")
    if uploader:
        parts.append(f"UP主：{uploader}")
    return "\n".join(parts) or str(video.bvid or "")


class BaseDualViewEncoder:
    """Shared dual-view context caching & coupling logic across M2V and Teacher backends."""

    _cache_filename: str = "video_context_cache.npz"

    def __init__(
        self,
        emb_cfg: dict[str, Any],
        cache_dir: Path | str | None = None,
        model_name: str = "",
    ) -> None:
        self.cfg = emb_cfg
        self.chunk_chars = int(emb_cfg.get("subtitle_chunk_chars", 300))
        self.max_chunks = int(emb_cfg.get("max_subtitle_chunks", 24))
        self.struct_instruction: str = str(emb_cfg.get("struct_instruction", ""))
        self.content_instruction: str = str(emb_cfg.get("content_instruction", ""))
        self.model_load_time_sec: float = 0.0
        self._model: Any = None
        self.model_name: str = str(model_name or "")

        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._video_cache: dict[str, VideoContextVectors] = {}
        if self.cache_dir is not None:
            self.load_video_cache(self.cache_dir)

    @property
    def dim(self) -> int:
        raise NotImplementedError

    def _ensure_loaded(self) -> None:
        raise NotImplementedError

    def encode_texts(
        self,
        texts: list[str],
        prefix: str = "",
        on_batch_done: ProgressCallback | None = None,
    ) -> np.ndarray:
        raise NotImplementedError

    def encode_structural_view(
        self,
        masked_texts: list[str],
        on_batch_done: ProgressCallback | None = None,
    ) -> np.ndarray:
        return self.encode_texts(
            masked_texts, prefix=self.struct_instruction, on_batch_done=on_batch_done
        )

    def encode_content_queries(
        self,
        clean_texts: list[str],
        on_batch_done: ProgressCallback | None = None,
    ) -> np.ndarray:
        return self.encode_texts(
            clean_texts, prefix=self.content_instruction, on_batch_done=on_batch_done
        )

    def encode_documents(
        self,
        doc_texts: list[str],
        on_batch_done: ProgressCallback | None = None,
    ) -> np.ndarray:
        return self.encode_texts(doc_texts, prefix="", on_batch_done=on_batch_done)

    def _compute_video_fingerprint(
        self, video: VideoRecord
    ) -> tuple[str, str, list[str]]:
        meta_text = build_video_meta_text(video)
        sub_chunks = split_subtitle_chunks(
            video.subtitle_text,
            chunk_chars=self.chunk_chars,
            max_chunks=self.max_chunks,
        )
        raw = json.dumps(
            [self.model_name, meta_text, sub_chunks], ensure_ascii=False
        )
        fp = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        return fp, meta_text, sub_chunks

    def encode_video_contexts_batch(
        self,
        videos: list[VideoRecord],
        force_refresh: bool = False,
        on_batch_done: ProgressCallback | None = None,
    ) -> tuple[dict[str, VideoContextVectors], int, int]:
        """Batch-encode uncached video metadata + subtitle chunks in one pass."""
        results: dict[str, VideoContextVectors] = {}
        to_encode: list[tuple[VideoRecord, str, str, list[str]]] = []
        hits = 0

        for v in videos:
            fp, meta_text, sub_chunks = self._compute_video_fingerprint(v)
            cached = self._video_cache.get(v.bvid)
            if not force_refresh and cached is not None and cached.fingerprint == fp:
                results[v.bvid] = cached
                hits += 1
            else:
                to_encode.append((v, fp, meta_text, sub_chunks))

        if not to_encode:
            if on_batch_done is not None:
                on_batch_done(0, 0)
            return results, hits, 0

        flat_docs: list[str] = []
        slices: list[tuple[VideoRecord, str, int, int, int]] = []
        for v, fp, meta_text, sub_chunks in to_encode:
            m_idx = len(flat_docs)
            flat_docs.append(meta_text)
            c_start = len(flat_docs)
            flat_docs.extend(sub_chunks)
            slices.append((v, fp, m_idx, c_start, len(sub_chunks)))

        doc_vecs = self.encode_documents(flat_docs, on_batch_done=on_batch_done)

        for v, fp, m_idx, c_start, n_chunks in slices:
            meta_vec = doc_vecs[m_idx]
            if n_chunks > 0:
                chunk_vecs = doc_vecs[c_start : c_start + n_chunks]
                raw_mean = np.mean(chunk_vecs, axis=0)
                norm = float(np.linalg.norm(raw_mean))
                sub_global_vec = (
                    (raw_mean / norm).astype(np.float32) if norm > 1e-12 else raw_mean
                )
                has_sub = True
            else:
                chunk_vecs = np.zeros((0, self.dim), dtype=np.float32)
                sub_global_vec = np.zeros((self.dim,), dtype=np.float32)
                has_sub = False

            ctx = VideoContextVectors(
                bvid=v.bvid,
                fingerprint=fp,
                meta_vec=meta_vec,
                sub_global_vec=sub_global_vec,
                sub_chunk_vecs=chunk_vecs,
                has_subtitle=has_sub,
            )
            self._video_cache[v.bvid] = ctx
            results[v.bvid] = ctx

        if self.cache_dir is not None:
            self.save_video_cache(self.cache_dir)

        return results, hits, len(to_encode)

    def get_or_encode_video_context(
        self,
        video: VideoRecord,
        force_refresh: bool = False,
    ) -> VideoContextVectors:
        ctxs, _, _ = self.encode_video_contexts_batch(
            [video], force_refresh=force_refresh
        )
        return ctxs[video.bvid]

    def compute_video_coupling_features(
        self,
        video_ctx: VideoContextVectors,
        comments: list[CommentRecord],
        content_vecs: np.ndarray,
    ) -> list[dict[str, float]]:
        """Compute s_meta, s_sub_global, s_spread, s_punct, and s_rhetoric via matrix dot products."""
        if not comments or len(content_vecs) == 0:
            return []

        s_meta_arr = content_vecs @ video_ctx.meta_vec
        if video_ctx.has_subtitle and len(video_ctx.sub_chunk_vecs) > 0:
            s_sub_global_arr = content_vecs @ video_ctx.sub_global_vec
            chunk_sims = content_vecs @ video_ctx.sub_chunk_vecs.T
            high_threshold = 0.35 if self.dim >= 512 else 0.30
            s_spread_arr = np.mean(chunk_sims > high_threshold, axis=1)
        else:
            s_sub_global_arr = np.zeros(len(comments), dtype=np.float32)
            s_spread_arr = np.zeros(len(comments), dtype=np.float32)

        features_list: list[dict[str, float]] = []
        for idx, c in enumerate(comments):
            clean = c.clean_content or c.raw_content
            feats = {
                "s_meta": float(s_meta_arr[idx]),
                "s_sub_global": float(s_sub_global_arr[idx]),
                "s_spread": float(s_spread_arr[idx]),
                "s_punct": compute_punctuation_norm_score(clean),
                "s_rhetoric": compute_ai_rhetoric_score(clean, c.raw_content),
                "has_subtitle": 1.0 if video_ctx.has_subtitle else 0.0,
            }
            c.features = feats
            features_list.append(feats)
        return features_list

    def extract_dual_view_for_video(
        self,
        video: VideoRecord,
        comments: list[CommentRecord],
        on_batch_done: ProgressCallback | None = None,
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, float]]]:
        """Extract e_struct, e_content, and coupling features for one video's comments."""
        if not comments:
            empty = np.zeros((0, self.dim), dtype=np.float32)
            return empty, empty, []

        v_ctx = self.get_or_encode_video_context(video)
        masked_texts = [c.masked_content or c.clean_content for c in comments]
        clean_texts = [c.clean_content or c.raw_content for c in comments]
        struct_vecs = self.encode_structural_view(masked_texts, on_batch_done=on_batch_done)
        content_vecs = self.encode_content_queries(clean_texts, on_batch_done=on_batch_done)
        features_list = self.compute_video_coupling_features(v_ctx, comments, content_vecs)
        return struct_vecs, content_vecs, features_list

    def save_video_cache(self, store_dir: Path | str) -> None:
        if not self._video_cache:
            return
        d = Path(store_dir)
        d.mkdir(parents=True, exist_ok=True)
        cache_file = d / self._cache_filename

        bvids = list(self._video_cache.keys())
        meta_json = []
        meta_vecs = []
        sub_global_vecs = []
        chunk_mats = []

        offset = 0
        for bvid in bvids:
            ctx = self._video_cache[bvid]
            n_chunks = int(ctx.sub_chunk_vecs.shape[0])
            meta_json.append(
                {
                    "bvid": ctx.bvid,
                    "fingerprint": ctx.fingerprint,
                    "has_subtitle": ctx.has_subtitle,
                    "chunk_start": offset,
                    "chunk_count": n_chunks,
                }
            )
            meta_vecs.append(ctx.meta_vec)
            sub_global_vecs.append(ctx.sub_global_vec)
            if n_chunks > 0:
                chunk_mats.append(ctx.sub_chunk_vecs)
                offset += n_chunks

        all_chunks = (
            np.vstack(chunk_mats).astype(np.float32)
            if chunk_mats
            else np.zeros((0, self.dim), dtype=np.float32)
        )
        np.savez(
            cache_file,
            meta_vecs=np.vstack(meta_vecs).astype(np.float32),
            sub_global_vecs=np.vstack(sub_global_vecs).astype(np.float32),
            all_chunks=all_chunks,
            index_json=np.array(json.dumps(meta_json, ensure_ascii=False)),
        )

    def load_video_cache(self, store_dir: Path | str) -> int:
        cache_file = Path(store_dir) / self._cache_filename
        if not cache_file.exists():
            return 0
        try:
            data = np.load(cache_file, allow_pickle=False)
            meta_vecs = data["meta_vecs"]
            sub_global_vecs = data["sub_global_vecs"]
            all_chunks = data["all_chunks"]
            index_items = json.loads(str(data["index_json"].item()))
            if len(meta_vecs) > 0 and meta_vecs.shape[1] != self.dim:
                logger.warning(
                    "Video cache dim mismatch (%d vs %d), ignoring %s",
                    meta_vecs.shape[1],
                    self.dim,
                    cache_file,
                )
                return 0

            self._video_cache.clear()
            for i, item in enumerate(index_items):
                c_start = int(item["chunk_start"])
                c_cnt = int(item["chunk_count"])
                chunks = (
                    all_chunks[c_start : c_start + c_cnt]
                    if c_cnt > 0
                    else np.zeros((0, self.dim), dtype=np.float32)
                )
                self._video_cache[item["bvid"]] = VideoContextVectors(
                    bvid=item["bvid"],
                    fingerprint=item["fingerprint"],
                    meta_vec=meta_vecs[i],
                    sub_global_vec=sub_global_vecs[i],
                    sub_chunk_vecs=chunks,
                    has_subtitle=bool(item["has_subtitle"]),
                )
            return len(self._video_cache)
        except Exception as exc:
            logger.warning("Failed to load video context cache %s: %s", cache_file, exc)
            return 0
