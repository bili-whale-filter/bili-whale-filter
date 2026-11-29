"""Dynamic FIFO dual vector pool with embedding drift detection."""

from __future__ import annotations

import heapq
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

T = TypeVar("T")
DEFAULT_MAX_PER_VIDEO = 10
DEFAULT_MAX_NEIGHBORS_PER_VIDEO = 2


def normalize_per_video_limit(value: int | None) -> int | None:
    """Normalize a per-video sample limit (`<= 0` or `None` disables capping)."""
    if value is None:
        return None
    limit = int(value)
    return limit if limit > 0 else None


def resolve_config_limit(
    det_cfg: dict[str, Any] | None,
    cfg_key: str,
    override: int | None = None,
    default_limit: int | None = None,
) -> int | None:
    """Resolve an optional positive integer cap from override, config dict, or default."""
    if override is not None:
        return normalize_per_video_limit(override)
    cfg = det_cfg or {}
    if cfg_key in cfg:
        return normalize_per_video_limit(cfg[cfg_key])
    return normalize_per_video_limit(default_limit)


def resolve_per_video_limits(
    det_cfg: dict[str, Any] | None = None,
    max_pos_override: int | None = None,
    max_neg_override: int | None = None,
    default_limit: int | None = DEFAULT_MAX_PER_VIDEO,
) -> tuple[int | None, int | None]:
    """Resolve `(max_pos_per_video, max_neg_per_video)` from overrides and detector config."""
    return (
        resolve_config_limit(det_cfg, "max_pos_per_video", max_pos_override, default_limit),
        resolve_config_limit(det_cfg, "max_neg_per_video", max_neg_override, default_limit),
    )


def resolve_max_neighbors_per_video(
    det_cfg: dict[str, Any] | None = None,
    cal_params: dict[str, Any] | None = None,
    default_limit: int | None = DEFAULT_MAX_NEIGHBORS_PER_VIDEO,
) -> int | None:
    """Resolve per-video k-NN neighbor cap preferring calibrated params, then config, then default."""
    cal = cal_params or {}
    if "max_neighbors_per_video" in cal:
        return normalize_per_video_limit(cal["max_neighbors_per_video"])
    return resolve_config_limit(det_cfg, "max_neighbors_per_video", default_limit=default_limit)


def _item_field(item: Any, name: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(name, default)
    return getattr(item, name, default)


def _author_key(item: Any, index: int) -> str:
    mid = _item_field(item, "mid", None)
    if mid not in (None, "", 0, "0"):
        try:
            mid_int = int(mid)
            if mid_int > 0:
                return f"mid:{mid_int}"
        except (TypeError, ValueError):
            pass
    uname = str(_item_field(item, "uname", "") or "").strip()
    if uname:
        return f"uname:{uname}"
    rpid = _item_field(item, "rpid", None)
    if rpid not in (None, ""):
        return f"rpid:{rpid}"
    return f"idx:{index}"


def _priority_tuple(item: Any, index: int) -> tuple[int, int, int, int]:
    like_count = int(_item_field(item, "like_count", 0) or 0)
    ctime = int(_item_field(item, "ctime", 0) or 0)
    rpid = int(_item_field(item, "rpid", 0) or 0)
    return (like_count, ctime, index, rpid)


def _select_from_video_group(
    items: Sequence[Any],
    indices: list[int],
    max_per_video: int,
) -> list[int]:
    """Select up to `max_per_video` indices: reviewed first, then round-robin by author."""
    reviewed_indices = [
        i for i in indices if int(_item_field(items[i], "reviewed", 0) or 0) == 1
    ]
    unreviewed_indices = [
        i for i in indices if int(_item_field(items[i], "reviewed", 0) or 0) != 1
    ]

    def _make_heap_item(picks: int, idx: int, akey: str) -> tuple[int, int, int, int, int, str]:
        lk, ct, pos, rp = _priority_tuple(items[idx], idx)
        return (picks, -lk, -ct, -pos, -rp, akey)

    selected: list[int] = []
    author_picks: dict[str, int] = {}

    for tier_indices in (reviewed_indices, unreviewed_indices):
        if len(selected) >= max_per_video:
            break
        if not tier_indices:
            continue

        by_author: dict[str, list[int]] = {}
        for i in tier_indices:
            by_author.setdefault(_author_key(items[i], i), []).append(i)

        heap: list[tuple[int, int, int, int, int, str]] = []
        for akey, a_idxs in by_author.items():
            # Sort ascending so `.pop()` yields highest-priority item in O(1)
            a_idxs.sort(key=lambda idx: _priority_tuple(items[idx], idx))
            heapq.heappush(heap, _make_heap_item(author_picks.get(akey, 0), a_idxs[-1], akey))

        while heap and len(selected) < max_per_video:
            picks, _, _, _, _, akey = heapq.heappop(heap)
            chosen_i = by_author[akey].pop()
            selected.append(chosen_i)
            new_picks = picks + 1
            author_picks[akey] = new_picks
            if by_author[akey]:
                heapq.heappush(heap, _make_heap_item(new_picks, by_author[akey][-1], akey))

    return selected


def select_balanced_indices_per_video(
    items: Sequence[Any],
    max_per_video: int | None,
) -> list[int]:
    """Return surviving indices preserving input order after per-video quota capping."""
    limit = normalize_per_video_limit(max_per_video)
    if limit is None or len(items) <= 1:
        return list(range(len(items)))

    kept: set[int] = set()
    by_bvid: dict[str, list[int]] = {}
    for idx, item in enumerate(items):
        bvid = str(_item_field(item, "bvid", "") or "").strip()
        if not bvid:
            kept.add(idx)
        else:
            by_bvid.setdefault(bvid, []).append(idx)

    for idxs in by_bvid.values():
        if len(idxs) <= limit:
            kept.update(idxs)
        else:
            kept.update(_select_from_video_group(items, idxs, limit))

    return [i for i in range(len(items)) if i in kept]


def select_balanced_comments_per_video(
    comments: Sequence[T],
    max_per_video: int | None,
) -> list[T]:
    """Filter comments so each video contributes at most `max_per_video` entries."""
    keep_indices = select_balanced_indices_per_video(comments, max_per_video)
    return [comments[i] for i in keep_indices]


def topk_mean_from_sim_matrix(
    sims_mat: np.ndarray,
    k: int,
    pool_bvids: Sequence[str] | None = None,
    max_per_video: int | None = None,
    return_top_indices: int = 0,
) -> tuple[np.ndarray, list[list[int]]]:
    """Compute per-row Top-K mean similarities (ignoring `<= -1.5`), optionally capped per video."""
    n_q, n_p = sims_mat.shape if sims_mat.ndim == 2 else (0, 0)
    if n_q == 0 or n_p == 0:
        return np.zeros(n_q, dtype=np.float32), [[] for _ in range(n_q)]

    eff_k = max(1, int(k))
    limit = normalize_per_video_limit(max_per_video)
    want_indices = int(return_top_indices)

    if limit is None and want_indices <= 0:
        valid_mask = sims_mat > -1.5
        valid_counts = np.sum(valid_mask, axis=1)
        min_valid = int(np.min(valid_counts))
        if eff_k < n_p and min_valid >= eff_k:
            part = np.partition(sims_mat, n_p - eff_k, axis=1)[:, -eff_k:]
            return part.mean(axis=1).astype(np.float32), []
        if eff_k >= n_p or int(np.max(valid_counts)) <= eff_k:
            valid_sum = np.sum(np.where(valid_mask, sims_mat, 0.0), axis=1)
            mean_sims = (valid_sum / np.maximum(1, valid_counts)).astype(np.float32)
            return mean_sims, []

    bvids = [str(b or "").strip() for b in pool_bvids] if pool_bvids is not None else None
    order = np.argsort(-sims_mat, axis=1, kind="mergesort")
    mean_sims = np.zeros(n_q, dtype=np.float32)
    top_indices: list[list[int]] = [[] for _ in range(n_q)] if want_indices > 0 else []

    for row_idx in range(n_q):
        counts: dict[str, int] = {}
        picked_vals: list[float] = []
        picked_cols: list[int] = []
        for col_raw in order[row_idx]:
            col = int(col_raw)
            val = float(sims_mat[row_idx, col])
            if val <= -1.5:
                break
            if limit is not None and bvids is not None and col < len(bvids):
                bv = bvids[col]
                if bv:
                    cnt = counts.get(bv, 0)
                    if cnt >= limit:
                        continue
                    counts[bv] = cnt + 1
            picked_vals.append(val)
            if want_indices > 0 and len(picked_cols) < want_indices:
                picked_cols.append(col)
            if len(picked_vals) >= eff_k:
                break
        mean_sims[row_idx] = float(np.mean(picked_vals)) if picked_vals else 0.0
        if want_indices > 0:
            top_indices[row_idx] = picked_cols

    return mean_sims, top_indices


@dataclass
class DriftReport:
    new_sample_count: int
    cosine_distance: float
    threshold: float
    is_drifted: bool
    message: str


class DynamicDualVectorPool:
    """FIFO vector store for AI anchor and human reference embeddings."""

    def __init__(
        self,
        store_dir: Path | str,
        capacity: int = 500,
        dim: int | None = None,
        drift_threshold: float = 0.15,
        max_pos_per_video: int | None = None,
        max_neg_per_video: int | None = None,
    ) -> None:
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.capacity = int(capacity)
        self.dim = int(dim or 0)
        self.drift_threshold = float(drift_threshold)
        self.max_pos_per_video = normalize_per_video_limit(max_pos_per_video)
        self.max_neg_per_video = normalize_per_video_limit(max_neg_per_video)

        self.pos_struct: np.ndarray = np.zeros((0, self.dim), dtype=np.float32)
        self.neg_struct: np.ndarray = np.zeros((0, self.dim), dtype=np.float32)
        self.pos_content: np.ndarray = np.zeros((0, self.dim), dtype=np.float32)
        self.neg_content: np.ndarray = np.zeros((0, self.dim), dtype=np.float32)

        # Cache unlabeled gray vectors so evaluation avoids re-encoding
        self.gray_struct: np.ndarray = np.zeros((0, self.dim), dtype=np.float32)
        self.gray_content: np.ndarray = np.zeros((0, self.dim), dtype=np.float32)

        self.pos_meta: list[dict[str, Any]] = []
        self.neg_meta: list[dict[str, Any]] = []
        self.gray_meta: list[dict[str, Any]] = []

        self.baseline_centroid: np.ndarray | None = None
        self.calibrated_params: dict[str, Any] = {}
        self._comment_vec_index: dict[int, tuple[str, str, np.ndarray, np.ndarray]] = {}

        self.load()

    @property
    def pos_size(self) -> int:
        return len(self.pos_meta)

    @property
    def neg_size(self) -> int:
        return len(self.neg_meta)

    def clear(self) -> None:
        """Reset both positive and negative pools in memory."""
        self.pos_struct = np.zeros((0, self.dim), dtype=np.float32)
        self.neg_struct = np.zeros((0, self.dim), dtype=np.float32)
        self.pos_content = np.zeros((0, self.dim), dtype=np.float32)
        self.neg_content = np.zeros((0, self.dim), dtype=np.float32)
        self.gray_struct = np.zeros((0, self.dim), dtype=np.float32)
        self.gray_content = np.zeros((0, self.dim), dtype=np.float32)
        self.pos_meta = []
        self.neg_meta = []
        self.gray_meta = []
        self.baseline_centroid = None

    def _sync_dim(self, vecs: np.ndarray) -> None:
        """Adopt or validate embedding dimension from an incoming `(N, D)` array."""
        if vecs.ndim != 2 or vecs.shape[1] <= 0:
            return
        incoming_dim = int(vecs.shape[1])
        is_empty = (
            self.pos_size == 0
            and self.neg_size == 0
            and self.gray_struct.shape[0] == 0
        )
        if self.dim <= 0 or is_empty:
            if self.dim != incoming_dim:
                self.dim = incoming_dim
                if self.pos_size == 0:
                    self.pos_struct = np.zeros((0, self.dim), dtype=np.float32)
                    self.pos_content = np.zeros((0, self.dim), dtype=np.float32)
                if self.neg_size == 0:
                    self.neg_struct = np.zeros((0, self.dim), dtype=np.float32)
                    self.neg_content = np.zeros((0, self.dim), dtype=np.float32)
                if self.gray_struct.shape[0] == 0:
                    self.gray_struct = np.zeros((0, self.dim), dtype=np.float32)
                    self.gray_content = np.zeros((0, self.dim), dtype=np.float32)
        elif self.dim != incoming_dim:
            raise ValueError(
                f"Vector dimension mismatch: pool expects dim={self.dim}, got {incoming_dim}."
            )

    def set_gray_cache(
        self,
        struct_vecs: np.ndarray,
        content_vecs: np.ndarray,
        meta_items: list[dict[str, Any]],
    ) -> None:
        """Cache unlabeled gray comment embeddings for instant offline evaluation & ranking."""
        self._sync_dim(struct_vecs)
        self.gray_struct = struct_vecs.astype(np.float32)
        self.gray_content = content_vecs.astype(np.float32)
        self.gray_meta = list(meta_items)

    def lookup_comment_vectors(
        self,
        rpid: int,
        clean_content: str,
        masked_content: str,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Return cached `(struct_vec, content_vec)` for `rpid` if its cleaned/masked text is unchanged."""
        hit = self._comment_vec_index.get(int(rpid))
        if hit is None:
            return None
        cached_clean, cached_masked, s_vec, c_vec = hit
        if cached_clean == clean_content and cached_masked == masked_content:
            return s_vec, c_vec
        return None

    def cache_comment_vectors(
        self,
        items: list[tuple[int, str, str, np.ndarray, np.ndarray]],
    ) -> None:
        """Update in-memory comment vector index with `(rpid, clean_content, masked_content, s_vec, c_vec)`."""
        for rpid, clean_c, masked_c, s_vec, c_vec in items:
            self._comment_vec_index[int(rpid)] = (
                clean_c,
                masked_c,
                s_vec.astype(np.float32),
                c_vec.astype(np.float32),
            )

    def _populate_index_from_arrays(
        self,
        meta_list: list[dict[str, Any]],
        s_arr: np.ndarray,
        c_arr: np.ndarray,
    ) -> None:
        n = min(len(meta_list), len(s_arr), len(c_arr))
        for i in range(n):
            m = meta_list[i]
            rpid = m.get("rpid")
            if rpid is None:
                continue
            clean_c = str(m.get("clean_content", ""))
            masked_c = str(m.get("masked_content", ""))
            if clean_c:
                self._comment_vec_index[int(rpid)] = (
                    clean_c,
                    masked_c,
                    s_arr[i],
                    c_arr[i],
                )

    def get_whitening_means(self) -> tuple[np.ndarray, np.ndarray]:
        """Return `(mean_struct, mean_content)` across the reference pool to remove decoder anisotropy."""
        if len(self.pos_struct) > 0 and len(self.neg_struct) > 0:
            all_s = np.vstack([self.pos_struct, self.neg_struct])
            mean_s = all_s.mean(axis=0).astype(np.float32)
        elif len(self.pos_struct) > 0:
            mean_s = self.pos_struct.mean(axis=0).astype(np.float32)
        else:
            mean_s = np.zeros((self.dim,), dtype=np.float32)

        if len(self.pos_content) > 0 and len(self.neg_content) > 0:
            all_c = np.vstack([self.pos_content, self.neg_content])
            mean_c = all_c.mean(axis=0).astype(np.float32)
        elif len(self.pos_content) > 0:
            mean_c = self.pos_content.mean(axis=0).astype(np.float32)
        else:
            mean_c = np.zeros((self.dim,), dtype=np.float32)

        return mean_s, mean_c

    @staticmethod
    def apply_mean_centering(vecs: np.ndarray, mean_vec: np.ndarray) -> np.ndarray:
        """Subtract `mean_vec` and L2-renormalize rows (`vecs` can be 1D `(D,)` or 2D `(N, D)`)."""
        if len(vecs) == 0:
            return vecs
        centered = vecs - mean_vec
        if centered.ndim == 1:
            norm = float(np.linalg.norm(centered))
            return (centered / norm).astype(np.float32) if norm > 1e-8 else centered.astype(np.float32)
        norms = np.linalg.norm(centered, axis=1, keepdims=True)
        norms = np.where(norms > 1e-8, norms, 1.0)
        return (centered / norms).astype(np.float32)

    def sync_with_valid_rpids(
        self,
        valid_pos_rpids: set[int],
        valid_neg_rpids: set[int],
    ) -> tuple[int, int]:
        """Evict any pooled entries whose labels were changed or rejected during human review."""
        evicted_pos = 0
        if self.pos_meta:
            keep_pos = [
                i
                for i, m in enumerate(self.pos_meta)
                if m.get("rpid") in valid_pos_rpids
            ]
            evicted_pos = len(self.pos_meta) - len(keep_pos)
            if evicted_pos > 0:
                self.pos_struct = (
                    self.pos_struct[keep_pos]
                    if keep_pos
                    else np.zeros((0, self.dim), dtype=np.float32)
                )
                self.pos_content = (
                    self.pos_content[keep_pos]
                    if keep_pos
                    else np.zeros((0, self.dim), dtype=np.float32)
                )
                self.pos_meta = [self.pos_meta[i] for i in keep_pos]

        evicted_neg = 0
        if self.neg_meta:
            keep_neg = [
                i
                for i, m in enumerate(self.neg_meta)
                if m.get("rpid") in valid_neg_rpids
            ]
            evicted_neg = len(self.neg_meta) - len(keep_neg)
            if evicted_neg > 0:
                self.neg_struct = (
                    self.neg_struct[keep_neg]
                    if keep_neg
                    else np.zeros((0, self.dim), dtype=np.float32)
                )
                self.neg_content = (
                    self.neg_content[keep_neg]
                    if keep_neg
                    else np.zeros((0, self.dim), dtype=np.float32)
                )
                self.neg_meta = [self.neg_meta[i] for i in keep_neg]

        return evicted_pos, evicted_neg

    def check_drift(self, new_pos_struct_vecs: np.ndarray) -> DriftReport:
        """Compute cosine distance between `new_pos_struct_vecs` centroid and current pool centroid."""
        n_new = len(new_pos_struct_vecs)
        if n_new == 0 or self.pos_size == 0:
            return DriftReport(
                new_sample_count=n_new,
                cosine_distance=0.0,
                threshold=self.drift_threshold,
                is_drifted=False,
                message="正样本池为空，暂无基准向量可对比。",
            )

        base_c = (
            self.baseline_centroid
            if self.baseline_centroid is not None
            else self._compute_centroid(self.pos_struct)
        )
        new_c = self._compute_centroid(new_pos_struct_vecs)
        cos_sim = float(np.clip(np.dot(base_c, new_c), -1.0, 1.0))
        cos_dist = round(1.0 - cos_sim, 4)
        drifted = cos_dist > self.drift_threshold

        if drifted:
            msg = (
                f"检测到正样本分布偏移 (d_drift={cos_dist:.4f} > {self.drift_threshold})，"
                "向量池将按 FIFO 规则逐步覆盖旧样本。"
            )
        else:
            msg = f"正样本分布稳定 (d_drift={cos_dist:.4f} <= {self.drift_threshold})。"

        return DriftReport(
            new_sample_count=n_new,
            cosine_distance=cos_dist,
            threshold=self.drift_threshold,
            is_drifted=drifted,
            message=msg,
        )

    def push_positive_batch(
        self,
        struct_vecs: np.ndarray,
        content_vecs: np.ndarray,
        meta_items: list[dict[str, Any]],
    ) -> DriftReport:
        """Push new Channel A positive samples into the FIFO ring and return a drift report."""
        self._sync_dim(struct_vecs)
        if self.max_pos_per_video is not None and len(meta_items) > self.max_pos_per_video:
            keep_in = select_balanced_indices_per_video(meta_items, self.max_pos_per_video)
            if len(keep_in) < len(meta_items):
                struct_vecs = struct_vecs[keep_in]
                content_vecs = content_vecs[keep_in]
                meta_items = [meta_items[i] for i in keep_in]
        drift_report = self.check_drift(struct_vecs)
        self.pos_struct, self.pos_content, self.pos_meta = self._fifo_merge(
            self.pos_struct,
            self.pos_content,
            self.pos_meta,
            struct_vecs,
            content_vecs,
            meta_items,
            self.capacity,
            max_per_video=self.max_pos_per_video,
        )
        if len(self.pos_struct) > 0:
            self.baseline_centroid = self._compute_centroid(self.pos_struct)
        return drift_report

    def push_negative_batch(
        self,
        struct_vecs: np.ndarray,
        content_vecs: np.ndarray,
        meta_items: list[dict[str, Any]],
    ) -> None:
        """Push high-confidence human negative samples into the FIFO negative ring."""
        self._sync_dim(struct_vecs)
        self.neg_struct, self.neg_content, self.neg_meta = self._fifo_merge(
            self.neg_struct,
            self.neg_content,
            self.neg_meta,
            struct_vecs,
            content_vecs,
            meta_items,
            self.capacity,
            max_per_video=self.max_neg_per_video,
        )

    def save(self) -> None:
        """Persist numpy arrays and metadata JSON to `self.store_dir`."""
        np.save(self.store_dir / "pos_struct.npy", self.pos_struct)
        np.save(self.store_dir / "neg_struct.npy", self.neg_struct)
        np.save(self.store_dir / "pos_content.npy", self.pos_content)
        np.save(self.store_dir / "neg_content.npy", self.neg_content)
        np.save(self.store_dir / "gray_struct.npy", self.gray_struct)
        np.save(self.store_dir / "gray_content.npy", self.gray_content)

        payload = {
            "updated_at": int(time.time()),
            "capacity": self.capacity,
            "max_pos_per_video": self.max_pos_per_video,
            "max_neg_per_video": self.max_neg_per_video,
            "dim": self.dim,
            "pos_count": len(self.pos_meta),
            "neg_count": len(self.neg_meta),
            "gray_count": len(self.gray_meta),
            "baseline_centroid": (
                self.baseline_centroid.tolist()
                if self.baseline_centroid is not None
                else None
            ),
            "calibrated_params": self.calibrated_params,
            "pos_meta": self.pos_meta,
            "neg_meta": self.neg_meta,
            "gray_meta": self.gray_meta,
        }
        with (self.store_dir / "meta.json").open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))

        # Persist overflow vectors outside the FIFO ring so re-runs avoid re-encoding
        pooled_rpids: set[int] = set()
        for m in self.pos_meta:
            if m.get("rpid") is not None:
                pooled_rpids.add(int(m["rpid"]))
        for m in self.neg_meta:
            if m.get("rpid") is not None:
                pooled_rpids.add(int(m["rpid"]))
        for m in self.gray_meta:
            if m.get("rpid") is not None:
                pooled_rpids.add(int(m["rpid"]))

        extra_rpids = [r for r in self._comment_vec_index if r not in pooled_rpids]
        if extra_rpids:
            extra_s = np.vstack([self._comment_vec_index[r][2] for r in extra_rpids]).astype(np.float32)
            extra_c = np.vstack([self._comment_vec_index[r][3] for r in extra_rpids]).astype(np.float32)
            extra_meta = [
                {
                    "rpid": r,
                    "clean_content": self._comment_vec_index[r][0],
                    "masked_content": self._comment_vec_index[r][1],
                }
                for r in extra_rpids
            ]
            np.savez(
                self.store_dir / "comment_overflow_cache.npz",
                struct_vecs=extra_s,
                content_vecs=extra_c,
            )
            with (self.store_dir / "comment_overflow_meta.json").open("w", encoding="utf-8") as f:
                json.dump(extra_meta, f, ensure_ascii=False, separators=(",", ":"))

    def load(self) -> bool:
        """Load persisted vector pools if present on disk."""
        meta_path = self.store_dir / "meta.json"
        pos_s_path = self.store_dir / "pos_struct.npy"
        neg_s_path = self.store_dir / "neg_struct.npy"
        if not (meta_path.exists() and pos_s_path.exists() and neg_s_path.exists()):
            return False

        with meta_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        self.pos_struct = np.load(pos_s_path).astype(np.float32)
        self.neg_struct = np.load(neg_s_path).astype(np.float32)
        for arr in (self.pos_struct, self.neg_struct):
            if arr.ndim == 2 and arr.shape[1] > 0:
                self.dim = int(arr.shape[1])
                break
        else:
            if int(payload.get("dim") or 0) > 0:
                self.dim = int(payload["dim"])

        pos_c_path = self.store_dir / "pos_content.npy"
        neg_c_path = self.store_dir / "neg_content.npy"
        self.pos_content = (
            np.load(pos_c_path).astype(np.float32)
            if pos_c_path.exists()
            else np.zeros_like(self.pos_struct)
        )
        self.neg_content = (
            np.load(neg_c_path).astype(np.float32)
            if neg_c_path.exists()
            else np.zeros_like(self.neg_struct)
        )

        gray_s_path = self.store_dir / "gray_struct.npy"
        gray_c_path = self.store_dir / "gray_content.npy"
        self.gray_struct = (
            np.load(gray_s_path).astype(np.float32)
            if gray_s_path.exists()
            else np.zeros((0, self.dim), dtype=np.float32)
        )
        self.gray_content = (
            np.load(gray_c_path).astype(np.float32)
            if gray_c_path.exists()
            else np.zeros((0, self.dim), dtype=np.float32)
        )

        self.pos_meta = payload.get("pos_meta", [])
        self.neg_meta = payload.get("neg_meta", [])
        self.gray_meta = payload.get("gray_meta", [])
        self.calibrated_params = payload.get("calibrated_params", {})
        c_list = payload.get("baseline_centroid")
        if c_list:
            self.baseline_centroid = np.array(c_list, dtype=np.float32)
        elif len(self.pos_struct) > 0:
            self.baseline_centroid = self._compute_centroid(self.pos_struct)

        # Populate fast rpid lookup index from overflow cache + pos/neg/gray pools
        self._comment_vec_index.clear()
        ov_npz = self.store_dir / "comment_overflow_cache.npz"
        ov_json = self.store_dir / "comment_overflow_meta.json"
        if ov_npz.exists() and ov_json.exists():
            try:
                with ov_json.open("r", encoding="utf-8") as f:
                    ov_meta = json.load(f)
                ov_data = np.load(ov_npz)
                self._populate_index_from_arrays(
                    ov_meta,
                    ov_data["struct_vecs"].astype(np.float32),
                    ov_data["content_vecs"].astype(np.float32),
                )
            except Exception:
                pass

        self._populate_index_from_arrays(self.gray_meta, self.gray_struct, self.gray_content)
        self._populate_index_from_arrays(self.neg_meta, self.neg_struct, self.neg_content)
        self._populate_index_from_arrays(self.pos_meta, self.pos_struct, self.pos_content)
        return True

    @staticmethod
    def _compute_centroid(vecs: np.ndarray) -> np.ndarray:
        mean_vec = vecs.mean(axis=0)
        norm = np.linalg.norm(mean_vec)
        if norm > 1e-8:
            mean_vec = mean_vec / norm
        return mean_vec.astype(np.float32)

    @staticmethod
    def _fifo_merge(
        old_s: np.ndarray,
        old_c: np.ndarray,
        old_m: list[dict[str, Any]],
        new_s: np.ndarray,
        new_c: np.ndarray,
        new_m: list[dict[str, Any]],
        capacity: int,
        max_per_video: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
        if len(new_m) == 0:
            return old_s, old_c, old_m

        # Deduplicate by rpid (keep newer version if updated)
        new_rpids = {item.get("rpid") for item in new_m if item.get("rpid") is not None}
        keep_indices = [
            i
            for i, item in enumerate(old_m)
            if item.get("rpid") not in new_rpids
        ]
        if keep_indices and len(old_s) > 0:
            filt_s = old_s[keep_indices]
            filt_c = old_c[keep_indices]
            filt_m = [old_m[i] for i in keep_indices]
        else:
            dim = new_s.shape[1]
            filt_s = np.zeros((0, dim), dtype=np.float32)
            filt_c = np.zeros((0, dim), dtype=np.float32)
            filt_m = []

        merged_s = np.vstack([filt_s, new_s]) if len(filt_s) > 0 else new_s
        merged_c = np.vstack([filt_c, new_c]) if len(filt_c) > 0 else new_c
        merged_m = filt_m + list(new_m)

        # Enforce per-video diversity cap before FIFO capacity truncation
        limit = normalize_per_video_limit(max_per_video)
        if limit is not None:
            per_video_idx = select_balanced_indices_per_video(merged_m, limit)
            if len(per_video_idx) < len(merged_m):
                merged_s = merged_s[per_video_idx]
                merged_c = merged_c[per_video_idx]
                merged_m = [merged_m[i] for i in per_video_idx]

        # Enforce FIFO capacity (retain the most recent `capacity` items)
        if len(merged_m) > capacity:
            merged_s = merged_s[-capacity:]
            merged_c = merged_c[-capacity:]
            merged_m = merged_m[-capacity:]

        return merged_s, merged_c, merged_m
