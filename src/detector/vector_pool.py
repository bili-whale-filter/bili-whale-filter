"""Dynamic FIFO dual vector pool with embedding drift detection."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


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
    ) -> None:
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.capacity = int(capacity)
        self.dim = int(dim or 0)
        self.drift_threshold = float(drift_threshold)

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
        drift_report = self.check_drift(struct_vecs)
        self.pos_struct, self.pos_content, self.pos_meta = self._fifo_merge(
            self.pos_struct,
            self.pos_content,
            self.pos_meta,
            struct_vecs,
            content_vecs,
            meta_items,
            self.capacity,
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

        # Enforce FIFO capacity (retain the most recent `capacity` items)
        if len(merged_m) > capacity:
            merged_s = merged_s[-capacity:]
            merged_c = merged_c[-capacity:]
            merged_m = merged_m[-capacity:]

        return merged_s, merged_c, merged_m
