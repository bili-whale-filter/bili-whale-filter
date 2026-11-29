"""Contrastive Dual-Pool k-NN + Standardized Multi-View Scorer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.detector.vector_pool import (
    DynamicDualVectorPool,
    resolve_max_neighbors_per_video,
    topk_mean_from_sim_matrix,
)
from src.preprocessing.cleaner import (
    compute_ai_rhetoric_score,
    compute_punctuation_norm_score,
)


@dataclass
class ScoreBreakdown:
    rpid: int
    final_score: float
    threshold: float
    strict_threshold: float
    is_ai: bool
    is_strict_ai: bool
    sim_pos: float
    sim_neg: float
    delta_style: float
    delta_content: float
    s_rhetoric: float
    s_meta: float
    s_sub_global: float
    s_spread: float
    s_punct: float
    has_subtitle: bool
    nearest_pos_samples: list[dict[str, Any]] = field(default_factory=list)


class ContrastiveKNNScorer:
    """Computes final AI score using Mean-Centered Dual-Pool k-NN and Z-Score Standardized features."""

    def __init__(
        self,
        pool: DynamicDualVectorPool,
        det_cfg: dict[str, Any] | None = None,
    ) -> None:
        self.pool = pool
        cfg = det_cfg or {}

        cal = pool.calibrated_params or {}
        self.top_k = int(cal.get("top_k", cfg.get("top_k", 5)))
        self.max_neighbors_per_video = resolve_max_neighbors_per_video(cfg, cal)
        self.alpha = float(
            cal.get("contrastive_alpha", cfg.get("contrastive_alpha", 0.85))
        )
        self.threshold = float(
            cal.get("threshold", cfg.get("default_threshold", 0.45))
        )
        self.strict_threshold = float(
            cal.get("strict_threshold", self.threshold + 0.18)
        )

        w_cfg = cal.get("weights") or cfg.get("weights") or {}
        self.w_style = float(w_cfg.get("w_style", 0.45))
        self.w_content = float(w_cfg.get("w_content", 0.30))
        self.w_rhetoric = float(w_cfg.get("w_rhetoric", 0.15))
        self.w_meta = float(w_cfg.get("w_meta", 0.03))
        self.w_sub_global = float(w_cfg.get("w_sub_global", 0.04))
        self.w_punct = float(w_cfg.get("w_punct", 0.03))

        self.feature_stats: dict[str, dict[str, float]] = cal.get("feature_stats") or {}

        # Precompute mean-centered whitened pools
        self.mean_s, self.mean_c = pool.get_whitening_means()
        self.ws_pos = pool.apply_mean_centering(pool.pos_struct, self.mean_s)
        self.ws_neg = pool.apply_mean_centering(pool.neg_struct, self.mean_s)
        self.wc_pos = pool.apply_mean_centering(pool.pos_content, self.mean_c)
        self.wc_neg = pool.apply_mean_centering(pool.neg_content, self.mean_c)

        # O(1) index lookup for self-rpid exclusion
        self.pos_rpid_to_idx: dict[int, int] = {
            int(m["rpid"]): i
            for i, m in enumerate(pool.pos_meta)
            if m.get("rpid") is not None
        }
        self.neg_rpid_to_idx: dict[int, int] = {
            int(m["rpid"]): i
            for i, m in enumerate(pool.neg_meta)
            if m.get("rpid") is not None
        }
        self.pos_bvids: list[str] = [
            str(m.get("bvid", "") or "").strip() for m in pool.pos_meta
        ]
        self.neg_bvids: list[str] = [
            str(m.get("bvid", "") or "").strip() for m in pool.neg_meta
        ]

    def _z(self, name: str, val: float) -> float:
        stat = self.feature_stats.get(name)
        if not stat:
            return val
        mean = float(stat.get("mean", 0.0))
        std = float(stat.get("std", 1.0))
        if std < 1e-5:
            std = 1.0
        return (val - mean) / std

    def score_single(
        self,
        struct_vec: np.ndarray,
        features: dict[str, float],
        rpid: int = 0,
        exclude_self_rpid: bool = True,
        content_vec: np.ndarray | None = None,
        clean_content: str = "",
    ) -> ScoreBreakdown:
        """Score a single comment given its structural vector, optional content vector, and features."""
        ws_q = self.pool.apply_mean_centering(struct_vec, self.mean_s)
        sim_pos, nearest_pos = self._topk_similarity(
            query_vec=ws_q,
            pool_vecs=self.ws_pos,
            pool_meta=self.pool.pos_meta,
            k=self.top_k,
            exclude_rpid=rpid if exclude_self_rpid else None,
            return_neighbors=True,
            rpid_to_idx=self.pos_rpid_to_idx,
            pool_bvids=self.pos_bvids,
            max_per_video=self.max_neighbors_per_video,
        )
        sim_neg, _ = self._topk_similarity(
            query_vec=ws_q,
            pool_vecs=self.ws_neg,
            pool_meta=self.pool.neg_meta,
            k=self.top_k,
            exclude_rpid=rpid if exclude_self_rpid else None,
            return_neighbors=False,
            rpid_to_idx=self.neg_rpid_to_idx,
            pool_bvids=self.neg_bvids,
            max_per_video=self.max_neighbors_per_video,
        )
        delta_struct = sim_pos - self.alpha * sim_neg

        if content_vec is not None and len(self.wc_pos) > 0:
            wc_q = self.pool.apply_mean_centering(content_vec, self.mean_c)
            c_pos, _ = self._topk_similarity(
                query_vec=wc_q,
                pool_vecs=self.wc_pos,
                pool_meta=self.pool.pos_meta,
                k=self.top_k,
                exclude_rpid=rpid if exclude_self_rpid else None,
                return_neighbors=False,
                rpid_to_idx=self.pos_rpid_to_idx,
                pool_bvids=self.pos_bvids,
                max_per_video=self.max_neighbors_per_video,
            )
            c_neg, _ = self._topk_similarity(
                query_vec=wc_q,
                pool_vecs=self.wc_neg,
                pool_meta=self.pool.neg_meta,
                k=self.top_k,
                exclude_rpid=rpid if exclude_self_rpid else None,
                return_neighbors=False,
                rpid_to_idx=self.neg_rpid_to_idx,
                pool_bvids=self.neg_bvids,
                max_per_video=self.max_neighbors_per_video,
            )
            delta_content = c_pos - self.alpha * c_neg
        else:
            delta_content = delta_struct

        s_meta = float(features.get("s_meta", 0.0))
        s_sub_global = float(features.get("s_sub_global", 0.0))
        s_spread = float(features.get("s_spread", 0.0))
        s_punct = float(
            features.get(
                "s_punct",
                compute_punctuation_norm_score(clean_content) if clean_content else 0.0,
            )
        )
        s_rhetoric = float(
            features.get(
                "s_rhetoric",
                compute_ai_rhetoric_score(clean_content) if clean_content else 0.0,
            )
        )
        has_sub = float(features.get("has_subtitle", 0.0)) > 0.5

        z_struct = self._z("delta_struct", delta_struct)
        z_content = self._z("delta_content", delta_content)
        z_rhet = self._z("s_rhetoric", s_rhetoric)
        z_meta = self._z("s_meta", s_meta)
        z_sub = self._z("s_sub_global", s_sub_global)
        z_punct = self._z("s_punct", s_punct)

        if has_sub:
            final_score = (
                self.w_style * z_struct
                + self.w_content * z_content
                + self.w_rhetoric * z_rhet
                + self.w_meta * z_meta
                + self.w_sub_global * z_sub
                + self.w_punct * z_punct
            )
        else:
            eff_w_s = self.w_style + 0.35 * self.w_sub_global
            eff_w_c = self.w_content + 0.35 * self.w_sub_global
            eff_w_m = self.w_meta + 0.30 * self.w_sub_global
            final_score = (
                eff_w_s * z_struct
                + eff_w_c * z_content
                + self.w_rhetoric * z_rhet
                + eff_w_m * z_meta
                + self.w_punct * z_punct
            )

        return ScoreBreakdown(
            rpid=rpid,
            final_score=round(float(final_score), 4),
            threshold=round(self.threshold, 4),
            strict_threshold=round(self.strict_threshold, 4),
            is_ai=bool(final_score >= self.threshold),
            is_strict_ai=bool(final_score >= self.strict_threshold),
            sim_pos=round(sim_pos, 4),
            sim_neg=round(sim_neg, 4),
            delta_style=round(delta_struct, 4),
            delta_content=round(delta_content, 4),
            s_rhetoric=round(s_rhetoric, 4),
            s_meta=round(s_meta, 4),
            s_sub_global=round(s_sub_global, 4),
            s_spread=round(s_spread, 4),
            s_punct=round(s_punct, 4),
            has_subtitle=has_sub,
            nearest_pos_samples=nearest_pos,
        )

    def score_batch(
        self,
        struct_vecs: np.ndarray,
        content_vecs: np.ndarray | None,
        features_list: list[dict[str, float]],
        rpids: list[int],
        exclude_self_rpid: bool = True,
        return_neighbors: bool = False,
    ) -> list[ScoreBreakdown]:
        """Vectorized batch k-NN scoring using matrix multiplication (`(N, D) @ (D, M)`)."""
        n = len(struct_vecs)
        if n == 0:
            return []

        ws_q = self.pool.apply_mean_centering(struct_vecs, self.mean_s)
        sim_pos_arr, neighbors_list = self._batch_topk_similarity(
            query_vecs=ws_q,
            pool_vecs=self.ws_pos,
            pool_meta=self.pool.pos_meta,
            k=self.top_k,
            rpids=rpids if exclude_self_rpid else None,
            rpid_to_idx=self.pos_rpid_to_idx,
            return_neighbors=return_neighbors,
            pool_bvids=self.pos_bvids,
            max_per_video=self.max_neighbors_per_video,
        )
        sim_neg_arr, _ = self._batch_topk_similarity(
            query_vecs=ws_q,
            pool_vecs=self.ws_neg,
            pool_meta=self.pool.neg_meta,
            k=self.top_k,
            rpids=rpids if exclude_self_rpid else None,
            rpid_to_idx=self.neg_rpid_to_idx,
            return_neighbors=False,
            pool_bvids=self.neg_bvids,
            max_per_video=self.max_neighbors_per_video,
        )
        delta_struct_arr = sim_pos_arr - self.alpha * sim_neg_arr

        if content_vecs is not None and len(self.wc_pos) > 0:
            wc_q = self.pool.apply_mean_centering(content_vecs, self.mean_c)
            c_pos_arr, _ = self._batch_topk_similarity(
                query_vecs=wc_q,
                pool_vecs=self.wc_pos,
                pool_meta=self.pool.pos_meta,
                k=self.top_k,
                rpids=rpids if exclude_self_rpid else None,
                rpid_to_idx=self.pos_rpid_to_idx,
                return_neighbors=False,
                pool_bvids=self.pos_bvids,
                max_per_video=self.max_neighbors_per_video,
            )
            c_neg_arr, _ = self._batch_topk_similarity(
                query_vecs=wc_q,
                pool_vecs=self.wc_neg,
                pool_meta=self.pool.neg_meta,
                k=self.top_k,
                rpids=rpids if exclude_self_rpid else None,
                rpid_to_idx=self.neg_rpid_to_idx,
                return_neighbors=False,
                pool_bvids=self.neg_bvids,
                max_per_video=self.max_neighbors_per_video,
            )
            delta_content_arr = c_pos_arr - self.alpha * c_neg_arr
        else:
            delta_content_arr = delta_struct_arr

        results: list[ScoreBreakdown] = []
        eff_w_s = self.w_style + 0.35 * self.w_sub_global
        eff_w_c = self.w_content + 0.35 * self.w_sub_global
        eff_w_m = self.w_meta + 0.30 * self.w_sub_global
        tau = round(self.threshold, 4)
        strict_tau = round(self.strict_threshold, 4)

        for i in range(n):
            feats = features_list[i]
            d_s = float(delta_struct_arr[i])
            d_c = float(delta_content_arr[i])
            s_meta = float(feats.get("s_meta", 0.0))
            s_sub_global = float(feats.get("s_sub_global", 0.0))
            s_spread = float(feats.get("s_spread", 0.0))
            s_punct = float(feats.get("s_punct", 0.0))
            s_rhetoric = float(feats.get("s_rhetoric", 0.0))
            has_sub = float(feats.get("has_subtitle", 0.0)) > 0.5

            z_struct = self._z("delta_struct", d_s)
            z_content = self._z("delta_content", d_c)
            z_rhet = self._z("s_rhetoric", s_rhetoric)
            z_meta = self._z("s_meta", s_meta)
            z_sub = self._z("s_sub_global", s_sub_global)
            z_punct = self._z("s_punct", s_punct)

            if has_sub:
                final_score = (
                    self.w_style * z_struct
                    + self.w_content * z_content
                    + self.w_rhetoric * z_rhet
                    + self.w_meta * z_meta
                    + self.w_sub_global * z_sub
                    + self.w_punct * z_punct
                )
            else:
                final_score = (
                    eff_w_s * z_struct
                    + eff_w_c * z_content
                    + self.w_rhetoric * z_rhet
                    + eff_w_m * z_meta
                    + self.w_punct * z_punct
                )

            results.append(
                ScoreBreakdown(
                    rpid=int(rpids[i]),
                    final_score=round(float(final_score), 4),
                    threshold=tau,
                    strict_threshold=strict_tau,
                    is_ai=bool(final_score >= self.threshold),
                    is_strict_ai=bool(final_score >= self.strict_threshold),
                    sim_pos=round(float(sim_pos_arr[i]), 4),
                    sim_neg=round(float(sim_neg_arr[i]), 4),
                    delta_style=round(d_s, 4),
                    delta_content=round(d_c, 4),
                    s_rhetoric=round(s_rhetoric, 4),
                    s_meta=round(s_meta, 4),
                    s_sub_global=round(s_sub_global, 4),
                    s_spread=round(s_spread, 4),
                    s_punct=round(s_punct, 4),
                    has_subtitle=has_sub,
                    nearest_pos_samples=neighbors_list[i] if return_neighbors else [],
                )
            )
        return results

    @staticmethod
    def _batch_topk_similarity(
        query_vecs: np.ndarray,
        pool_vecs: np.ndarray,
        pool_meta: list[dict[str, Any]],
        k: int = 5,
        rpids: list[int] | None = None,
        rpid_to_idx: dict[int, int] | None = None,
        return_neighbors: bool = False,
        pool_bvids: list[str] | None = None,
        max_per_video: int | None = None,
    ) -> tuple[np.ndarray, list[list[dict[str, Any]]]]:
        n_q = len(query_vecs)
        n_p = len(pool_vecs)
        if n_p == 0 or n_q == 0:
            return np.zeros(n_q, dtype=np.float32), [[] for _ in range(n_q)]

        sims_mat = query_vecs @ pool_vecs.T  # (n_q, n_p)
        if rpids is not None:
            idx_map = rpid_to_idx
            if idx_map is None and len(pool_meta) == n_p:
                idx_map = {
                    int(m["rpid"]): i
                    for i, m in enumerate(pool_meta)
                    if m.get("rpid") is not None
                }
            if idx_map:
                for row_idx, rpid in enumerate(rpids):
                    col_idx = idx_map.get(rpid)
                    if col_idx is not None:
                        sims_mat[row_idx, col_idx] = -2.0

        bvids = pool_bvids
        if bvids is None and max_per_video is not None and len(pool_meta) == n_p:
            bvids = [str(m.get("bvid", "") or "").strip() for m in pool_meta]

        want_top = min(3, max(1, int(k))) if (return_neighbors and len(pool_meta) == n_p) else 0
        mean_sims, top_indices = topk_mean_from_sim_matrix(
            sims_mat,
            k=k,
            pool_bvids=bvids,
            max_per_video=max_per_video,
            return_top_indices=want_top,
        )

        neighbors_all: list[list[dict[str, Any]]] = []
        if want_top > 0:
            for row_idx, cols in enumerate(top_indices):
                row_neighbors = []
                for col_idx in cols:
                    m = pool_meta[col_idx]
                    row_neighbors.append(
                        {
                            "rpid": m.get("rpid"),
                            "bvid": m.get("bvid"),
                            "uname": m.get("uname"),
                            "masked_content": m.get("masked_content", ""),
                            "sim": round(float(sims_mat[row_idx, col_idx]), 4),
                        }
                    )
                neighbors_all.append(row_neighbors)
        return mean_sims, neighbors_all

    @classmethod
    def _topk_similarity(
        cls,
        query_vec: np.ndarray,
        pool_vecs: np.ndarray,
        pool_meta: list[dict[str, Any]],
        k: int = 5,
        exclude_rpid: int | None = None,
        return_neighbors: bool = False,
        rpid_to_idx: dict[int, int] | None = None,
        pool_bvids: list[str] | None = None,
        max_per_video: int | None = None,
    ) -> tuple[float, list[dict[str, Any]]]:
        if len(pool_vecs) == 0:
            return 0.0, []
        mean_arr, neighbors_all = cls._batch_topk_similarity(
            query_vecs=query_vec[None, :],
            pool_vecs=pool_vecs,
            pool_meta=pool_meta,
            k=k,
            rpids=[exclude_rpid] if exclude_rpid is not None else None,
            rpid_to_idx=rpid_to_idx,
            return_neighbors=return_neighbors,
            pool_bvids=pool_bvids,
            max_per_video=max_per_video,
        )
        neighbors = neighbors_all[0] if (return_neighbors and neighbors_all) else []
        return float(mean_arr[0]), neighbors
