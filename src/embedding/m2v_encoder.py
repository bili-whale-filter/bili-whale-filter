"""Lightweight CPU Dual-View Encoder powered by Model2Vec (`ritrieve-zh-v1-m2v`, 256d F16)."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.config import resolve_project_path
from src.embedding.base import BaseDualViewEncoder, ProgressCallback

logger = logging.getLogger(__name__)


class Model2VecDualViewEncoder(BaseDualViewEncoder):
    """Default pure-CPU 256-dim dual-view static encoder sharing weights with userscript."""

    _cache_filename = "video_context_cache_m2v.npz"

    DEFAULT_LOCAL_DIR = "data/models/ritrieve-zh-v1-m2v"
    DEFAULT_REPO_ID = "bili-whale-filter/ritrieve-zh-v1-m2v"

    def __init__(
        self,
        emb_cfg: dict[str, Any],
        cache_dir: Path | str | None = None,
    ) -> None:
        local_dir_raw = str(emb_cfg.get("m2v_local_dir") or "").strip()
        repo_id_raw = str(emb_cfg.get("m2v_model_name_or_path") or "").strip()
        self.local_dir_cfg = local_dir_raw or self.DEFAULT_LOCAL_DIR
        self.repo_id = repo_id_raw or self.DEFAULT_REPO_ID
        self._dim_hint = int(emb_cfg.get("m2v_dim", 256))
        self.batch_size = int(
            emb_cfg.get("m2v_batch_size", max(64, int(emb_cfg.get("batch_size", 128))))
        )
        self._emb_f32: np.ndarray | None = None

        source, is_local = self._resolve_model_source()
        is_custom_local = bool(
            is_local
            and local_dir_raw
            and resolve_project_path(local_dir_raw) != resolve_project_path(self.DEFAULT_LOCAL_DIR)
        )
        resolved_model_name = str(Path(source)) if is_custom_local else self.repo_id

        super().__init__(emb_cfg, cache_dir=cache_dir, model_name=resolved_model_name)
        # Static Model2Vec is symmetric without instruction prompts
        self.struct_instruction = ""
        self.content_instruction = ""

    @property
    def dim(self) -> int:
        if self._emb_f32 is not None:
            return int(self._emb_f32.shape[1])
        return self._dim_hint

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def dtype(self) -> str:
        return "float16->float32"

    def _resolve_model_source(self) -> tuple[str, bool]:
        local_path = resolve_project_path(self.local_dir_cfg)
        if (local_path / "model.safetensors").exists() and (local_path / "tokenizer.json").exists():
            return str(local_path), True
        return self.repo_id, False

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._emb_f32 is not None:
            return
        t0 = time.perf_counter()
        from model2vec import StaticModel

        source, is_local = self._resolve_model_source()
        if is_local:
            logger.info("Loading local Model2Vec static model from %s", source)
            model = StaticModel.from_pretrained(source)
        else:
            logger.info("Loading Model2Vec static model from Hugging Face: %s", source)
            try:
                from huggingface_hub import snapshot_download

                try:
                    cached_dir = snapshot_download(repo_id=source, local_files_only=True)
                except Exception:
                    cached_dir = snapshot_download(repo_id=source, local_files_only=False)
                model = StaticModel.from_pretrained(cached_dir)
            except Exception:
                model = StaticModel.from_pretrained(source)

        self._model = model
        self._emb_f32 = np.asarray(model.embedding, dtype=np.float32)
        self.model_load_time_sec = time.perf_counter() - t0
        logger.info(
            "Model2Vec loaded in %.2fs (vocab=%d, dim=%d)",
            self.model_load_time_sec,
            self._emb_f32.shape[0],
            self._emb_f32.shape[1],
        )

    def encode_texts(
        self,
        texts: list[str],
        prefix: str = "",  # noqa: ARG002 - accepted for API parity with TeacherDualViewEncoder
        on_batch_done: ProgressCallback | None = None,
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        self._ensure_loaded()
        assert self._model is not None and self._emb_f32 is not None

        dim = self.dim
        unique_texts: list[str] = []
        unique_index: dict[str, int] = {}
        inverse: list[int] = []
        for t in texts:
            norm_t = t or ""
            pos = unique_index.get(norm_t)
            if pos is None:
                pos = len(unique_texts)
                unique_index[norm_t] = pos
                unique_texts.append(norm_t)
            inverse.append(pos)

        n_unique = len(unique_texts)
        unique_vecs = np.zeros((n_unique, dim), dtype=np.float32)
        tokenizer = self._model.tokenizer
        emb = self._emb_f32

        processed = 0
        for start in range(0, n_unique, self.batch_size):
            batch = unique_texts[start : start + self.batch_size]
            encoded = tokenizer.encode_batch(batch, add_special_tokens=False)
            for row_offset, enc in enumerate(encoded):
                ids = enc.ids
                if not ids:
                    continue
                vec = emb[ids].mean(axis=0, dtype=np.float32)
                norm = float(np.linalg.norm(vec))
                if norm > 1e-12:
                    unique_vecs[start + row_offset] = vec / norm
            processed += len(batch)
            if on_batch_done is not None:
                mapped_done = int(round(len(texts) * (processed / max(1, n_unique))))
                on_batch_done(mapped_done, len(texts))

        if on_batch_done is not None:
            on_batch_done(len(texts), len(texts))

        return unique_vecs[inverse].astype(np.float32)
