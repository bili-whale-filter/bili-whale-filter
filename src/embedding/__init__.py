"""Dual-view embedding extractors (`Model2Vec` default CPU backend and optional `Teacher` [teacher])."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import BaseDualViewEncoder, VideoContextVectors, split_subtitle_chunks
from .m2v_encoder import Model2VecDualViewEncoder
from .teacher_encoder import TeacherDualViewEncoder
from .wordpiece import encode_with_wordpiece_f32, wordpiece_tokenize


def create_encoder(
    backend: str | None,
    emb_cfg: dict[str, Any],
    cache_dir: Path | str | None = None,
) -> BaseDualViewEncoder:
    """Instantiate dual-view encoder for `'m2v'` (default CPU) or `'teacher'` ([teacher])."""
    resolved = (backend or emb_cfg.get("backend") or "m2v").strip().lower()
    if resolved in ("m2v", "model2vec", "ritrieve"):
        return Model2VecDualViewEncoder(emb_cfg, cache_dir=cache_dir)
    if resolved in ("teacher", "transformers", "hf"):
        return TeacherDualViewEncoder(emb_cfg, cache_dir=cache_dir)
    raise ValueError(f"Unsupported embedding backend '{resolved}'. Expected 'm2v' or 'teacher'.")


__all__ = [
    "BaseDualViewEncoder",
    "Model2VecDualViewEncoder",
    "TeacherDualViewEncoder",
    "VideoContextVectors",
    "create_encoder",
    "encode_with_wordpiece_f32",
    "split_subtitle_chunks",
    "wordpiece_tokenize",
]
