"""Generic PyTorch / HuggingFace Teacher Dual-View Encoder (`[teacher]`).

Supports arbitrary encoder or decoder-only HuggingFace / SentenceTransformer
models configured via `config/settings.yaml` (`embedding.teacher_model_name_or_path`
or `embedding.model_name_or_path`), with configurable pooling (`auto`, `mean`,
`cls`, `last_token`) and dynamic embedding dimension inference.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from src.embedding.base import BaseDualViewEncoder, ProgressCallback

if TYPE_CHECKING:
    from torch import Tensor

logger = logging.getLogger(__name__)

_VALID_POOLING = {"auto", "mean", "cls", "last_token"}
_VALID_LOADERS = {"auto", "transformers", "sentence_transformers"}
_DECODER_MODEL_TYPES = {
    "qwen2",
    "qwen2_moe",
    "qwen3",
    "qwen3_moe",
    "llama",
    "mistral",
    "mistral3",
    "gemma",
    "gemma2",
    "gemma3",
    "phi",
    "phi3",
    "phi4",
    "starcoder",
    "internlm2",
    "deepseek_v2",
    "deepseek_v3",
    "yi",
    "baichuan",
    "glm",
    "olmo",
    "olmo2",
}


def pool_hidden_states(
    last_hidden_state: Tensor,
    attention_mask: Tensor,
    mode: str = "mean",
) -> Tensor:
    """Pool token hidden states using `'mean'`, `'cls'`, or `'last_token'`."""
    import torch

    if mode == "cls":
        return last_hidden_state[:, 0]

    if mode == "last_token":
        left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
        if left_padding:
            return last_hidden_state[:, -1]
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_state.shape[0]
        return last_hidden_state[
            torch.arange(batch_size, device=last_hidden_state.device),
            sequence_lengths,
        ]

    if mode == "mean":
        mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
        summed = (last_hidden_state * mask).sum(dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        return summed / counts

    raise ValueError(f"Unsupported pooling mode '{mode}'. Expected one of {sorted(_VALID_POOLING - {'auto'})}.")


def _read_model_json_file(model_name_or_path: str, filename: str) -> Any | None:
    """Read a JSON config file from a local model directory or cached HF Hub repo."""
    local_file = Path(model_name_or_path) / filename
    if local_file.is_file():
        try:
            return json.loads(local_file.read_text(encoding="utf-8"))
        except Exception:
            return None

    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(repo_id=model_name_or_path, filename=filename)
        if isinstance(cached, str) and Path(cached).is_file():
            return json.loads(Path(cached).read_text(encoding="utf-8"))
    except Exception:
        pass
    return None


def _has_st_custom_projection(model_name_or_path: str) -> bool:
    """Return True when cached/local SentenceTransformer `modules.json` defines extra Dense/projection modules."""
    modules = _read_model_json_file(model_name_or_path, "modules.json")
    if not isinstance(modules, list):
        return False
    return any("Dense" in str(mod.get("type", "")) for mod in modules if isinstance(mod, dict))


class TeacherDualViewEncoder(BaseDualViewEncoder):
    """Config-driven PyTorch / HuggingFace dual-view encoder for arbitrary teacher models."""

    _cache_filename = "video_context_cache_teacher.npz"

    def __init__(
        self,
        emb_cfg: dict[str, Any],
        cache_dir: Path | str | None = None,
    ) -> None:
        model_name = str(
            emb_cfg.get("teacher_model_name_or_path")
            or emb_cfg.get("model_name_or_path")
            or ""
        ).strip()

        pooling_cfg = str(
            emb_cfg.get("teacher_pooling") or emb_cfg.get("pooling") or "auto"
        ).strip().lower()
        if pooling_cfg not in _VALID_POOLING:
            raise ValueError(
                f"Invalid teacher_pooling '{pooling_cfg}'. Expected one of {sorted(_VALID_POOLING)}."
            )

        loader_cfg = str(emb_cfg.get("teacher_loader") or "auto").strip().lower()
        if loader_cfg not in _VALID_LOADERS:
            raise ValueError(
                f"Invalid teacher_loader '{loader_cfg}'. Expected one of {sorted(_VALID_LOADERS)}."
            )

        self.pooling_cfg = pooling_cfg
        self._loader_cfg = loader_cfg
        self.batch_size = int(
            emb_cfg.get("teacher_batch_size", emb_cfg.get("batch_size", 16))
        )
        self.max_length = int(emb_cfg.get("max_length", 1024))
        self._dim_hint = int(emb_cfg.get("teacher_dim") or emb_cfg.get("dim") or 0)

        self._dev_cfg = str(emb_cfg.get("device", "auto"))
        self._dtype_cfg = str(emb_cfg.get("dtype", "auto"))
        self._device_resolved: str | None = None
        self._dtype_resolved: Any = None
        self._resolved_pooling: str | None = None

        self._tokenizer: Any = None
        self._st_model: Any = None

        super().__init__(emb_cfg, cache_dir=cache_dir, model_name=model_name)
        self.struct_instruction = str(
            emb_cfg.get("teacher_struct_instruction", emb_cfg.get("struct_instruction", ""))
        )
        self.content_instruction = str(
            emb_cfg.get("teacher_content_instruction", emb_cfg.get("content_instruction", ""))
        )
        if self._dim_hint == 0 and self._video_cache:
            self._dim_hint = int(next(iter(self._video_cache.values())).meta_vec.shape[0])

    @property
    def dim(self) -> int:
        if self._st_model is not None:
            st_dim = self._st_model.get_sentence_embedding_dimension()
            if st_dim:
                return int(st_dim)
        if (
            self._model is not None
            and hasattr(self._model, "config")
            and hasattr(self._model.config, "hidden_size")
        ):
            return int(self._model.config.hidden_size)
        return self._dim_hint

    @property
    def device(self) -> str:
        if self._device_resolved is None:
            try:
                import torch
            except ImportError as exc:
                raise ImportError(
                    "Teacher embedding backend requires optional `[teacher]` dependencies. "
                    "Install with: pip install -e .[teacher]"
                ) from exc

            if self._dev_cfg == "auto":
                self._device_resolved = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                self._device_resolved = self._dev_cfg
        return self._device_resolved

    @property
    def dtype(self) -> Any:
        if self._dtype_resolved is None:
            import torch

            dev = self.device
            if dev == "cpu":
                self._dtype_resolved = torch.float32
            elif self._dtype_cfg == "bfloat16" and torch.cuda.is_bf16_supported():
                self._dtype_resolved = torch.bfloat16
            elif self._dtype_cfg == "auto":
                self._dtype_resolved = (
                    torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                )
            elif self._dtype_cfg in ("float16", "bfloat16"):
                self._dtype_resolved = torch.float16
            else:
                self._dtype_resolved = torch.float32
        return self._dtype_resolved

    def _detect_pooling_mode(self) -> str:
        if self.pooling_cfg != "auto":
            return self.pooling_cfg

        st_pool = _read_model_json_file(self.model_name, "1_Pooling/config.json")
        if isinstance(st_pool, dict):
            if st_pool.get("pooling_mode_lasttoken"):
                return "last_token"
            if st_pool.get("pooling_mode_cls_token") and not st_pool.get(
                "pooling_mode_mean_tokens"
            ):
                return "cls"
            if st_pool.get("pooling_mode_mean_tokens"):
                return "mean"

        cfg = getattr(self._model, "config", None)
        if cfg is not None:
            is_decoder = bool(getattr(cfg, "is_decoder", False))
            is_enc_dec = bool(getattr(cfg, "is_encoder_decoder", False))
            model_type = str(getattr(cfg, "model_type", "")).lower()
            archs = [str(a) for a in (getattr(cfg, "architectures", None) or [])]
            has_causal_arch = any(
                a.endswith(("CausalLM", "LMHeadModel", "ForGeneration")) for a in archs
            )
            tok_left_pad = bool(
                self._tokenizer is not None
                and getattr(self._tokenizer, "padding_side", "") == "left"
                and not is_enc_dec
            )
            if (
                is_decoder
                or model_type in _DECODER_MODEL_TYPES
                or has_causal_arch
                or tok_left_pad
            ):
                return "last_token"
        return "mean"

    def _ensure_loaded(self) -> None:
        if self._st_model is not None or (
            self._model is not None and self._tokenizer is not None
        ):
            return

        if not self.model_name:
            raise ValueError(
                "Teacher 后端未配置模型路径。请在 config/settings.yaml 中设置 "
                "embedding.teacher_model_name_or_path（或 embedding.model_name_or_path）"
                "为 HuggingFace Repo ID 或本地模型目录。"
            )

        t0 = time.perf_counter()
        try:
            import torch  # noqa: F401
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "Teacher embedding backend requires optional `[teacher]` dependencies. "
                "Install with: pip install -e .[teacher]"
            ) from exc

        use_st = self._loader_cfg == "sentence_transformers" or (
            self._loader_cfg == "auto" and _has_st_custom_projection(self.model_name)
        )
        if use_st:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                if self._loader_cfg == "sentence_transformers":
                    raise ImportError(
                        "`sentence-transformers` is required for teacher_loader='sentence_transformers'. "
                        "Install with: pip install -e .[teacher]"
                    ) from exc
                use_st = False

        if use_st:
            from sentence_transformers import SentenceTransformer

            logger.info(
                "Loading teacher SentenceTransformer '%s' on device=%s ...",
                self.model_name,
                self.device,
            )
            try:
                self._st_model = SentenceTransformer(
                    self.model_name, device=self.device, local_files_only=True
                )
            except Exception:
                self._st_model = SentenceTransformer(
                    self.model_name, device=self.device
                )
            self._st_model.max_seq_length = self.max_length
            self.model_load_time_sec = time.perf_counter() - t0
            return

        logger.info(
            "Loading teacher embedding model '%s' on device=%s, dtype=%s ...",
            self.model_name,
            self.device,
            self.dtype,
        )
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, local_files_only=True
            )
        except Exception:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        if self._tokenizer.pad_token is None and self._tokenizer.eos_token is not None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        try:
            self._model = self._load_auto_model(AutoModel, local_files_only=True)
        except Exception:
            self._model = self._load_auto_model(AutoModel, local_files_only=False)

        self._model = self._model.to(self.device)
        self._model.eval()
        self._resolved_pooling = self._detect_pooling_mode()
        self.model_load_time_sec = time.perf_counter() - t0

    def _load_auto_model(self, auto_model_cls: Any, local_files_only: bool) -> Any:
        try:
            return auto_model_cls.from_pretrained(
                self.model_name,
                dtype=self.dtype,
                local_files_only=local_files_only,
            )
        except TypeError:
            return auto_model_cls.from_pretrained(
                self.model_name,
                torch_dtype=self.dtype,
                local_files_only=local_files_only,
            )

    def encode_texts(
        self,
        texts: list[str],
        prefix: str = "",
        on_batch_done: ProgressCallback | None = None,
    ) -> np.ndarray:
        """Encode strings into L2-normalized `(N, D)` float32 numpy vectors."""
        n_total = len(texts)
        if n_total == 0:
            return np.zeros((0, self.dim), dtype=np.float32)

        self._ensure_loaded()
        formatted = [f"{prefix}{t}" if prefix else t for t in texts]

        # Deduplicate identical formatted strings within the batch call
        unique_texts: list[str] = []
        text_to_uid: dict[str, int] = {}
        inv_indices = np.empty(n_total, dtype=np.int32)
        for i, ft in enumerate(formatted):
            uid = text_to_uid.get(ft)
            if uid is None:
                uid = len(unique_texts)
                text_to_uid[ft] = uid
                unique_texts.append(ft)
            inv_indices[i] = uid

        n_unique = len(unique_texts)
        length_order = np.argsort([len(t) for t in unique_texts], kind="mergesort")
        sorted_unique = [unique_texts[i] for i in length_order]

        sorted_vecs_list: list[np.ndarray] = []

        if self._st_model is not None:
            for start in range(0, n_unique, self.batch_size):
                batch_texts = sorted_unique[start : start + self.batch_size]
                vecs = self._st_model.encode(
                    batch_texts,
                    batch_size=len(batch_texts),
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )
                sorted_vecs_list.append(np.asarray(vecs, dtype=np.float32))
                if on_batch_done is not None:
                    done_unique = min(n_unique, start + len(batch_texts))
                    on_batch_done(int(round(done_unique * n_total / max(1, n_unique))), n_total)
        else:
            import torch

            assert self._tokenizer is not None and self._model is not None
            pooling_mode = self._resolved_pooling or self._detect_pooling_mode()

            with torch.inference_mode():
                for start in range(0, n_unique, self.batch_size):
                    batch_texts = sorted_unique[start : start + self.batch_size]
                    batch_dict = self._tokenizer(
                        batch_texts,
                        max_length=self.max_length,
                        padding=True,
                        truncation=True,
                        return_tensors="pt",
                    ).to(self.device)

                    outputs = self._model(**batch_dict)
                    pooled = pool_hidden_states(
                        outputs.last_hidden_state,
                        batch_dict["attention_mask"],
                        mode=pooling_mode,
                    )
                    normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
                    sorted_vecs_list.append(normalized.float().cpu().numpy())

                    if on_batch_done is not None:
                        done_unique = min(n_unique, start + len(batch_texts))
                        on_batch_done(int(round(done_unique * n_total / max(1, n_unique))), n_total)

        sorted_vecs = np.vstack(sorted_vecs_list).astype(np.float32)
        unique_vecs = np.empty_like(sorted_vecs)
        unique_vecs[length_order] = sorted_vecs
        return unique_vecs[inv_indices]
