"""Distill a SentenceTransformer into a compact F16 Model2Vec StaticModel."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_hf_token() -> None:
    if os.environ.get("HF_TOKEN"):
        return
    for candidate in (PROJECT_ROOT / "HF_token.env", PROJECT_ROOT / ".env"):
        if candidate.exists():
            for line in candidate.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                if stripped.startswith("HF_TOKEN="):
                    val = stripped.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        os.environ["HF_TOKEN"] = val
                        return
                elif "=" not in stripped:
                    os.environ["HF_TOKEN"] = stripped
                    return


def resolve_device(requested: str) -> str:
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def inspect_sentence_transformer_pipeline(st_model: Any) -> tuple[Any, list[Any], str]:
    """Inspect a SentenceTransformer pipeline and return `(auto_model, projection_modules, detected_pooling)`.

    Works for both plain encoder models (no Dense projection) and models with one or more
    trailing projection layers such as `richinfoai/ritrieve_zh_v1` (`2_Dense`).
    """
    modules = list(st_model) if hasattr(st_model, "__iter__") else []
    auto_model: Any = None
    projection_modules: list[Any] = []
    detected_pooling = "mean"

    for mod in modules:
        if auto_model is None and hasattr(mod, "auto_model"):
            auto_model = mod.auto_model
            continue

        if hasattr(mod, "pooling_mode_mean_tokens") or hasattr(mod, "pooling_mode_cls_token"):
            if getattr(mod, "pooling_mode_lasttoken", False):
                detected_pooling = "last_token"
            elif getattr(mod, "pooling_mode_cls_token", False) and not getattr(
                mod, "pooling_mode_mean_tokens", False
            ):
                detected_pooling = "cls"
            else:
                detected_pooling = "mean"
            continue

        if hasattr(mod, "linear"):
            projection_modules.append(mod)

    if auto_model is None:
        raise ValueError(
            "Unable to locate an `auto_model` transformer module inside SentenceTransformer pipeline."
        )
    return auto_model, projection_modules, detected_pooling


def apply_projection_modules(
    embeddings: np.ndarray,
    projection_modules: list[Any],
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Apply optional SentenceTransformer Dense projection modules sequentially on CPU float32."""
    arr = np.asarray(embeddings, dtype=np.float32)
    if not projection_modules:
        return arr, []

    import torch

    transitions: list[tuple[int, int]] = []
    tensor = torch.from_numpy(arr)
    with torch.no_grad():
        for mod in projection_modules:
            in_dim = int(tensor.shape[-1])
            linear = mod.linear.cpu().float()
            out = linear(tensor)
            act = getattr(mod, "activation_function", None)
            if act is not None:
                out = act(out)
            tensor = out
            transitions.append((in_dim, int(tensor.shape[-1])))
    return tensor.numpy(), transitions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Distill a SentenceTransformer into a compact F16 Model2Vec StaticModel."
    )
    parser.add_argument(
        "--model-id",
        default="richinfoai/ritrieve_zh_v1",
        help="Source Hugging Face model ID or local path (default: richinfoai/ritrieve_zh_v1)",
    )
    parser.add_argument(
        "--output-dir",
        default="data/models/ritrieve-zh-v1-m2v",
        help="Output directory for distilled StaticModel (default: data/models/ritrieve-zh-v1-m2v)",
    )
    parser.add_argument(
        "--pca-dim",
        type=int,
        default=256,
        help="Target PCA dimension (0 disables PCA; default: 256)",
    )
    parser.add_argument(
        "--sif-coefficient",
        type=float,
        default=1e-4,
        help="SIF token weighting coefficient (default: 1e-4)",
    )
    parser.add_argument(
        "--pooling",
        choices=["auto", "mean", "cls", "last_token"],
        default="auto",
        help="Token pooling strategy (default: auto-detect from SentenceTransformer)",
    )
    parser.add_argument(
        "--language",
        default="zh",
        help="Comma-separated language codes for StaticModel metadata (default: zh)",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Inference device for distillation (default: auto)",
    )
    parser.add_argument(
        "--push-hf",
        default=None,
        help="Optional Hugging Face model repo ID to upload the distilled model to",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _load_hf_token()

    try:
        from model2vec import StaticModel
        from model2vec.distill.distillation import (
            DType,
            _validate_parameters,
            apply_pca,
            clean_and_create_vocabulary,
            compute_weights,
            create_embeddings,
            quantize_embeddings,
            select_optimal_device,
            turn_tokens_into_ids,
        )
        from sentence_transformers import SentenceTransformer
        from skeletoken import TokenizerModel
        from skeletoken.external.transformers import reshape_embeddings
    except ImportError as exc:
        raise SystemExit(
            f"Missing optional [distill] dependencies ({exc}). Install with: pip install -e .[distill]"
        ) from exc

    t0 = time.time()
    out_path = Path(args.output_dir)
    out_dir = out_path if out_path.is_absolute() else PROJECT_ROOT / out_path
    out_dir.mkdir(parents=True, exist_ok=True)

    resolved_dev = resolve_device(args.device)
    print(f"Loading SentenceTransformer: {args.model_id} (device={resolved_dev})")
    st_model = SentenceTransformer(args.model_id, device=resolved_dev)
    auto_model, projection_modules, detected_pooling = inspect_sentence_transformer_pipeline(st_model)
    tokenizer = st_model.tokenizer
    pooling = detected_pooling if args.pooling == "auto" else args.pooling

    sif_coefficient, token_remove_regex = _validate_parameters(
        args.sif_coefficient, r"\[unused\d+\]"
    )
    device = select_optimal_device(resolved_dev)

    original_tokenizer_model = TokenizerModel.from_transformers_tokenizer(tokenizer)
    original_tokenizer_model = original_tokenizer_model.prune_added_tokens()
    tokenizer_model = original_tokenizer_model.deep_copy()
    if tokenizer_model.adds_prefix_space is not None:
        tokenizer_model.adds_prefix_space = True

    tokenizer_model = clean_and_create_vocabulary(
        tokenizer_model, [], token_remove_regex=token_remove_regex
    )
    all_tokens = tokenizer_model.sorted_vocabulary
    print(f"Total native vocabulary tokens after cleaning: {len(all_tokens)}")

    token_ids = turn_tokens_into_ids(all_tokens, original_tokenizer_model)
    auto_model = reshape_embeddings(auto_model, original_tokenizer_model)

    print(f"Encoding tokens through {type(auto_model).__name__} (pooling={pooling})...")
    base_embeddings = create_embeddings(
        tokenized=token_ids,
        model=auto_model,
        device=device,
        pad_token_id=original_tokenizer_model.pad_token_id or 0,
        pooling=pooling,
    )

    projected_embeddings, transitions = apply_projection_modules(
        base_embeddings, projection_modules
    )
    for idx, (in_d, out_d) in enumerate(transitions, start=1):
        print(f"Applied projection layer #{idx} ({in_d} -> {out_d})")

    proj_dim = int(projected_embeddings.shape[1])
    weights = compute_weights(len(projected_embeddings), sif_coefficient=sif_coefficient)
    if args.pca_dim and args.pca_dim > 0 and args.pca_dim < proj_dim:
        print(f"Applying PCA ({proj_dim} -> {args.pca_dim}) and SIF weighting...")
        final_embeddings = apply_pca(projected_embeddings, args.pca_dim)
        applied_pca: int | None = int(args.pca_dim)
    else:
        print(f"Skipping PCA (dim={proj_dim}) and applying SIF weighting...")
        final_embeddings = projected_embeddings
        applied_pca = None

    final_embeddings = final_embeddings * weights[:, None]
    final_embeddings = quantize_embeddings(final_embeddings, DType.Float16)
    out_dim = int(final_embeddings.shape[1])
    languages = [lang.strip() for lang in str(args.language).split(",") if lang.strip()] or ["zh"]

    config = {
        "model_type": "model2vec",
        "architectures": ["StaticModel"],
        "tokenizer_name": args.model_id,
        "apply_pca": applied_pca,
        "sif_coefficient": sif_coefficient,
        "hidden_dim": out_dim,
        "seq_length": 1000000,
        "normalize": True,
        "pooling": pooling,
    }

    static_model = StaticModel(
        vectors=final_embeddings,
        weights=None,
        token_mapping=None,
        tokenizer=tokenizer_model.to_tokenizer(),
        config=config,
        base_model_name=args.model_id,
        language=languages,
        normalize=True,
    )
    static_model.save_pretrained(str(out_dir))
    print(
        f"Successfully distilled and saved {args.model_id} M2V ({out_dim}d F16) "
        f"to {out_dir} in {time.time() - t0:.2f}s"
    )

    loaded = StaticModel.from_pretrained(str(out_dir))
    vecs = loaded.encode(["这是一条测试评论", "[N]的[N]是[N]"])
    print("Sanity check shape:", vecs.shape)

    if args.push_hf:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=args.push_hf, repo_type="model", exist_ok=True)
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=args.push_hf,
            repo_type="model",
            commit_message=f"Upload distilled Model2Vec from {args.model_id}",
        )
        print(f"Uploaded model folder to https://huggingface.co/{args.push_hf}")


if __name__ == "__main__":
    main()
