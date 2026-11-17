"""Distill `richinfoai/ritrieve_zh_v1` into a compact 256d F16 Model2Vec StaticModel."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Distill a SentenceTransformer into a 256d F16 Model2Vec StaticModel."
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
        import torch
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
    auto_model = st_model[0].auto_model
    tokenizer = st_model.tokenizer
    dense_layer = st_model[2].linear

    sif_coefficient, token_remove_regex = _validate_parameters(1e-4, r"\[unused\d+\]")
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

    print("Encoding tokens through BertModel...")
    embeddings_1024 = create_embeddings(
        tokenized=token_ids,
        model=auto_model,
        device=device,
        pad_token_id=original_tokenizer_model.pad_token_id or 0,
        pooling="mean",
    )

    print("Applying 2_Dense linear projection (1024 -> 1792)...")
    with torch.no_grad():
        dense_cpu = dense_layer.cpu().float()
        embeddings_1792 = dense_cpu(torch.from_numpy(embeddings_1024).float()).numpy()

    print("Applying PCA (1792 -> 256) and SIF weighting...")
    weights = compute_weights(len(embeddings_1792), sif_coefficient=sif_coefficient)
    embeddings_256 = apply_pca(embeddings_1792, 256)
    embeddings_256 = embeddings_256 * weights[:, None]
    embeddings_256 = quantize_embeddings(embeddings_256, DType.Float16)

    config = {
        "model_type": "model2vec",
        "architectures": ["StaticModel"],
        "tokenizer_name": args.model_id,
        "apply_pca": 256,
        "sif_coefficient": sif_coefficient,
        "hidden_dim": 256,
        "seq_length": 1000000,
        "normalize": True,
        "pooling": "mean",
    }

    static_model = StaticModel(
        vectors=embeddings_256,
        weights=None,
        token_mapping=None,
        tokenizer=tokenizer_model.to_tokenizer(),
        config=config,
        base_model_name=args.model_id,
        language=["zh"],
        normalize=True,
    )
    static_model.save_pretrained(str(out_dir))
    print(
        f"Successfully distilled and saved ritrieve-zh-v1 M2V to {out_dir} in {time.time() - t0:.2f}s"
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
