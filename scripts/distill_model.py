"""Distill a SentenceTransformer into a compact F16 Model2Vec StaticModel."""

from __future__ import annotations

import argparse
import json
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


def build_hf_model_card(
    *,
    repo_id: str,
    base_model_id: str,
    model_name: str,
    languages: list[str],
    dim: int,
    vocab_size: int | None = None,
    pca_dim: int | None = 256,
    sif_coefficient: float = 1e-4,
    pooling: str = "mean",
    dtype: str = "float16",
    model_bytes: int | None = None,
    tokenizer_bytes: int | None = None,
    dataset_repo: str = "bili-whale-filter/bili-whale-filter-data",
    project_url: str = "https://github.com/bili-whale-filter/bili-whale-filter",
) -> str:
    """Build a bilingual Hugging Face Model Card with `base_model` lineage metadata."""
    clean_langs = [lang.strip() for lang in languages if lang.strip()] or ["zh"]
    lang_yaml = "\n".join(f"- {lang}" for lang in clean_langs)
    vocab_str = f"{vocab_size:,}" if vocab_size else "N/A"
    model_size_str = f"{model_bytes / 1048576:.2f} MiB" if model_bytes else "N/A"
    tok_size_str = f"{tokenizer_bytes / 1024:.1f} KB" if tokenizer_bytes else "N/A"
    pca_str = f"{pca_dim}" if pca_dim else "Disabled"
    dataset_url = f"https://huggingface.co/datasets/{dataset_repo}"
    base_model_url = f"https://huggingface.co/{base_model_id}"

    lines = [
        "---",
        f"base_model: {base_model_id}",
        "language:",
        lang_yaml,
        "library_name: model2vec",
        "license: mit",
        f"model_name: {model_name}",
        "tags:",
        "- embeddings",
        "- static-embeddings",
        "- model2vec",
        "- sentence-transformers",
        "- text-embeddings",
        "- chinese",
        "- bili-whale-filter",
        "---",
        "",
        f"# {model_name}",
        "",
        f"A compact **{dim}-dim `{dtype}`** [Model2Vec](https://github.com/MinishLab/model2vec) static embedding model distilled from [`{base_model_id}`]({base_model_url}) (MIT License) for [`bili-whale-filter`]({project_url}).",
        "",
        f"本模型是由 [`bili-whale-filter`]({project_url}) 基于 [`{base_model_id}`]({base_model_url})（MIT 协议）使用 [Model2Vec](https://github.com/MinishLab/model2vec) 蒸馏得到的 **{dim} 维 `{dtype}`** 静态词向量模型，兼具极低内存占用与纯 CPU / 浏览器端毫秒级推理能力。",
        "",
        "## Overview / 模型简介",
        "",
        f"- **Project Integration / 项目用途**: Serves as the shared CPU and browser static embedding backbone for [`bili-whale-filter`]({project_url}), paired with the lightweight classifier assets in [`{dataset_repo}`]({dataset_url}). Also usable standalone for general Chinese semantic similarity and retrieval.",
        "- **Distillation Pipeline / 蒸馏方式**: Preserves the upstream SentenceTransformer dense projection layers (e.g. `2_Dense`) before applying PCA, SIF token weighting, and `float16` quantization via [`scripts/distill_model.py`](https://github.com/bili-whale-filter/bili-whale-filter/blob/main/scripts/distill_model.py).",
        "- **Zero Runtime Heavy Dependencies / 轻量运行**: In browser userscripts and the Python CPU CLI, inference only requires `model.safetensors` and `tokenizer.json`—no PyTorch or GPU required.",
        "",
        "## Model Specifications / 模型规格",
        "",
        "| Item / 项目 | Value / 参数 |",
        "| :--- | :--- |",
        f"| Base Model / 基座模型 | [`{base_model_id}`]({base_model_url}) |",
        "| Architecture / 架构 | `Model2Vec StaticModel` (Mean Pooling + L2 Normalize) |",
        f"| Embedding Dimension / 向量维度 | `{dim}` (PCA={pca_str}) |",
        f"| Weight Precision / 存储精度 | `{dtype}` (`model.safetensors`, {model_size_str}) |",
        f"| Vocabulary / 词表大小 | `{vocab_str}` WordPiece tokens (`tokenizer.json`, {tok_size_str}) |",
        f"| SIF Coefficient / SIF 系数 | `{sif_coefficient}` |",
        f"| Token Pooling / 池化方式 | `{pooling}` |",
        "| License / 开源协议 | `MIT` |",
        "",
        "## Repository Files / 仓库文件",
        "",
        f"- `model.safetensors` ({model_size_str}): `{dtype}` static token embedding matrix (`{vocab_str} × {dim}`). Used directly by both the browser userscript and Python CLI.",
        f"- `tokenizer.json` ({tok_size_str}): Hugging Face WordPiece tokenizer config and vocabulary. Used directly by both the browser userscript and Python CLI.",
        "- `config.json` & `modules.json`: Standard `model2vec` / `sentence-transformers` configuration metadata.",
        "",
        "## Usage / 使用方法",
        "",
        "### 1. Python (`model2vec`, Pure CPU)",
        "",
        "```bash",
        "pip install model2vec",
        "```",
        "",
        "```python",
        "from model2vec import StaticModel",
        "",
        f'model = StaticModel.from_pretrained("{repo_id}")',
        'embeddings = model.encode(["示例句子", "这个视频逻辑清晰，总结如下"])',
        "```",
        "",
        "### 2. Python (`sentence-transformers`)",
        "",
        "```python",
        "from sentence_transformers import SentenceTransformer",
        "",
        f'model = SentenceTransformer("{repo_id}")',
        'embeddings = model.encode(["示例句子"])',
        "```",
        "",
        "### 3. In `bili-whale-filter` (Browser Userscript & CLI)",
        "",
        f"- **Userscript / 油猴脚本**: Automatically downloads `tokenizer.json` and `model.safetensors` from Hugging Face (`hf-mirror.com` / `huggingface.co`), caches them in `IndexedDB`, and pairs them with [`{dataset_repo}`]({dataset_url}).",
        "- **Distillation Reproduction / 复现蒸馏命令**:",
        "",
        "```bash",
        "python scripts/distill_model.py \\",
        f"  --model-id {base_model_id} \\",
        f"  --output-dir data/models/{model_name} \\",
        f"  --pca-dim {pca_dim or 0} \\",
        f"  --sif-coefficient {sif_coefficient} \\",
        "  --device auto \\",
        f"  --push-hf {repo_id}",
        "```",
        "",
        "## Acknowledgements & Citation / 致谢与引用",
        "",
        f"- Upstream base model: [`{base_model_id}`]({base_model_url}) (MIT License)",
        f"- Downstream project & calibration dataset: [`bili-whale-filter`]({project_url}) · [`{dataset_repo}`]({dataset_url})",
        "- Model2Vec distillation framework:",
        "",
        "```bibtex",
        "@software{minishlab2024model2vec,",
        "  author       = {Stephan Tulkens and {van Dongen}, Thomas},",
        "  title        = {Model2Vec: Fast State-of-the-Art Static Embeddings},",
        "  year         = {2024},",
        "  publisher    = {Zenodo},",
        "  doi          = {10.5281/zenodo.17270888},",
        "  url          = {https://github.com/MinishLab/model2vec},",
        "  license      = {MIT}",
        "}",
        "```",
        "",
    ]
    return "\n".join(lines)


def write_hf_model_card(
    out_dir: Path,
    *,
    repo_id: str | None = None,
    base_model_id: str | None = None,
    languages: list[str] | None = None,
    dim: int | None = None,
    vocab_size: int | None = None,
    pca_dim: int | None = None,
    sif_coefficient: float | None = None,
    pooling: str | None = None,
    dtype: str | None = None,
) -> Path:
    """Write or refresh `README.md` inside a saved Model2Vec directory."""
    cfg_path = out_dir / "config.json"
    cfg: dict[str, Any] = (
        json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    )
    tok_path = out_dir / "tokenizer.json"
    if vocab_size is None and tok_path.exists():
        tok_data = json.loads(tok_path.read_text(encoding="utf-8"))
        vocab_size = len(tok_data.get("model", {}).get("vocab", {})) or None

    model_file = out_dir / "model.safetensors"
    model_bytes = model_file.stat().st_size if model_file.exists() else None
    tok_bytes = tok_path.stat().st_size if tok_path.exists() else None

    resolved_base = base_model_id or str(cfg.get("tokenizer_name") or "richinfoai/ritrieve_zh_v1")
    resolved_name = out_dir.name or "ritrieve-zh-v1-m2v"
    resolved_repo = (repo_id or "").strip() or f"bili-whale-filter/{resolved_name}"
    resolved_dim = int(dim if dim is not None else cfg.get("hidden_dim", 256))
    resolved_pca = pca_dim if pca_dim is not None else cfg.get("apply_pca")
    resolved_sif = float(
        sif_coefficient if sif_coefficient is not None else cfg.get("sif_coefficient", 1e-4)
    )
    resolved_pooling = str(pooling or cfg.get("pooling") or "mean")
    resolved_dtype = str(dtype or cfg.get("embedding_dtype") or "float16")
    resolved_langs = languages or ["zh"]

    content = build_hf_model_card(
        repo_id=resolved_repo,
        base_model_id=resolved_base,
        model_name=resolved_name,
        languages=resolved_langs,
        dim=resolved_dim,
        vocab_size=vocab_size,
        pca_dim=int(resolved_pca) if resolved_pca is not None else None,
        sif_coefficient=resolved_sif,
        pooling=resolved_pooling,
        dtype=resolved_dtype,
        model_bytes=model_bytes,
        tokenizer_bytes=tok_bytes,
    )
    card_path = out_dir / "README.md"
    card_path.write_text(content, encoding="utf-8")
    return card_path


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
    parser.add_argument(
        "--write-card-only",
        action="store_true",
        help="Only refresh README.md in --output-dir from existing saved model files (no distillation)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _load_hf_token()
    out_path = Path(args.output_dir)
    out_dir = out_path if out_path.is_absolute() else PROJECT_ROOT / out_path
    languages = [lang.strip() for lang in str(args.language).split(",") if lang.strip()] or ["zh"]
    card_repo = str(args.push_hf or "").strip() or f"bili-whale-filter/{out_dir.name}"

    if args.write_card_only:
        if not out_dir.exists():
            raise SystemExit(f"Model directory does not exist: {out_dir}")
        card_path = write_hf_model_card(
            out_dir,
            repo_id=card_repo,
            languages=languages,
        )
        print(f"Refreshed HF model card at {card_path}")
        if args.push_hf:
            from huggingface_hub import HfApi

            api = HfApi()
            api.create_repo(repo_id=args.push_hf, repo_type="model", exist_ok=True)
            api.upload_folder(
                folder_path=str(out_dir),
                repo_id=args.push_hf,
                repo_type="model",
                commit_message=f"Update model card & assets for {out_dir.name}",
            )
            print(f"Uploaded model folder to https://huggingface.co/{args.push_hf}")
        return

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
    write_hf_model_card(
        out_dir,
        repo_id=card_repo,
        base_model_id=args.model_id,
        languages=languages,
        dim=out_dim,
        vocab_size=len(all_tokens),
        pca_dim=applied_pca,
        sif_coefficient=sif_coefficient,
        pooling=pooling,
        dtype="float16",
    )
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
