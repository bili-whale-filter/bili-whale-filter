"""Unified CLI entry point for `bili-whale-filter`.

Commands:
- `crawl`: Run two-stage Bilibili video discovery and comment crawl (`--max-videos`, `--bvid`)
- `build-pool`: Extract dual-view embeddings (`m2v` CPU default or `teacher`) and build FIFO pool
- `evaluate`: Run 4-stage LOO-CV ablation, calibrate weights/threshold, and score gray comments
- `inspect`: Inspect a live or stored Bilibili video (`--bvid BV1xxx`), listing Channel A & B hits
- `build-userscript` (`export-assets`): Export pure-JSON HF dataset assets and sync userscript
- `profile`: Benchmark CLI startup, I/O, POS masking, k-NN scoring, and embedding speed
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    ProgressColumn,
    SpinnerColumn,
    Task,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from rich.text import Text

from src.config import PROJECT_ROOT, load_anchor_rules, load_settings, resolve_project_path

if TYPE_CHECKING:
    from src.detector.vector_pool import DynamicDualVectorPool
    from src.storage import StorageDB

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

console = Console()


class ThroughputColumn(ProgressColumn):
    """Render real-time processing speed in Rich progress bars."""

    def __init__(self, unit: str = "条") -> None:
        super().__init__()
        self.unit = unit

    def render(self, task: Task) -> Text:
        speed = task.finished_speed or task.speed
        if speed is None or speed <= 0:
            return Text(f"-- {self.unit}/s", style="dim")
        if speed >= 10:
            return Text(f"{speed:6.1f} {self.unit}/s", style="bold green")
        return Text(f"{speed:6.2f} {self.unit}/s", style="bold green")


def create_progress(unit: str = "条") -> Progress:
    """Create a Rich Progress bar with Spinner, Bar, %, M/N, Speed (`unit/s`), Elapsed, and ETA."""
    return Progress(
        SpinnerColumn(),
        TextColumn("[bold cyan]{task.description}[/bold cyan]"),
        BarColumn(bar_width=28),
        TaskProgressColumn(),
        MofNCompleteColumn(),
        ThroughputColumn(unit=unit),
        TextColumn("[dim]已用[/dim]"),
        TimeElapsedColumn(),
        TextColumn("[dim]ETA[/dim]"),
        TimeRemainingColumn(),
        console=console,
        transient=False,
    )


class StageTimer:
    """Tracks exclusive step-by-step execution durations and displays live status spinners."""

    def __init__(self, command_name: str) -> None:
        self.command_name = command_name
        self.t_start = time.perf_counter()
        self.records: list[tuple[str, float, str]] = []
        self._child_deduct_stack: list[float] = []

    @contextmanager
    def step(
        self,
        name: str,
        show_spinner: bool = True,
        detail: str = "",
    ) -> Iterator[dict[str, str]]:
        info = {"detail": detail}
        self._child_deduct_stack.append(0.0)
        t0 = time.perf_counter()
        try:
            if show_spinner:
                with console.status(f"[bold cyan]正在执行: {name}...[/bold cyan]", spinner="dots"):
                    yield info
            else:
                yield info
        finally:
            wall_elapsed = time.perf_counter() - t0
            child_elapsed = self._child_deduct_stack.pop()
            exclusive_elapsed = max(0.0, wall_elapsed - child_elapsed)
            if self._child_deduct_stack:
                self._child_deduct_stack[-1] += wall_elapsed
            self.records.append((name, exclusive_elapsed, info.get("detail", "")))

    def print_summary(self) -> None:
        if not self.records:
            return
        total = max(1e-6, time.perf_counter() - self.t_start)
        parts: list[str] = []
        max_step = max(self.records, key=lambda x: x[1])
        for name, sec, detail in self.records:
            pct = (sec / total) * 100.0
            det_str = f" ({detail})" if detail else ""
            if name == max_step[0] and len(self.records) > 1:
                parts.append(
                    f"• [bold yellow]{name}[/bold yellow]{det_str}: [bold yellow]{sec:.2f}s ({pct:.0f}%)[/bold yellow]"
                )
            else:
                parts.append(f"• {name}{det_str}: [cyan]{sec:.2f}s[/cyan] [dim]({pct:.0f}%)[/dim]")

        console.print(
            Panel.fit(
                "\n".join(parts) + f"\n[bold]总耗时: {total:.2f}s[/bold]",
                title=f"{self.command_name} 阶段耗时",
                border_style="dim",
            )
        )


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _resolve_backend(args: argparse.Namespace | None, settings: dict[str, Any]) -> str:
    raw = (
        getattr(args, "backend", None)
        or settings.get("embedding", {}).get("backend")
        or "m2v"
    )
    norm = str(raw).strip().lower()
    if norm in ("m2v", "model2vec", "ritrieve"):
        return "m2v"
    if norm in ("teacher", "transformers", "hf"):
        return "teacher"
    raise ValueError(f"不支持的向量后端 '{raw}'，请指定 `m2v` 或 `teacher`。")


def _resolve_db_path(args: argparse.Namespace | None, settings: dict[str, Any]) -> Path:
    if args is not None and getattr(args, "db_path", None):
        return resolve_project_path(args.db_path)
    rel_path = settings.get("storage", {}).get("db_path", "data/storage.db")
    return resolve_project_path(rel_path)


def _resolve_store_dir(
    args: argparse.Namespace | None,
    settings: dict[str, Any],
    backend: str | None = None,
) -> Path:
    b = backend or _resolve_backend(args, settings)
    db_path = _resolve_db_path(args, settings)
    base_dir = resolve_project_path(
        settings.get("storage", {}).get("vector_store_dir", "data/vector_store")
    )
    db_tag = "prod" if db_path.name == "storage.db" else db_path.stem
    return base_dir / f"{b}_{db_tag}"


def get_db(
    settings: dict[str, Any],
    args: argparse.Namespace | None = None,
) -> StorageDB:
    from src.storage import StorageDB

    return StorageDB(_resolve_db_path(args, settings))


def get_pool(
    settings: dict[str, Any],
    args: argparse.Namespace | None = None,
    backend: str | None = None,
    dim: int | None = None,
) -> DynamicDualVectorPool:
    from src.detector.vector_pool import DynamicDualVectorPool, resolve_per_video_limits

    b = backend or _resolve_backend(args, settings)
    emb_cfg = settings.get("embedding", {})
    if dim is None:
        if b == "m2v":
            dim = int(emb_cfg.get("m2v_dim", 256))
        else:
            raw_dim = emb_cfg.get("teacher_dim") or emb_cfg.get("dim")
            dim = int(raw_dim) if raw_dim else None
    det_cfg = settings.get("detector", {})
    max_pos_per_video, max_neg_per_video = resolve_per_video_limits(
        det_cfg,
        max_pos_override=getattr(args, "max_pos_per_video", None),
        max_neg_override=getattr(args, "max_neg_per_video", None),
    )
    return DynamicDualVectorPool(
        store_dir=_resolve_store_dir(args, settings, b),
        capacity=int(det_cfg.get("pool_capacity", 500)),
        dim=dim,
        drift_threshold=float(det_cfg.get("drift_threshold", 0.15)),
        max_pos_per_video=max_pos_per_video,
        max_neg_per_video=max_neg_per_video,
    )


def _get_encoder(
    settings: dict[str, Any],
    args: argparse.Namespace | None = None,
    backend: str | None = None,
) -> Any:
    from src.embedding import create_encoder

    b = backend or _resolve_backend(args, settings)
    emb_cfg = dict(settings.get("embedding", {}))
    if args is not None and getattr(args, "batch_size", None):
        emb_cfg["batch_size"] = int(args.batch_size)
    if args is not None and getattr(args, "model_dir", None):
        emb_cfg["m2v_local_dir"] = str(args.model_dir)
    return create_encoder(b, emb_cfg, cache_dir=_resolve_store_dir(args, settings, b))


def cmd_crawl(args: argparse.Namespace) -> None:
    timer = StageTimer("crawl")
    with timer.step("初始化爬虫与分词器"):
        from src.crawler.sampler import ProbeSampler

        settings = load_settings()
        rules = load_anchor_rules()
        db = get_db(settings, args)
        sampler = ProbeSampler(settings=settings, rules_cfg=rules, db=db)

    extra_bvids = [b.strip() for b in (args.bvid or []) if b.strip()]
    if extra_bvids:
        console.print(
            f"[bold cyan]已指定 --bvid，仅抓取指定的 {len(extra_bvids)} 个视频...[/bold cyan]"
        )
    else:
        console.print(
            f"[bold cyan]开始获取候选视频（种子列表 + 热门/排行榜，上限 {args.max_videos} 个）...[/bold cyan]"
        )

    with timer.step("拉取候选视频列表") as step_info:
        candidates = sampler.collect_candidate_videos(
            max_candidates=args.max_videos,
            extra_bvids=extra_bvids,
        )
        step_info["detail"] = f"{len(candidates)} 个候选视频"

    console.print(f"已获取 {len(candidates)} 个候选视频，开始扫描评论区...")

    total_infected = 0
    total_pos = 0
    total_neg = 0
    total_gray = 0

    with timer.step("预检并抓取视频评论", show_spinner=False) as step_info:
        with create_progress(unit="视频") as progress:
            task_id = progress.add_task("扫描中", total=len(candidates))
            for idx, cand in enumerate(candidates, start=1):
                bvid = cand["bvid"]
                title = (cand.get("title") or "")[:30]
                progress.update(
                    task_id,
                    description=f"扫描 {bvid} (命中:{total_infected} AI:+{total_pos} 人类:+{total_neg})",
                )
                force_deep = bool(cand.get("is_seed")) or (bvid in extra_bvids)
                res = sampler.probe_and_sample_video(cand, force_deep=force_deep)
                progress.advance(task_id, 1)
                if res["infected"]:
                    total_infected += 1
                    total_pos += res["pos"]
                    total_neg += res["neg"]
                    total_gray += res["gray"]
                    progress.console.print(
                        f"  [{idx}/{len(candidates)}] [bold red]命中[/bold red] {bvid} 《{title}》 -> "
                        f"AI +{res['pos']}, 人类 +{res['neg']}, 未标注 +{res['gray']}"
                    )
                else:
                    progress.console.print(
                        f"  [{idx}/{len(candidates)}] [dim]跳过[/dim] {bvid} 《{title}》"
                    )
        step_info["detail"] = f"命中 {total_infected}/{len(candidates)} 个视频"

    sampler.client.close()
    stats = db.get_stats()
    console.print(
        Panel.fit(
            f"本次命中视频: [bold]{total_infected}[/bold] 个 | "
            f"AI 样本: [bold cyan]{stats['positive_ai_comments']}[/bold cyan] | "
            f"人类样本: [bold green]{stats['negative_human_comments']}[/bold green] | "
            f"已复核锁定: [bold magenta]{stats['reviewed_comments']}[/bold magenta]\n"
            f"[dim]提示：可运行 `python -m src.cli export-review` 或 `python -m src.cli review` 进行人工复核[/dim]",
            title="抓取完成",
        )
    )
    timer.print_summary()


def cmd_build_pool(args: argparse.Namespace) -> None:
    timer = StageTimer("build-pool")
    force_rebuild = bool(getattr(args, "force", False))
    verified_only = bool(getattr(args, "verified_only", False))
    batch_size_override = getattr(args, "batch_size", None)

    with timer.step("加载配置、数据库与向量缓存") as step_info:
        import numpy as np

        from src.detector.vector_pool import select_balanced_comments_per_video
        from src.preprocessing.cleaner import TextCleaner
        from src.preprocessing.masker import StructuralMasker

        settings = load_settings()
        rules = load_anchor_rules()
        db = get_db(settings, args)
        pool = get_pool(settings, args)
        cleaner = TextCleaner(rules)
        masker = StructuralMasker(rules)

        if batch_size_override and args.batch_size is None:
            args.batch_size = batch_size_override
        encoder = _get_encoder(settings, args)

        videos = sorted(
            db.get_all_videos(infected_only=False),
            key=lambda v: (v.crawled_at, v.bvid),
        )
        if not videos:
            console.print(
                "[bold red]数据库中尚无视频数据，请先运行 `crawl`。[/bold red]"
            )
            sys.exit(1)

        all_comments = db.get_comments(exclude_discarded=True)
        step_info["detail"] = f"{len(videos)} 个视频, {len(all_comments)} 条评论"

    if verified_only:
        console.print(
            "[bold yellow]已开启 --verified-only：仅使用已复核锁定 (reviewed=1) 的样本。[/bold yellow]"
        )
        pool.clear()

    if force_rebuild:
        console.print(
            "[bold yellow]已开启 --force：忽略本地缓存，重新清洗并编码全部样本。[/bold yellow]"
        )

    active_comments = [
        c
        for c in all_comments
        if not (verified_only and c.reviewed != 1 and c.label in (0, 1))
    ]
    raw_pos_comments = [c for c in active_comments if c.label == 1]
    raw_neg_comments = [c for c in active_comments if c.label == 0]
    selected_pos_comments = select_balanced_comments_per_video(
        raw_pos_comments, pool.max_pos_per_video
    )
    selected_neg_comments = select_balanced_comments_per_video(
        raw_neg_comments, pool.max_neg_per_video
    )

    # Evict cached vectors whose labels changed, were discarded, or exceed per-video caps
    valid_pos_rpids = {c.rpid for c in selected_pos_comments}
    valid_neg_rpids = {c.rpid for c in selected_neg_comments}
    ev_pos, ev_neg = pool.sync_with_valid_rpids(valid_pos_rpids, valid_neg_rpids)
    if ev_pos or ev_neg:
        console.print(
            f"[yellow]已移除标签变更、丢弃或超限的旧向量：AI -{ev_pos} 条，人类 -{ev_neg} 条。[/yellow]"
        )

    comments_by_bvid: dict[str, list[Any]] = {}
    for c in active_comments:
        comments_by_bvid.setdefault(c.bvid, []).append(c)
    for v_list in comments_by_bvid.values():
        v_list.sort(key=lambda c: (c.reviewed, c.like_count, c.ctime, c.rpid))

    active_videos = [v for v in videos if v.bvid in comments_by_bvid]

    with timer.step("清洗文本并提取 [N] 句式骨架", show_spinner=False) as step_info:
        need_mask: list[Any] = []
        for c in active_comments:
            new_clean = cleaner.clean(c.raw_content)
            if force_rebuild or new_clean != c.clean_content or not c.clean_content or not c.masked_content:
                c.clean_content = new_clean
                need_mask.append(c)
        if need_mask:
            with create_progress(unit="条") as progress:
                tid = progress.add_task("清洗与分词掩码", total=len(need_mask))
                for idx, c in enumerate(need_mask, start=1):
                    c.masked_content = masker.mask(c.clean_content)
                    if idx % 100 == 0 or idx == len(need_mask):
                        progress.update(tid, completed=idx)
            step_info["detail"] = f"新处理 {len(need_mask)} 条, 复用缓存 {len(active_comments) - len(need_mask)} 条"
        else:
            step_info["detail"] = f"全部复用缓存 {len(active_comments)}/{len(active_comments)} 条"

    with timer.step("编码视频元信息与字幕分块", show_spinner=False) as step_info:
        uncached_v_count = 0
        total_doc_chunks = 0
        for v in active_videos:
            fp, _, sub_chunks = encoder._compute_video_fingerprint(v)
            cached_ctx = encoder._video_cache.get(v.bvid)
            if force_rebuild or cached_ctx is None or cached_ctx.fingerprint != fp:
                uncached_v_count += 1
                total_doc_chunks += 1 + len(sub_chunks)

        if uncached_v_count > 0:
            step_lbl = (
                "加载 Model2Vec 模型 (CPU)"
                if getattr(encoder, "device", "cpu") == "cpu" and "m2v" in encoder.model_name.lower()
                else "加载向量模型"
            )
            with timer.step(step_lbl):
                encoder._ensure_loaded()
            console.print(
                f"[bold cyan]使用 `{encoder.model_name}` (device={encoder.device}, dtype={encoder.dtype}, "
                f"batch_size={encoder.batch_size}) 编码 {uncached_v_count} 个视频（共 {total_doc_chunks} 块）...[/bold cyan]"
            )
            with create_progress(unit="块") as progress:
                tid = progress.add_task(
                    f"编码视频与字幕 ({uncached_v_count} 个视频)",
                    total=total_doc_chunks,
                )
                video_contexts, v_hits, v_encoded = encoder.encode_video_contexts_batch(
                    videos=active_videos,
                    force_refresh=force_rebuild,
                    on_batch_done=lambda done, tot: progress.update(tid, completed=done),
                )
        else:
            video_contexts, v_hits, v_encoded = encoder.encode_video_contexts_batch(
                videos=active_videos,
                force_refresh=False,
            )
        step_info["detail"] = f"命中缓存 {v_hits}/{len(active_videos)} 个, 新编码 {v_encoded} 个"

    with timer.step("提取评论双视图向量", show_spinner=False) as step_info:
        struct_by_rpid: dict[int, np.ndarray] = {}
        content_by_rpid: dict[int, np.ndarray] = {}
        missing_comments: list[Any] = []

        if not force_rebuild:
            for c in active_comments:
                hit = pool.lookup_comment_vectors(c.rpid, c.clean_content, c.masked_content)
                if hit is not None:
                    struct_by_rpid[c.rpid] = hit[0]
                    content_by_rpid[c.rpid] = hit[1]
                else:
                    missing_comments.append(c)
        else:
            missing_comments = list(active_comments)

        c_hits = len(active_comments) - len(missing_comments)
        if missing_comments:
            if encoder._model is None:
                with timer.step("加载向量模型"):
                    encoder._ensure_loaded()

            n_miss = len(missing_comments)
            console.print(
                f"[bold cyan]评论向量命中缓存 {c_hits}/{len(active_comments)} 条，准备编码其余 {n_miss} 条...[/bold cyan]"
            )
            masked_texts = [c.masked_content or c.clean_content for c in missing_comments]
            clean_texts = [c.clean_content or c.raw_content for c in missing_comments]

            with create_progress(unit="条") as progress:
                t_struct = progress.add_task(
                    "[1/2] 句式结构向量 (e_struct)", total=n_miss
                )
                new_struct_vecs = encoder.encode_structural_view(
                    masked_texts,
                    on_batch_done=lambda done, tot: progress.update(t_struct, completed=done),
                )
                t_content = progress.add_task(
                    "[2/2] 语义内容向量 (e_content)", total=n_miss
                )
                new_content_vecs = encoder.encode_content_queries(
                    clean_texts,
                    on_batch_done=lambda done, tot: progress.update(t_content, completed=done),
                )

            cache_updates: list[tuple[int, str, str, np.ndarray, np.ndarray]] = []
            for idx, c in enumerate(missing_comments):
                s_vec = new_struct_vecs[idx]
                c_vec = new_content_vecs[idx]
                struct_by_rpid[c.rpid] = s_vec
                content_by_rpid[c.rpid] = c_vec
                cache_updates.append((c.rpid, c.clean_content, c.masked_content, s_vec, c_vec))
            pool.cache_comment_vectors(cache_updates)

        step_info["detail"] = f"命中缓存 {c_hits}/{len(active_comments)} 条, 新编码 {len(missing_comments)} 条"

    all_pos_struct: list[np.ndarray] = []
    all_pos_content: list[np.ndarray] = []
    all_pos_meta: list[dict[str, Any]] = []

    all_neg_struct: list[np.ndarray] = []
    all_neg_content: list[np.ndarray] = []
    all_neg_meta: list[dict[str, Any]] = []

    all_gray_struct: list[np.ndarray] = []
    all_gray_content: list[np.ndarray] = []
    all_gray_meta: list[dict[str, Any]] = []

    db_feature_updates: list[tuple[int, str, str, dict[str, Any]]] = []

    with timer.step("计算视频相关度特征并更新向量池") as step_info:
        for video in active_videos:
            v_comments = comments_by_bvid.get(video.bvid, [])
            if not v_comments:
                continue

            v_struct = np.vstack([struct_by_rpid[c.rpid] for c in v_comments])
            v_content = np.vstack([content_by_rpid[c.rpid] for c in v_comments])
            v_ctx = video_contexts[video.bvid]

            feat_list = encoder.compute_video_coupling_features(
                video_ctx=v_ctx,
                comments=v_comments,
                content_vecs=v_content,
            )

            for idx, c in enumerate(v_comments):
                new_feat = feat_list[idx]
                # Preserve existing ai_score / ai_verdict if already evaluated
                merged_feat = dict(c.features)
                merged_feat.update(new_feat)
                db_feature_updates.append(
                    (c.rpid, c.clean_content, c.masked_content, merged_feat)
                )

                meta_item = {
                    "rpid": c.rpid,
                    "bvid": c.bvid,
                    "mid": c.mid,
                    "uname": c.uname,
                    "like_count": c.like_count,
                    "ctime": c.ctime,
                    "clean_content": c.clean_content,
                    "masked_content": c.masked_content,
                    "label": c.label,
                    "label_source": c.label_source,
                    "reviewed": c.reviewed,
                    "features": merged_feat,
                }
                if c.label == 1 and c.rpid in valid_pos_rpids:
                    all_pos_struct.append(v_struct[idx])
                    all_pos_content.append(v_content[idx])
                    all_pos_meta.append(meta_item)
                elif c.label == 0 and c.rpid in valid_neg_rpids:
                    all_neg_struct.append(v_struct[idx])
                    all_neg_content.append(v_content[idx])
                    all_neg_meta.append(meta_item)
                elif c.label == -1:
                    all_gray_struct.append(v_struct[idx])
                    all_gray_content.append(v_content[idx])
                    all_gray_meta.append(meta_item)

        if all_pos_struct:
            pos_s_arr = np.vstack(all_pos_struct)
            pos_c_arr = np.vstack(all_pos_content)
            drift_report = pool.push_positive_batch(pos_s_arr, pos_c_arr, all_pos_meta)
        else:
            drift_report = None

        if all_neg_struct:
            neg_s_arr = np.vstack(all_neg_struct)
            neg_c_arr = np.vstack(all_neg_content)
            pool.push_negative_batch(neg_s_arr, neg_c_arr, all_neg_meta)

        if all_gray_struct:
            gray_s_arr = np.vstack(all_gray_struct)
            gray_c_arr = np.vstack(all_gray_content)
            pool.set_gray_cache(gray_s_arr, gray_c_arr, all_gray_meta)

        step_info["detail"] = (
            f"AI={len(all_pos_meta)}/{len(raw_pos_comments)}, "
            f"人类={len(all_neg_meta)}/{len(raw_neg_comments)}, "
            f"未标注={len(all_gray_meta)}"
        )

    with timer.step("写入 SQLite 特征并保存向量池") as step_info:
        if force_rebuild or len(missing_comments) > 0 or len(need_mask) > 0 or v_encoded > 0:
            db.batch_update_comment_features(db_feature_updates)
            step_info["detail"] = f"更新 SQLite {len(db_feature_updates)} 条并保存向量池"
        else:
            step_info["detail"] = "保存向量池（SQLite 特征无变化）"
        pool.save()

    drift_msg = drift_report.message if drift_report else "无新增 AI 样本"
    pos_cap_str = f"≤{pool.max_pos_per_video}/视频" if pool.max_pos_per_video else "不限"
    neg_cap_str = f"≤{pool.max_neg_per_video}/视频" if pool.max_neg_per_video else "不限"
    console.print(
        Panel.fit(
            f"• 单视频限额筛选: AI [bold cyan]{len(all_pos_meta)}/{len(raw_pos_comments)}[/bold cyan] ({pos_cap_str}) | "
            f"人类 [bold green]{len(all_neg_meta)}/{len(raw_neg_comments)}[/bold green] ({neg_cap_str})\n"
            f"• AI 样本池: [bold cyan]{pool.pos_size} / {pool.capacity}[/bold cyan]\n"
            f"• 人类样本池: [bold green]{pool.neg_size} / {pool.capacity}[/bold green]\n"
            f"• 未标注缓存: [bold yellow]{pool.gray_struct.shape[0]}[/bold yellow] 条\n"
            f"• 共享视频上下文: [bold green]{len(active_videos)} 个视频（{len(active_comments)} 条评论）[/bold green]\n"
            f"• 分布偏移检测: {drift_msg}",
            title="向量池构建完成",
        )
    )
    timer.print_summary()


def cmd_evaluate(args: argparse.Namespace) -> None:
    timer = StageTimer("evaluate")
    with timer.step("加载数据库与向量池") as step_info:
        from src.detector.evaluator import AblationEvaluator
        from src.detector.knn_scorer import ContrastiveKNNScorer
        from src.detector.reporter import (
            export_cv_predictions_csv,
            export_evaluation_markdown,
            export_gray_predictions_csv,
        )
        from src.preprocessing.cleaner import compute_ai_rhetoric_score

        settings = load_settings()
        db = get_db(settings, args)
        pool = get_pool(settings, args)
        det_cfg = settings.get("detector", {})
        top_n = int(getattr(args, "top_n", 15))
        report_dir = PROJECT_ROOT / getattr(args, "output_dir", "data/reports")
        step_info["detail"] = f"AI池={pool.pos_size}, 人类池={pool.neg_size}, 未标注缓存={len(pool.gray_meta)}"

    if pool.pos_size < 2 or pool.neg_size < 2:
        console.print(
            "[bold red]向量池样本不足，请先运行 `python -m src.cli build-pool`。[/bold red]"
        )
        sys.exit(1)

    with timer.step("执行留一法交叉验证 (LOO-CV) 与参数校准") as step_info:
        from src.detector.vector_pool import resolve_max_neighbors_per_video

        evaluator = AblationEvaluator(
            pool=pool,
            top_k=int(det_cfg.get("top_k", 5)),
            alpha=float(det_cfg.get("contrastive_alpha", 0.85)),
            max_neighbors_per_video=resolve_max_neighbors_per_video(det_cfg),
        )
        metrics_list = evaluator.run_ablation_suite(update_pool_calibration=True)
        step_info["detail"] = f"F1={metrics_list[-1].f1:.4f}, AUC={metrics_list[-1].roc_auc:.4f}"

    table = Table(
        title="表 1：留一法交叉验证 (LOO-CV) 消融结果",
        show_lines=True,
    )
    table.add_column("实验方案", style="bold")
    table.add_column("Accuracy", justify="right")
    table.add_column("Precision", justify="right")
    table.add_column("Recall", justify="right")
    table.add_column("F1-Score", justify="right", style="bold cyan")
    table.add_column("ROC-AUC", justify="right", style="bold green")
    table.add_column("误判率 (FPR)", justify="right", style="bold yellow")
    table.add_column("最优阈值 τ", justify="right")

    for m in metrics_list:
        table.add_row(
            m.name,
            f"{m.accuracy:.2%}",
            f"{m.precision:.2%}",
            f"{m.recall:.2%}",
            f"{m.f1:.4f}",
            f"{m.roc_auc:.4f}",
            f"{m.fpr:.2%} ({m.fp}/{m.fp + m.tn})",
            f"{m.best_threshold:.4f}",
        )
    console.print(table)

    cv_preds = evaluator.last_cv_predictions
    error_preds = [p for p in cv_preds if p.error_type != "OK"]
    error_preds.sort(key=lambda x: (0 if "FP" in x.error_type else 1, -x.final_score))
    if error_preds:
        err_table = Table(
            title=f"表 2：交叉验证误判示例（共 {len(error_preds)} 条，展示前 {min(12, len(error_preds))} 条）",
            show_lines=True,
        )
        err_table.add_column("误差类型", justify="center", style="bold")
        err_table.add_column("rpid / BV", style="dim")
        err_table.add_column("昵称")
        err_table.add_column("得分 / Δ_struct / Δ_content", justify="right")
        err_table.add_column("清洗后评论内容")
        for p in error_preds[:12]:
            err_tag = (
                "[bold red]FP 误判人类[/bold red]"
                if "FP" in p.error_type
                else "[bold yellow]FN 漏判 AI[/bold yellow]"
            )
            err_table.add_row(
                err_tag,
                f"{p.rpid}\n{p.bvid}",
                p.uname,
                f"{p.final_score:+.3f}\n({p.delta_struct:+.3f}/{p.delta_content:+.3f})",
                p.clean_content[:90],
            )
        console.print(err_table)

    score_updates: dict[int, dict[str, Any]] = {}
    for p in cv_preds:
        score_updates[p.rpid] = {
            "ai_score": round(p.final_score, 4),
            "ai_verdict": "CV_FP_误判" if "FP" in p.error_type else (
                "CV_FN_漏判" if "FN" in p.error_type else (
                    "AI样本" if p.true_label == 1 else "人类样本"
                )
            ),
            "cv_error": p.error_type,
            "s_rhetoric": round(p.s_rhetoric, 4),
        }

    with timer.step("读取未标注评论与向量缓存", show_spinner=False) as step_info:
        gray_comments = db.get_comments(label=-1)
        gray_items: list[dict[str, Any]] = []
        all_videos = db.get_all_videos(infected_only=False)
        videos_by_bvid = {v.bvid: v.title for v in all_videos}
        video_objs_by_bvid = {v.bvid: v for v in all_videos}

        if gray_comments:
            import numpy as np

            scorer = ContrastiveKNNScorer(pool=pool, det_cfg=det_cfg)
            cached_rpids = [int(m.get("rpid", -1)) for m in pool.gray_meta]
            target_rpids = [c.rpid for c in gray_comments]

            if (
                pool.gray_struct.shape[0] == len(gray_comments)
                and pool.gray_content.shape[0] == len(gray_comments)
                and cached_rpids == target_rpids
            ):
                struct_vecs = pool.gray_struct
                content_vecs = pool.gray_content
                step_info["detail"] = f"命中缓存 {len(gray_comments)} 条"
            else:
                # Lookup by rpid so order changes or partial reviews avoid full re-encoding
                gray_rpid_to_row = {
                    int(m["rpid"]): idx
                    for idx, m in enumerate(pool.gray_meta)
                    if m.get("rpid") is not None and idx < len(pool.gray_struct) and idx < len(pool.gray_content)
                }
                s_map: dict[int, np.ndarray] = {}
                c_map: dict[int, np.ndarray] = {}
                missing_gray: list[Any] = []

                for c in gray_comments:
                    hit = pool.lookup_comment_vectors(c.rpid, c.clean_content, c.masked_content)
                    if hit is not None:
                        s_map[c.rpid] = hit[0]
                        c_map[c.rpid] = hit[1]
                    elif c.rpid in gray_rpid_to_row:
                        r_idx = gray_rpid_to_row[c.rpid]
                        s_map[c.rpid] = pool.gray_struct[r_idx]
                        c_map[c.rpid] = pool.gray_content[r_idx]
                    else:
                        missing_gray.append(c)

                n_hits = len(gray_comments) - len(missing_gray)
                if missing_gray:
                    encoder = _get_encoder(settings, args)
                    n_miss = len(missing_gray)
                    console.print(
                        f"[cyan]未标注缓存命中 {n_hits}/{len(gray_comments)} 条，编码新增 {n_miss} 条...[/cyan]"
                    )
                    with create_progress(unit="条") as progress:
                        t_s = progress.add_task("[1/2] 句式结构向量 (e_struct)", total=n_miss)
                        miss_s = encoder.encode_structural_view(
                            [c.masked_content or c.clean_content for c in missing_gray],
                            on_batch_done=lambda done, tot: progress.update(t_s, completed=done),
                        )
                        t_c = progress.add_task("[2/2] 语义内容向量 (e_content)", total=n_miss)
                        miss_c = encoder.encode_content_queries(
                            [c.clean_content for c in missing_gray],
                            on_batch_done=lambda done, tot: progress.update(t_c, completed=done),
                        )

                    for i, c in enumerate(missing_gray):
                        s_map[c.rpid] = miss_s[i]
                        c_map[c.rpid] = miss_c[i]

                    # Ensure shared video coupling features are populated for any gray comment missing s_meta
                    gray_missing_meta = [c for c in missing_gray if "s_meta" not in c.features]
                    if gray_missing_meta:
                        needed_videos = [
                            video_objs_by_bvid[b]
                            for b in {c.bvid for c in gray_missing_meta}
                            if b in video_objs_by_bvid
                        ]
                        v_ctxs, _, _ = encoder.encode_video_contexts_batch(needed_videos)
                        by_bvid: dict[str, list[Any]] = {}
                        for c in gray_missing_meta:
                            by_bvid.setdefault(c.bvid, []).append(c)
                        for bvid, b_comments in by_bvid.items():
                            if bvid in v_ctxs:
                                b_c_vecs = np.vstack([c_map[c.rpid] for c in b_comments])
                                encoder.compute_video_coupling_features(v_ctxs[bvid], b_comments, b_c_vecs)

                struct_vecs = np.vstack([s_map[c.rpid] for c in gray_comments])
                content_vecs = np.vstack([c_map[c.rpid] for c in gray_comments])
                gray_meta = [
                    {
                        "rpid": c.rpid,
                        "bvid": c.bvid,
                        "uname": c.uname,
                        "clean_content": c.clean_content,
                        "masked_content": c.masked_content,
                    }
                    for c in gray_comments
                ]
                pool.set_gray_cache(struct_vecs, content_vecs, gray_meta)
                if missing_gray:
                    pool.save()
                    step_info["detail"] = f"命中缓存 {n_hits} 条, 新编码 {len(missing_gray)} 条"
                else:
                    step_info["detail"] = f"按 rpid 命中缓存 {n_hits}/{len(gray_comments)} 条"

    if gray_comments:
        with timer.step("计算未标注评论 k-NN 得分") as step_info:
            for c in gray_comments:
                if "s_rhetoric" not in c.features:
                    c.features["s_rhetoric"] = round(
                        compute_ai_rhetoric_score(c.clean_content, c.raw_content), 4
                    )

            batch_breakdowns = scorer.score_batch(
                struct_vecs=struct_vecs,
                content_vecs=content_vecs,
                features_list=[c.features for c in gray_comments],
                rpids=[c.rpid for c in gray_comments],
                exclude_self_rpid=True,
            )
            for idx, c in enumerate(gray_comments):
                res = batch_breakdowns[idx]
                gray_items.append(
                    {
                        "rpid": c.rpid,
                        "bvid": c.bvid,
                        "video_title": videos_by_bvid.get(c.bvid, ""),
                        "uname": c.uname,
                        "user_level": c.user_level,
                        "like_count": c.like_count,
                        "clean_content": c.clean_content,
                        "masked_content": c.masked_content,
                        "raw_content": c.raw_content,
                        "breakdown": res,
                    }
                )
                verdict_tag = (
                    "高置信 AI"
                    if res.is_strict_ai
                    else ("疑似 AI" if res.is_ai else "人类评论")
                )
                score_updates[c.rpid] = {
                    "ai_score": round(res.final_score, 4),
                    "ai_verdict": verdict_tag,
                    "s_rhetoric": round(res.s_rhetoric, 4),
                }
            step_info["detail"] = f"共评分 {len(gray_comments)} 条"

        gray_items.sort(key=lambda x: x["breakdown"].final_score, reverse=True)
        strict_count = sum(1 for x in gray_items if x["breakdown"].is_strict_ai)
        std_count = sum(1 for x in gray_items if x["breakdown"].is_ai)

        gray_table = Table(
            title=(
                f"表 3：未标注评论 (`label=-1`, 共 {len(gray_items)} 条) 得分 Top-{min(top_n, len(gray_items))} "
                f"[高置信: {strict_count} | 标准阈值: {std_count}]"
            ),
            show_lines=True,
        )
        gray_table.add_column("排名 / rpid", style="dim", justify="right")
        gray_table.add_column("视频 BV / 昵称 (LV)")
        gray_table.add_column("清洗文本 & [N] 骨架")
        gray_table.add_column("双视图对比\n(Δ_style / Δ_content)", justify="right")
        gray_table.add_column("修辞与相关度\n(Rhet/Meta/Sub)", justify="right")
        gray_table.add_column("得分 / 判定", justify="center")

        for rank, item in enumerate(gray_items[:top_n], start=1):
            res = item["breakdown"]
            if res.is_strict_ai:
                verdict = f"[bold red]高置信 AI\n({res.final_score:.3f})[/bold red]"
            elif res.is_ai:
                verdict = f"[bold yellow]疑似 AI\n({res.final_score:.3f})[/bold yellow]"
            else:
                verdict = f"[bold green]人类\n({res.final_score:.3f})[/bold green]"

            gray_table.add_row(
                f"#{rank}\n{item['rpid']}",
                f"{item['bvid']}\n{item['uname']} (LV{item['user_level']})",
                f"[white]{item['clean_content'][:110]}[/white]\n[dim]骨架: {item['masked_content'][:90]}[/dim]",
                f"S:{res.delta_style:+.3f}\nC:{res.delta_content:+.3f}",
                f"R:{res.s_rhetoric:.2f}\nM:{res.s_meta:.2f}/Sub:{res.s_sub_global:.2f}",
                verdict,
            )
        console.print(gray_table)

    with timer.step("保存得分并导出报告") as step_info:
        db.batch_update_ai_scores(score_updates)
        calib = pool.calibrated_params
        md_path = export_evaluation_markdown(
            metrics_list=metrics_list,
            cv_predictions=cv_preds,
            gray_items=gray_items,
            calibration=calib,
            pool_stats={"pos_size": pool.pos_size, "neg_size": pool.neg_size},
            output_path=report_dir / "evaluation_report.md",
            top_gray_n=50,
        )
        cv_csv_path = export_cv_predictions_csv(
            predictions=cv_preds,
            output_path=report_dir / "cv_predictions.csv",
        )
        gray_csv_path = export_gray_predictions_csv(
            gray_items=gray_items,
            output_path=report_dir / "gray_predictions.csv",
        )
        step_info["detail"] = f"写入 {len(score_updates)} 条得分，导出 3 份报告"

    best_m = metrics_list[-1]
    strict_tau = float(calib.get("strict_threshold", best_m.best_threshold + 0.18))
    console.print(
        Panel.fit(
            f"[bold cyan]交叉验证结果 (LOO-CV)[/bold cyan]: "
            f"Accuracy=[bold]{best_m.accuracy:.2%}[/bold] | "
            f"Precision=[bold]{best_m.precision:.2%}[/bold] | "
            f"Recall=[bold]{best_m.recall:.2%}[/bold] | "
            f"F1=[bold cyan]{best_m.f1:.4f}[/bold cyan] | "
            f"ROC-AUC=[bold green]{best_m.roc_auc:.4f}[/bold green] | "
            f"FPR=[bold yellow]{best_m.fpr:.2%} ({best_m.fp}/{best_m.fp + best_m.tn})[/bold yellow]\n"
            f"[bold]判定阈值[/bold]: 标准阈值 τ=[bold]{best_m.best_threshold:.4f}[/bold] | "
            f"离线 k-NN 严格阈值 τ_strict=[bold]{strict_tau:.4f}[/bold] (目标 FPR <= 2.5%)\n\n"
            f"[bold green]已导出报告文件[/bold green]：\n"
            f"  1. 评估报告 (Markdown): [bold underline]{md_path}[/bold underline]\n"
            f"  2. 交叉验证明细 (CSV): [bold underline]{cv_csv_path}[/bold underline]\n"
            f"  3. 未标注评论得分排名 ({len(gray_items)} 条, CSV): [bold underline]{gray_csv_path}[/bold underline]\n"
            f"  4. 网页复核台 (`http://127.0.0.1:7860`) 已同步写入预测得分，可按得分排序复核。",
            title="评估完成",
        )
    )
    timer.print_summary()


def cmd_inspect(args: argparse.Namespace) -> None:
    timer = StageTimer("inspect")
    with timer.step("加载数据库与向量池"):
        from src.detector.knn_scorer import ContrastiveKNNScorer
        from src.detector.reporter import export_gray_predictions_csv

        settings = load_settings()
        rules = load_anchor_rules()
        db = get_db(settings, args)
        pool = get_pool(settings, args)

    if pool.pos_size == 0:
        console.print(
            "[bold red]向量池为空，请先运行 `build-pool`。[/bold red]"
        )
        sys.exit(1)

    bvid = args.bvid
    video = db.get_video(bvid)
    if video is None or args.refresh:
        with timer.step(f"抓取视频 {bvid} 信息、字幕与评论"):
            from src.crawler.sampler import ProbeSampler

            sampler = ProbeSampler(settings=settings, rules_cfg=rules, db=db)
            detail = sampler.client.fetch_video_detail(bvid)
            if not detail:
                console.print(f"[bold red]无法获取视频 {bvid} 信息，请检查 BV 号或网络。[/bold red]")
                sys.exit(1)
            sampler.probe_and_sample_video(detail, force_deep=True)
            sampler.client.close()
            video = db.get_video(bvid)

    assert video is not None
    comments = db.get_comments(bvid=bvid)
    if not comments:
        console.print(f"[yellow]视频 {bvid} 暂无评论。[/yellow]")
        return

    with timer.step("校验清洗与 [N] 掩码") as step_info:
        from src.preprocessing.cleaner import TextCleaner
        from src.preprocessing.masker import StructuralMasker
        from src.rules.anchor import AnchorJudge

        cleaner = TextCleaner(rules)
        masker = StructuralMasker(rules)
        anchor_judge = AnchorJudge(rules)
        recleaned = 0
        for c in comments:
            new_clean = cleaner.clean(c.raw_content)
            if new_clean != c.clean_content or not c.masked_content:
                c.clean_content = new_clean
                c.masked_content = masker.mask(new_clean)
                recleaned += 1
        step_info["detail"] = f"共 {len(comments)} 条 (更新 {recleaned} 条)"

    with timer.step("提取视频与评论向量", show_spinner=False) as step_info:
        encoder = _get_encoder(settings, args)
        with create_progress(unit="条") as progress:
            tid = progress.add_task(f"编码 {bvid} 评论向量", total=len(comments) * 2)
            struct_vecs, content_vecs, feat_list = encoder.extract_dual_view_for_video(
                video,
                comments,
                on_batch_done=lambda done, tot: progress.update(tid, completed=done),
            )
        if recleaned > 0:
            db.batch_update_comment_features(
                [(c.rpid, c.clean_content, c.masked_content, c.features) for c in comments]
            )
        step_info["detail"] = f"{len(comments)} 条评论"

    with timer.step("计算双池 k-NN 得分"):
        scorer = ContrastiveKNNScorer(pool=pool, det_cfg=settings.get("detector", {}))
        batch_bds = scorer.score_batch(
            struct_vecs=struct_vecs,
            content_vecs=content_vecs,
            features_list=feat_list,
            rpids=[c.rpid for c in comments],
            exclude_self_rpid=True,
        )
        scored_rows: list[tuple[Any, Any, Any]] = []
        for idx, c in enumerate(comments):
            bd = batch_bds[idx]
            anchor_res = anchor_judge.judge(
                uname=c.uname,
                raw_content=c.raw_content,
                clean_content=c.clean_content,
                user_level=c.user_level,
                like_count=c.like_count,
            )
            channel_b_verdict = (
                "高置信 AI (Strict)"
                if bd.is_strict_ai
                else ("疑似 AI (Standard)" if bd.is_ai else "人类评论")
            )
            combined_verdict = "规则命中 AI" if anchor_res.label == 1 else channel_b_verdict
            c.features = {
                **(c.features or {}),
                "db_label": c.label,
                "db_label_source": c.label_source,
                "channel_a_label": anchor_res.label,
                "channel_a_rule": anchor_res.matched_rule or anchor_res.source,
                "combined_verdict": combined_verdict,
            }
            if args.ai_only and c.label != 1 and anchor_res.label != 1 and not bd.is_ai:
                continue
            scored_rows.append((c, bd, anchor_res))

    scored_rows.sort(
        key=lambda x: (1 if (x[0].label == 1 or x[2].label == 1) else 0, x[1].final_score),
        reverse=True,
    )
    top_n = int(getattr(args, "top_n", 30))

    table = Table(
        title=(
            f"视频检测结果：{video.bvid} 《{video.title[:40]}》 "
            f"(共 {len(scored_rows)} 条，展示前 {min(top_n, len(scored_rows))} 条)"
        ),
        show_lines=True,
    )
    table.add_column("判定", justify="center")
    table.add_column("用户 (等级)")
    table.add_column("评论内容 & [N] 骨架")
    table.add_column("双视图对比\n(Δ_style / Δ_content)", justify="right")
    table.add_column("修辞与相关度\n(Rhet / Meta / Sub)", justify="right")
    table.add_column("得分 (阈值 τ)", justify="right")

    for c, bd, anchor_res in scored_rows[:top_n]:
        if c.label == 1 or anchor_res.label == 1:
            channel_tag = "[bold magenta]规则命中[/bold magenta]"
        elif bd.is_strict_ai:
            channel_tag = "[bold red]高置信 AI[/bold red]"
        elif bd.is_ai:
            channel_tag = "[bold yellow]疑似 AI[/bold yellow]"
        else:
            channel_tag = "[green]人类评论[/green]"

        table.add_row(
            channel_tag,
            f"{c.uname} (LV{c.user_level})",
            f"{c.raw_content[:110]}\n[dim]骨架: {c.masked_content[:90]}[/dim]",
            f"S:{bd.delta_style:+.3f}\nC:{bd.delta_content:+.3f}",
            f"{bd.s_rhetoric:.2f} / {bd.s_meta:.2f} / {bd.s_sub_global:.2f}",
            f"[bold]{bd.final_score:.4f}[/bold]\n(τ={bd.threshold:.4f})",
        )

    console.print(table)

    export_items = [
        {
            "rpid": c.rpid,
            "bvid": c.bvid,
            "video_title": video.title,
            "uname": c.uname,
            "user_level": c.user_level,
            "like_count": c.like_count,
            "db_label": c.label,
            "db_label_source": c.label_source,
            "channel_a_label": anchor_res.label,
            "channel_a_rule": anchor_res.matched_rule or anchor_res.source,
            "combined_verdict": c.features.get("combined_verdict", ""),
            "clean_content": c.clean_content,
            "masked_content": c.masked_content,
            "raw_content": c.raw_content,
            "breakdown": bd,
        }
        for c, bd, anchor_res in scored_rows
    ]
    inspect_csv = export_gray_predictions_csv(
        export_items, PROJECT_ROOT / "data" / "reports" / f"inspect_{video.bvid}.csv"
    )
    console.print(
        f"[bold green]全量 {len(scored_rows)} 条评论明细已导出至:[/bold green] "
        f"[underline]{inspect_csv}[/underline]"
    )
    timer.print_summary()


def cmd_export_review(args: argparse.Namespace) -> None:
    timer = StageTimer("export-review")
    with timer.step("导出复核文件") as step_info:
        from src.review import export_review_file

        settings = load_settings()
        db = get_db(settings, args)
        out_path = PROJECT_ROOT / args.output
        count = export_review_file(
            db=db,
            output_path=out_path,
            filter_mode=args.filter,
            bvid=args.bvid,
        )
        step_info["detail"] = f"{count} 条评论"

    console.print(
        Panel.fit(
            f"已导出 [bold cyan]{count}[/bold cyan] 条评论至：\n"
            f"[bold underline]{out_path}[/bold underline]\n\n"
            "复核说明：\n"
            "1. 编辑 `label` 列：\n"
            "   • `1`  = AI 样本\n"
            "   • `0`  = 人类样本\n"
            "   • `-1` = 未标注\n"
            "   • `-2` = 丢弃\n"
            "2. 确认无误但未改 `label` 时，可将 `reviewed` 列改为 `1`（或导入时加 `--mark-all-reviewed`）；\n"
            f"3. 保存后运行 `python -m src.cli import-review --input {args.output}` 写回数据库并锁定。",
            title="导出完成",
        )
    )
    timer.print_summary()


def cmd_import_review(args: argparse.Namespace) -> None:
    timer = StageTimer("import-review")
    with timer.step("导入复核结果并锁定记录") as step_info:
        from src.review import import_review_file

        settings = load_settings()
        db = get_db(settings, args)
        in_path = PROJECT_ROOT / args.input
        res = import_review_file(
            db=db,
            input_path=in_path,
            mark_all_reviewed=bool(args.mark_all_reviewed),
        )
        stats = db.get_stats()
        step_info["detail"] = f"改标 {res['changed_labels']} 条, 锁定 {res['locked_reviewed']} 条"

    console.print(
        Panel.fit(
            f"• 读取记录: {res['total_read']} 条\n"
            f"• 修改标签: [bold yellow]{res['changed_labels']}[/bold yellow] 条\n"
            f"• 锁定已复核 (`reviewed=1`): [bold green]{res['locked_reviewed']}[/bold green] 条\n"
            f"• 当前库内统计: AI={stats['positive_ai_comments']} | 人类={stats['negative_human_comments']} | "
            f"未标注={stats['unlabeled_gray_comments']} | 已丢弃={stats['discarded_comments']} | "
            f"已锁定={stats['reviewed_comments']}\n"
            "[dim]提示：可运行 `python -m src.cli build-pool` 更新向量池。[/dim]",
            title="导入完成",
        )
    )
    timer.print_summary()


def cmd_review(args: argparse.Namespace) -> None:
    from src.review import run_interactive_review

    settings = load_settings()
    db = get_db(settings, args)
    res = run_interactive_review(
        db=db,
        console=console,
        filter_mode=args.filter,
        bvid=args.bvid,
        limit=args.limit,
    )
    stats = db.get_stats()
    console.print(
        Panel.fit(
            f"本次复核完成: 已更新 [bold green]{res['reviewed']}[/bold green] 条 | 跳过 {res['skipped']} 条\n"
            f"当前已锁定: [bold cyan]{stats['reviewed_comments']}[/bold cyan] 条 "
            f"(AI={stats['positive_ai_comments']}, 人类={stats['negative_human_comments']}, "
            f"未标注={stats['unlabeled_gray_comments']}, 丢弃={stats['discarded_comments']})",
            title="终端复核汇总",
        )
    )


def cmd_web_review(args: argparse.Namespace) -> None:
    from src.web_review import run_web_review_server

    console.print(
        Panel.fit(
            f"网页复核台已启动：\n"
            f"[bold cyan underline]http://{args.host}:{args.port}[/bold cyan underline]\n\n"
            "• 右上角「查重与刷屏清理」可扫描并删除重复评论、刷屏及 @机器人误判\n"
            "• 支持单行与批量改标、删除，以及快捷键 (1/0/g/Enter/x)\n"
            "• 按 Ctrl+C 停止服务",
            title="网页复核台",
        )
    )
    settings = load_settings()
    run_web_review_server(
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
        db_path=str(_resolve_db_path(args, settings)),
    )


def cmd_dedup(args: argparse.Namespace) -> None:
    timer = StageTimer("dedup")
    with timer.step("加载清洗与规则配置"):
        from src.preprocessing.cleaner import TextCleaner
        from src.preprocessing.masker import StructuralMasker
        from src.rules.anchor import AnchorJudge

        settings = load_settings()
        rules = load_anchor_rules()
        db = get_db(settings, args)
        cleaner = TextCleaner(rules)
        masker = StructuralMasker(rules)
        judge = AnchorJudge(rules)

    with timer.step("扫描重复、刷屏与 @机器人误判") as step_info:
        scan = db.scan_duplicates_and_spam(cleaner=cleaner, judge=judge, bvid=args.bvid)
        step_info["detail"] = f"扫描 {scan['total_scanned']} 条评论"

    console.print(
        Panel.fit(
            f"• 扫描总数: [bold]{scan['total_scanned']}[/bold] 条\n"
            f"• 重复评论 (同指纹保留 1 条): [bold red]{len(scan['duplicate_rpids'])}[/bold red] 条 "
            f"({len(scan['duplicate_groups'])} 组)\n"
            f"• 单条重复刷屏: [bold red]{len(scan['repetitive_spam_rpids'])}[/bold red] 条\n"
            f"• @机器人指令误判: [bold yellow]{len(scan['summon_fp_rpids'])}[/bold yellow] 条\n"
            f"• 过短无效评论 (<6 字): [bold]{len(scan['too_short_rpids'])}[/bold] 条",
            title="查重与噪声扫描",
        )
    )

    if args.scan_only:
        timer.print_summary()
        return

    with timer.step("删除噪声并重新清洗评论") as step_info:
        res = db.execute_cleanup_and_reclean(
            cleaner=cleaner,
            masker=masker,
            judge=judge,
            delete_duplicates=True,
            delete_spam=True,
            delete_too_short=True,
            fix_summon_fp="delete",
            bvid=args.bvid,
        )
        stats = db.get_stats()
        step_info["detail"] = f"删除 {res['deleted_total']} 条, 更新 {res['recleaned_comments']} 条"

    console.print(
        Panel.fit(
            f"• 已删除: [bold red]{res['deleted_total']}[/bold red] 条\n"
            f"• 已重新清洗并更新 [N] 骨架: [bold green]{res['recleaned_comments']}[/bold green] 条\n"
            f"• 当前库内统计: 视频={stats['total_videos']} | "
            f"AI(1)=[bold cyan]{stats['positive_ai_comments']}[/bold cyan] | "
            f"人类(0)=[bold green]{stats['negative_human_comments']}[/bold green] | "
            f"未标注(-1)=[bold yellow]{stats['unlabeled_gray_comments']}[/bold yellow] | "
            f"已锁定={stats['reviewed_comments']}",
            title="清理完成",
        )
    )
    timer.print_summary()


def cmd_delete(args: argparse.Namespace) -> None:
    timer = StageTimer("delete")
    if not any([args.rpid, args.bvid, args.uname, args.label is not None]):
        console.print(
            "[bold red]请至少指定一个删除条件：--rpid / --bvid / --uname / --label[/bold red]"
        )
        sys.exit(1)

    with timer.step("删除数据库记录"):
        settings = load_settings()
        db = get_db(settings, args)
        deleted = db.delete_comments(
            rpids=args.rpid,
            bvid=args.bvid,
            uname=args.uname,
            label=args.label,
            delete_video_record=bool(args.delete_video),
        )
        stats = db.get_stats()

    console.print(
        Panel.fit(
            f"已从数据库删除 [bold red]{deleted}[/bold red] 条评论"
            f"{'（含对应视频记录）' if args.delete_video and args.bvid else ''}。\n"
            f"当前剩余：视频={stats['total_videos']} | AI={stats['positive_ai_comments']} | "
            f"人类={stats['negative_human_comments']} | 未标注={stats['unlabeled_gray_comments']}",
            title="删除完成",
        )
    )
    timer.print_summary()


def cmd_profile(args: argparse.Namespace) -> None:
    """Benchmark CLI startup, I/O, POS masking, k-NN scoring, and embedding speed."""
    rows: list[tuple[str, float, str]] = []

    def measure(label: str, fn: Any) -> Any:
        t0 = time.perf_counter()
        with console.status(f"[bold cyan]正在基准测试: {label}...[/bold cyan]", spinner="dots"):
            out, note = fn()
        dt = time.perf_counter() - t0
        rows.append((label, dt, note))
        return out

    def _bench_cfg() -> tuple[tuple[dict[str, Any], dict[str, Any]], str]:
        s = load_settings()
        r = load_anchor_rules()
        return (s, r), f"读取 settings + anchor_rules.json ({len(r)} 项规则)"

    settings, rules = measure("1. 配置与规则加载", _bench_cfg)

    def _bench_db() -> tuple[Any, str]:
        d = get_db(settings, args)
        v_list = d.get_all_videos()
        c_list = d.get_comments()
        return d, f"读取 {len(v_list)} 个视频, {len(c_list)} 条评论"

    db = measure("2. SQLite 数据库读取", _bench_db)

    def _bench_pool() -> tuple[Any, str]:
        p = get_pool(settings, args)
        return p, f"AI池={p.pos_size}, 人类池={p.neg_size}, 缓存索引={len(p._comment_vec_index)} 条"

    pool = measure("3. 向量池与缓存索引加载", _bench_pool)

    def _bench_masker() -> tuple[None, str]:
        from src.preprocessing.cleaner import TextCleaner
        from src.preprocessing.masker import StructuralMasker

        cleaner = TextCleaner(rules)
        masker = StructuralMasker(rules)
        sample_comments = db.get_comments(limit=200)
        if not sample_comments:
            return None, "数据库无评论样本"
        t_m = time.perf_counter()
        for c in sample_comments:
            _ = masker.mask(cleaner.clean(c.raw_content))
        dt_m = max(1e-6, time.perf_counter() - t_m)
        speed = len(sample_comments) / dt_m
        return None, f"抽样 200 条吞吐: {speed:.1f} 条/s"

    measure("4. 分词与 [N] 掩码 (CPU)", _bench_masker)

    def _bench_knn() -> tuple[None, str]:
        from src.detector.evaluator import AblationEvaluator
        from src.detector.knn_scorer import ContrastiveKNNScorer
        from src.detector.vector_pool import resolve_max_neighbors_per_video

        if pool.pos_size < 2 or pool.neg_size < 2:
            return None, "向量池样本不足"
        det_cfg = settings.get("detector", {})
        ev = AblationEvaluator(
            pool=pool,
            top_k=int(det_cfg.get("top_k", 5)),
            alpha=float(det_cfg.get("contrastive_alpha", 0.85)),
            max_neighbors_per_video=resolve_max_neighbors_per_video(det_cfg),
        )
        ev.run_ablation_suite(update_pool_calibration=False)
        scorer = ContrastiveKNNScorer(pool=pool, det_cfg=det_cfg)
        n_g = len(pool.gray_struct)
        if n_g > 0:
            scorer.score_batch(
                struct_vecs=pool.gray_struct,
                content_vecs=pool.gray_content,
                features_list=[m.get("features") or {} for m in pool.gray_meta],
                rpids=[int(m.get("rpid", i)) for i, m in enumerate(pool.gray_meta)],
            )
        return None, f"LOO-CV 校准 + {n_g} 条未标注评论 k-NN 评分"

    measure("5. LOO-CV 与未标注样本 k-NN", _bench_knn)

    if not (getattr(args, "skip_model", False) or getattr(args, "skip_gpu", False)):
        def _bench_model() -> tuple[None, str]:
            enc = _get_encoder(settings, args)
            enc._ensure_loaded()
            sample = [c.clean_content for c in db.get_comments(limit=64) if c.clean_content]
            if not sample:
                sample = ["测试评论向量化吞吐速度与静态分批推理性能。"] * 64
            _ = enc.encode_content_queries(sample[:8])  # warmup
            t_e = time.perf_counter()
            _ = enc.encode_content_queries(sample)
            dt_e = max(1e-6, time.perf_counter() - t_e)
            return (
                None,
                f"后端={enc.model_name} | 设备={enc.device} | 加载={enc.model_load_time_sec:.2f}s | 速度={len(sample)/dt_e:.1f} 条/s",
            )

        measure("6. 向量模型加载与推理", _bench_model)

    table = Table(title="性能基准测试", show_lines=True)
    table.add_column("阶段", style="bold")
    table.add_column("耗时 (秒)", justify="right", style="bold cyan")
    table.add_column("详情")

    for label, dt, note in rows:
        table.add_row(label, f"{dt:.3f}s", note)

    console.print(table)


def cmd_build_userscript(args: argparse.Namespace) -> None:
    timer = StageTimer("build-userscript")
    with timer.step("校准分类模型并导出纯 JSON 数据集与油猴脚本") as step_info:
        from scripts.build_userscript_bundle import build_userscript_bundle

        settings = load_settings()
        out_dir = resolve_project_path(args.output_dir)
        emb_cfg = settings.get("embedding", {})
        model_source = (
            str(args.model_dir or "").strip()
            or str(emb_cfg.get("m2v_local_dir") or "").strip()
            or str(emb_cfg.get("m2v_model_name_or_path") or "").strip()
            or "bili-whale-filter/ritrieve-zh-v1-m2v"
        )
        db_path = _resolve_db_path(args, settings)
        hf_repo = (
            str(args.hf_repo or "").strip()
            or str(settings.get("huggingface", {}).get("dataset_repo") or "").strip()
            or "bili-whale-filter/bili-whale-filter-data"
        )
        res = build_userscript_bundle(
            output_dir=out_dir,
            model_dir=model_source,
            db_path=db_path,
            version=str(getattr(args, "version", "v0.2.0") or "v0.2.0"),
            hf_repo=hf_repo,
            push_hf=bool(args.push_hf),
            export_corpus=not getattr(args, "no_corpus", False),
            export_compact_1k=not getattr(args, "no_compact_1k", False),
            verified_only=not getattr(args, "include_unreviewed", False),
        )
        step_info["detail"] = (
            f"{res['version']} (gzip {res['metadata_gzip_kb']:.1f} KB), "
            f"PR-AUC={res['cv_metrics']['pr_auc']:.4f}"
        )

    m = res["cv_metrics"]
    p1_m = m["pass1_oof"]
    fid = m["pass1_calcv_fidelity"]
    th1 = res["pass1_thresholds"]
    th2 = res["thresholds"]
    compact_line = (
        f"• 轻量版 JSON: [bold cyan]{res['compact_metadata_path']}[/bold cyan] "
        f"(词表 {res['compact_ngram_vocab_size']} · gzip [bold]{res['compact_metadata_gzip_kb']:.1f} KB[/bold])\n"
        if res.get("compact_metadata_path")
        else ""
    )
    corpus_line = (
        f"• 脱敏语料: [bold cyan]{res['corpus_jsonl_path']}[/bold cyan] ({res['corpus_rows']} 条)\n"
        if res.get("corpus_jsonl_path")
        else ""
    )
    hf_line = (
        f"• Hugging Face 推送: [bold green]已上传至 {res['hf_pushed']}[/bold green]\n"
        if res.get("hf_pushed")
        else ""
    )
    sample_scope = "仅人工复核样本" if res["verified_only"] else "全量标注样本"
    console.print(
        Panel.fit(
            f"• 标准版 JSON: [bold cyan]{res['metadata_path']}[/bold cyan] "
            f"(词表 {res['ngram_vocab_size']} · gzip [bold]{res['metadata_gzip_kb']:.1f} KB[/bold] · `{res['version']}`)\n"
            f"{compact_line}"
            f"{corpus_line}"
            f"{hf_line}"
            f"• 油猴脚本: {'[bold green]已同步至 dist/bili-whale-filter.user.js[/bold green]' if res['userscript_synced'] else '[yellow]未找到 userscript/bili-whale-filter.user.js[/yellow]'}\n"
            f"• 训练数据 ({sample_scope}): {res['n_videos']} 视频 · {m['n_samples']} 条 (AI {m['n_pos']} / 人类 {m['n_neg']}) · 同页评论池 {res['pool_total_comments']} 条\n"
            f"• 单条初筛 5折交叉验证: [bold green]PR-AUC={p1_m['pr_auc']:.4f}[/bold green] | R@FPR≤2%={p1_m['rec_fpr2']*100:.2f}% | "
            f"折合差异 ΔPR={fid['pr_auc_diff']:.4f}, ΔR={fid['rec_fpr2_diff_pp']:.2f}pp\n"
            f"• 同页聚合复判 5折交叉验证: [bold cyan]PR-AUC={m['pr_auc']:.4f}[/bold cyan] | "
            f"按热度 R@2%={m['pass2_oof_like']['rec_fpr2']*100:.2f}% | 按时间 R@2%={m['pass2_oof_ctime']['rec_fpr2']*100:.2f}%\n"
            f"• 初筛阈值: tau_low={th1['tau_low']} | tau_opt={th1['tau_opt']} | tau_strict={th1['tau_strict']}\n"
            f"• 复判阈值: tau_low={th2['tau_low']} | tau_opt={th2['tau_opt']} | tau_strict={th2['tau_strict']}",
            title="分类模型与油猴包构建完成",
        )
    )
    timer.print_summary()


def cmd_import_userscript_feedback(args: argparse.Namespace) -> None:
    timer = StageTimer("import-userscript-feedback")
    with timer.step("导入油猴标注数据并锁定") as step_info:
        from src.preprocessing.cleaner import TextCleaner
        from src.preprocessing.masker import StructuralMasker
        from src.review import import_userscript_feedback

        settings = load_settings()
        rules = load_anchor_rules()
        db = get_db(settings, args)
        cleaner = TextCleaner(rules)
        masker = StructuralMasker(rules)
        res = import_userscript_feedback(
            db=db,
            input_path=PROJECT_ROOT / args.input,
            cleaner=cleaner,
            masker=masker,
        )
        stats = db.get_stats()
        step_info["detail"] = f"更新 {res['updated_existing']} 条, 新增 {res['inserted_new']} 条"

    console.print(
        Panel.fit(
            f"• 读取记录: {res['total_read']} 条 (跳过无效 {res['skipped']} 条)\n"
            f"• 更新并锁定 (`reviewed=1`): [bold yellow]{res['updated_existing']}[/bold yellow] 条\n"
            f"• 新增并锁定 (`reviewed=1`): [bold green]{res['inserted_new']}[/bold green] 条\n"
            f"• 当前库内统计: AI={stats['positive_ai_comments']} | 人类={stats['negative_human_comments']} | "
            f"已锁定={stats['reviewed_comments']}\n"
            "[dim]提示：可运行 `python -m src.cli build-userscript` 重新构建数据包。[/dim]",
            title="回流导入完成",
        )
    )
    timer.print_summary()


def _add_db_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--db-path",
        default=None,
        help="覆盖配置中的 SQLite 数据库路径 (如 data/storage.db)",
    )


def _add_backend_args(p: argparse.ArgumentParser, include_model_dir: bool = False) -> None:
    p.add_argument(
        "--backend",
        choices=["m2v", "teacher"],
        default=None,
        help="向量编码后端: m2v (默认 CPU 模型) 或 teacher (可选 [teacher] 模型)",
    )
    if include_model_dir:
        p.add_argument(
            "--model-dir",
            default=None,
            help="本地 Model2Vec 模型目录 (覆盖 settings.embedding.m2v_local_dir)",
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bili-whale-filter",
        description="Bilibili AI 评论识别工具 (默认 Model2Vec CPU + 可选 Teacher 模型)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="输出详细调试日志")
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. crawl
    p_crawl = sub.add_parser(
        "crawl",
        help="从热门/排行榜或指定 BV 号预检并抓取视频评论",
    )
    _add_db_args(p_crawl)
    p_crawl.add_argument(
        "--max-videos",
        type=int,
        default=20,
        help="最多抓取的候选视频数量 (默认: 20)",
    )
    p_crawl.add_argument(
        "--bvid",
        nargs="*",
        help="指定要抓取的视频 BV 号",
    )
    p_crawl.set_defaults(func=cmd_crawl)

    # 3. build-pool
    p_pool = sub.add_parser(
        "build-pool",
        help="提取双视图向量与视频相关度特征，更新 FIFO 向量池并检测分布偏移",
    )
    _add_db_args(p_pool)
    _add_backend_args(p_pool, include_model_dir=True)
    p_pool.add_argument(
        "--verified-only",
        action="store_true",
        help="仅使用已人工复核锁定 (reviewed=1) 的样本构建向量池",
    )
    p_pool.add_argument(
        "--force",
        action="store_true",
        help="忽略本地向量缓存，重新清洗并编码全部样本",
    )
    p_pool.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="覆盖配置中的 batch_size",
    )
    p_pool.add_argument(
        "--max-pos-per-video",
        type=int,
        default=None,
        help="覆盖配置中单个视频最多入库的正样本数（设为 0 表示不限制）",
    )
    p_pool.add_argument(
        "--max-neg-per-video",
        type=int,
        default=None,
        help="覆盖配置中单个视频最多入库的负样本数（设为 0 表示不限制）",
    )
    p_pool.set_defaults(func=cmd_build_pool)

    # 4. export-review
    p_exp = sub.add_parser(
        "export-review",
        help="导出评论到 CSV 或 JSONL 文件用于人工复核",
    )
    _add_db_args(p_exp)
    p_exp.add_argument(
        "--output",
        default="data/review_comments.csv",
        help="导出文件路径，支持 .csv 或 .jsonl (默认: data/review_comments.csv)",
    )
    p_exp.add_argument(
        "--filter",
        choices=["all", "unreviewed", "pos", "neg", "gray", "verified"],
        default="all",
        help="导出的评论范围 (默认: all)",
    )
    p_exp.add_argument("--bvid", help="仅导出指定 BV 号视频的评论")
    p_exp.set_defaults(func=cmd_export_review)

    # 5. import-review
    p_imp = sub.add_parser(
        "import-review",
        help="将修改后的 CSV 或 JSONL 复核文件导回 SQLite 并锁定",
    )
    _add_db_args(p_imp)
    p_imp.add_argument(
        "--input",
        default="data/review_comments.csv",
        help="复核文件路径 (默认: data/review_comments.csv)",
    )
    p_imp.add_argument(
        "--mark-all-reviewed",
        action="store_true",
        help="将文件中所有行（包括未改动 label 的行）全部标记为已锁定 (reviewed=1)",
    )
    p_imp.set_defaults(func=cmd_import_review)

    # 6. review
    p_rev = sub.add_parser(
        "review",
        help="在终端逐条复核评论 (1=AI, 0=人类, y=确认, d=丢弃)",
    )
    _add_db_args(p_rev)
    p_rev.add_argument(
        "--filter",
        choices=["unreviewed", "pos", "neg", "gray", "all", "verified"],
        default="unreviewed",
        help="待复核评论筛选条件 (默认: unreviewed)",
    )
    p_rev.add_argument("--bvid", help="仅复核指定 BV 号视频的评论")
    p_rev.add_argument(
        "--limit",
        type=int,
        default=50,
        help="单次加载的最大条数 (默认: 50)",
    )
    p_rev.set_defaults(func=cmd_review)

    # 7. web-review
    p_web = sub.add_parser(
        "web-review",
        help="启动本地网页复核台 (默认 http://127.0.0.1:7860)",
    )
    _add_db_args(p_web)
    p_web.add_argument("--host", default="127.0.0.1", help="监听地址 (默认: 127.0.0.1)")
    p_web.add_argument("--port", type=int, default=7860, help="监听端口 (默认: 7860)")
    p_web.add_argument(
        "--no-browser", action="store_true", help="启动时不自动打开浏览器"
    )
    p_web.set_defaults(func=cmd_web_review)

    # 8. dedup
    p_dedup = sub.add_parser(
        "dedup",
        help="扫描并清理重复评论、刷屏及 @机器人误判，并重新清洗文本",
    )
    _add_db_args(p_dedup)
    p_dedup.add_argument("--bvid", help="仅处理指定 BV 号视频")
    p_dedup.add_argument(
        "--scan-only", action="store_true", help="仅输出扫描结果，不执行删除"
    )
    p_dedup.set_defaults(func=cmd_dedup)

    # 9. delete
    p_del = sub.add_parser(
        "delete",
        help="按 rpid、bvid、用户名或标签从数据库删除评论",
    )
    _add_db_args(p_del)
    p_del.add_argument("--rpid", type=int, nargs="*", help="要删除的评论 rpid 列表")
    p_del.add_argument("--bvid", help="要删除评论所属的视频 BV 号")
    p_del.add_argument(
        "--delete-video",
        action="store_true",
        help="配合 --bvid 使用：同时删除 videos 表中的该视频记录",
    )
    p_del.add_argument("--uname", help="按发送者昵称删除该用户的全部评论")
    p_del.add_argument(
        "--label",
        type=int,
        choices=[1, 0, -1, -2],
        help="按标签批量删除（如 --label -2 清空已丢弃评论）",
    )
    p_del.set_defaults(func=cmd_delete)

    # 10. evaluate
    p_eval = sub.add_parser(
        "evaluate",
        help="运行留一法交叉验证与参数校准，并导出 Markdown 和 CSV 报告",
    )
    _add_db_args(p_eval)
    _add_backend_args(p_eval, include_model_dir=True)
    p_eval.add_argument(
        "--top-n",
        type=int,
        default=15,
        help="终端展示的未标注高分评论条数 (默认: 15，全量导出至 CSV)",
    )
    p_eval.add_argument(
        "--output-dir",
        default="data/reports",
        help="报告与预测 CSV 的导出目录 (默认: data/reports)",
    )
    p_eval.set_defaults(func=cmd_evaluate)

    # 11. inspect
    p_insp = sub.add_parser(
        "inspect",
        help="对指定 BV 号视频执行规则匹配与向量判别检测",
    )
    _add_db_args(p_insp)
    _add_backend_args(p_insp, include_model_dir=True)
    p_insp.add_argument("--bvid", required=True, help="目标视频 BV 号 (如 BV1xxxxxxxxx)")
    p_insp.add_argument(
        "--refresh", action="store_true", help="重新从 B 站 API 拉取该视频最新评论"
    )
    p_insp.add_argument(
        "--ai-only", action="store_true", help="仅显示被判定为 AI 的评论"
    )
    p_insp.add_argument(
        "--top-n",
        type=int,
        default=30,
        help="终端最多展示的评论条数 (默认: 30，全量导出至 data/reports/inspect_<bvid>.csv)",
    )
    p_insp.set_defaults(func=cmd_inspect)

    # 12. profile
    p_prof = sub.add_parser(
        "profile",
        help="运行各模块耗时与吞吐基准测试",
    )
    _add_db_args(p_prof)
    _add_backend_args(p_prof, include_model_dir=True)
    p_prof.add_argument(
        "--skip-model",
        "--skip-gpu",
        action="store_true",
        dest="skip_model",
        help="跳过向量模型加载与推理测试",
    )
    p_prof.set_defaults(func=cmd_profile)

    # 13. build-userscript / export-assets
    p_bu = sub.add_parser(
        "build-userscript",
        aliases=["export-assets"],
        help="校准分类模型并导出纯 JSON 数据集 (`metadata.json` / `metadata_compact_1k.json` / `corpus.jsonl`) 与油猴脚本",
    )
    _add_db_args(p_bu)
    p_bu.add_argument(
        "--output-dir",
        default="dist",
        help="导出根目录，数据集位于 `<output-dir>/hf_dataset/` (默认: dist)",
    )
    p_bu.add_argument(
        "--model-dir",
        default=None,
        help="Model2Vec 模型路径或 HF Repo ID (默认读取 settings 中的 m2v 配置)",
    )
    p_bu.add_argument(
        "--version",
        default="v0.2.0",
        help="导出的数据集版本号 (默认: v0.2.0)",
    )
    p_bu.add_argument(
        "--hf-repo",
        default=None,
        help="Hugging Face Dataset 仓库 ID (默认读取 settings.huggingface.dataset_repo)",
    )
    p_bu.add_argument(
        "--push-hf",
        action="store_true",
        help="将生成的 `<output-dir>/hf_dataset/` 推送到 Hugging Face",
    )
    p_bu.add_argument(
        "--no-corpus",
        action="store_true",
        help="仅导出模型 JSON，跳过脱敏语料 `corpus.jsonl`",
    )
    p_bu.add_argument(
        "--no-compact-1k",
        action="store_true",
        help="跳过导出轻量 1K 档位 `metadata_compact_1k.json`",
    )
    p_bu.add_argument(
        "--include-unreviewed",
        action="store_true",
        help="同时纳入未人工复核的自动标注样本 (`reviewed=0`)；默认严格仅用 `reviewed=1`",
    )
    p_bu.set_defaults(func=cmd_build_userscript)

    # 14. import-userscript-feedback
    p_uf = sub.add_parser(
        "import-userscript-feedback",
        help="将油猴脚本导出的手动标注 JSON/CSV 导入 SQLite 并锁定",
    )
    _add_db_args(p_uf)
    p_uf.add_argument(
        "--input",
        required=True,
        help="油猴脚本导出的标注文件 (.json / .csv)",
    )
    p_uf.set_defaults(func=cmd_import_userscript_feedback)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    setup_logging(args.verbose)
    try:
        args.func(args)
    except FileNotFoundError as exc:
        console.print(f"[bold red]错误：{exc}[/bold red]")
        sys.exit(1)


if __name__ == "__main__":
    main()
