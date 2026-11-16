"""Human-in-the-Loop review workflow: CSV/JSONL export & import + interactive terminal review."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

from src.storage import CommentRecord, StorageDB, VideoRecord

CSV_FIELDNAMES = [
    "rpid",
    "bvid",
    "video_title",
    "uname",
    "user_level",
    "like_count",
    "label",
    "reviewed",
    "label_source",
    "ai_score",
    "ai_verdict",
    "raw_content",
    "clean_content",
    "masked_content",
]

LABEL_DISPLAY = {
    1: "[bold red]1 (AI 样本)[/bold red]",
    0: "[bold green]0 (人类样本)[/bold green]",
    -1: "[bold yellow]-1 (未标注)[/bold yellow]",
    -2: "[dim]-2 (已丢弃)[/dim]",
}


def filter_comments_for_review(
    db: StorageDB,
    filter_mode: str = "unreviewed",
    bvid: str | None = None,
    limit: int | None = None,
) -> list[CommentRecord]:
    """Retrieve comments matching the requested review filter mode."""
    mode = filter_mode.lower()
    if mode == "unreviewed":
        return db.get_comments(
            bvid=bvid,
            unreviewed_only=True,
            exclude_discarded=True,
            limit=limit,
        )
    if mode == "pos":
        return db.get_comments(label=1, bvid=bvid, limit=limit)
    if mode == "neg":
        return db.get_comments(label=0, bvid=bvid, limit=limit)
    if mode == "gray":
        return db.get_comments(label=-1, bvid=bvid, limit=limit)
    if mode == "verified":
        return db.get_comments(bvid=bvid, verified_only=True, limit=limit)
    # 'all'
    return db.get_comments(bvid=bvid, exclude_discarded=False, limit=limit)


def export_review_file(
    db: StorageDB,
    output_path: Path | str,
    filter_mode: str = "all",
    bvid: str | None = None,
) -> int:
    """Export comments to a UTF-8-SIG CSV (Excel friendly) or JSONL file for human auditing."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    videos_by_bvid = {v.bvid: v.title for v in db.get_all_videos(infected_only=False)}
    comments = filter_comments_for_review(db, filter_mode=filter_mode, bvid=bvid)

    rows: list[dict[str, Any]] = []
    for c in comments:
        ai_score = c.features.get("ai_score")
        rows.append(
            {
                "rpid": c.rpid,
                "bvid": c.bvid,
                "video_title": videos_by_bvid.get(c.bvid, ""),
                "uname": c.uname,
                "user_level": c.user_level,
                "like_count": c.like_count,
                "label": c.label,
                "reviewed": c.reviewed,
                "label_source": c.label_source,
                "ai_score": f"{float(ai_score):.4f}" if ai_score is not None else "",
                "ai_verdict": c.features.get("ai_verdict", ""),
                "raw_content": c.raw_content,
                "clean_content": c.clean_content,
                "masked_content": c.masked_content,
            }
        )

    if out.suffix.lower() == ".jsonl":
        with out.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    else:
        # Use utf-8-sig so Microsoft Excel on Windows opens Chinese text without garbling
        try:
            with out.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
                writer.writeheader()
                writer.writerows(rows)
        except PermissionError:
            fallback = out.with_name(f"{out.stem}_new{out.suffix}")
            with fallback.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
                writer.writeheader()
                writer.writerows(rows)

    return len(rows)


def import_review_file(
    db: StorageDB,
    input_path: Path | str,
    mark_all_reviewed: bool = False,
) -> dict[str, int]:
    """Import human-edited CSV or JSONL file back into SQLite and lock reviewed rows.

    A row is updated and locked (`reviewed=1, label_source='manual_review'`) when:
    - Its `label` differs from the current database `label`, OR
    - Its `reviewed` column in the file is set to `1`, OR
    - `mark_all_reviewed=True` is passed.
    """
    inp = Path(input_path)
    if not inp.exists():
        raise FileNotFoundError(f"找不到复核文件: {inp}")

    rows: list[dict[str, Any]] = []
    if inp.suffix.lower() == ".jsonl":
        with inp.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    else:
        with inp.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(dict(row))

    total_read = len(rows)
    updated_count = 0
    changed_label_count = 0
    unchanged_count = 0

    for r in rows:
        raw_rpid = str(r.get("rpid", "")).strip()
        if not raw_rpid:
            continue
        rpid = int(raw_rpid)
        new_label = int(str(r.get("label", "-1")).strip())
        file_reviewed = int(str(r.get("reviewed", "0")).strip() or "0")

        existing = db.get_comment_by_rpid(rpid)
        if existing is None:
            continue

        label_changed = new_label != existing.label
        should_lock = label_changed or (file_reviewed == 1) or mark_all_reviewed

        if should_lock:
            db.update_comment_review(
                rpid=rpid,
                label=new_label,
                label_source="manual_review",
                reviewed=1,
            )
            updated_count += 1
            if label_changed:
                changed_label_count += 1
        else:
            unchanged_count += 1

    return {
        "total_read": total_read,
        "locked_reviewed": updated_count,
        "changed_labels": changed_label_count,
        "unchanged": unchanged_count,
    }


def run_interactive_review(
    db: StorageDB,
    console: Console,
    filter_mode: str = "unreviewed",
    bvid: str | None = None,
    limit: int = 50,
) -> dict[str, int]:
    """Interactive terminal shortcut review session (`python -m src.cli review`)."""
    videos_by_bvid = {v.bvid: v.title for v in db.get_all_videos(infected_only=False)}
    comments = filter_comments_for_review(
        db, filter_mode=filter_mode, bvid=bvid, limit=limit
    )

    if not comments:
        console.print(
            f"[bold green]当前筛选条件下没有待复核评论 (filter={filter_mode}, bvid={bvid or 'ALL'})。[/bold green]"
        )
        return {"reviewed": 0, "skipped": 0}

    console.print(
        Panel.fit(
            f"共加载 [bold cyan]{len(comments)}[/bold cyan] 条待复核评论。\n"
            "快捷键：\n"
            "  [bold red][1][/bold red] 标为 AI 样本 (label=1)      "
            "[bold green][0][/bold green] 标为人类样本 (label=0)\n"
            "  [bold cyan][y/回车][/bold cyan] 确认当前标签并锁定   "
            "[bold yellow][g][/bold yellow] 标为未标注 (label=-1)\n"
            "  [dim][d][/dim] 标为丢弃 (label=-2)          "
            "[bold][s][/bold] 跳过   [bold magenta][q][/bold magenta] 退出",
            title="终端交互复核",
        )
    )

    reviewed_cnt = 0
    skipped_cnt = 0

    for idx, c in enumerate(comments, start=1):
        v_title = videos_by_bvid.get(c.bvid, "")[:38]
        cur_label_str = LABEL_DISPLAY.get(c.label, str(c.label))
        rev_badge = "[bold green]已复核[/bold green]" if c.reviewed else "[yellow]未复核[/yellow]"

        console.print(
            Panel(
                f"[bold]视频:[/bold] {c.bvid} 《{v_title}》\n"
                f"[bold]用户:[/bold] [cyan]{c.uname}[/cyan] (LV{c.user_level} | 赞 {c.like_count} | rpid={c.rpid})\n"
                f"[bold]当前标签:[/bold] {cur_label_str}  (来源: {c.label_source} | 状态: {rev_badge})\n"
                f"────────────────────────────────────────────────────────\n"
                f"[bold white]原文:[/bold white] {c.raw_content}\n"
                f"[dim]清洗:[/dim] {c.clean_content}\n"
                f"[dim]骨架:[/dim] {c.masked_content}",
                title=f"进度 [{idx}/{len(comments)}]",
                border_style="cyan",
            )
        )

        choice = (
            Prompt.ask(
                "操作 [1=AI / 0=人类 / y=确认 / g=未标注 / d=丢弃 / s=跳过 / q=退出]",
                default="y",
            )
            .strip()
            .lower()
        )

        if choice == "q":
            console.print("[yellow]已保存进度并退出。[/yellow]")
            break
        if choice == "s":
            skipped_cnt += 1
            continue

        target_label = c.label
        if choice == "1":
            target_label = 1
        elif choice == "0":
            target_label = 0
        elif choice == "g":
            target_label = -1
        elif choice == "d":
            target_label = -2
        elif choice in ("y", ""):
            target_label = c.label
        else:
            console.print(f"[red]无效输入 '{choice}'，已跳过。[/red]")
            skipped_cnt += 1
            continue

        db.update_comment_review(
            rpid=c.rpid,
            label=target_label,
            label_source="manual_review",
            reviewed=1,
        )
        reviewed_cnt += 1
        console.print(
            f"  -> 已锁定 rpid={c.rpid} 为 {LABEL_DISPLAY.get(target_label, str(target_label))}\n"
        )

    return {"reviewed": reviewed_cnt, "skipped": skipped_cnt}


def import_userscript_feedback(
    db: StorageDB,
    input_path: Path | str,
    cleaner: Any,
    masker: Any,
) -> dict[str, int]:
    """Import browser userscript manual feedback (JSON array or CSV) into SQLite with review lock."""
    inp = Path(input_path)
    if not inp.exists():
        raise FileNotFoundError(f"找不到导出标注文件: {inp}")

    rows: list[dict[str, Any]] = []
    if inp.suffix.lower() in (".json", ".jsonl"):
        raw_text = inp.read_text(encoding="utf-8-sig").strip()
        if raw_text:
            if raw_text.startswith(("[", "{")):
                parsed = json.loads(raw_text)
                if isinstance(parsed, list):
                    rows = [r for r in parsed if isinstance(r, dict)]
                elif isinstance(parsed, dict):
                    items = parsed.get("items") or parsed.get("samples") or parsed.get("data") or []
                    if isinstance(items, list):
                        rows = [r for r in items if isinstance(r, dict)]
            else:
                for line in raw_text.splitlines():
                    if line.strip():
                        rows.append(json.loads(line))
    else:
        with inp.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(dict(row))

    updated_existing = 0
    inserted_new = 0
    skipped = 0
    new_records: list[CommentRecord] = []
    ensured_bvids: set[str] = set()

    for r in rows:
        raw_rpid = str(r.get("rpid", "")).strip()
        if not raw_rpid:
            skipped += 1
            continue
        try:
            rpid = int(raw_rpid)
            new_label = int(str(r.get("label", "-1")).strip())
        except ValueError:
            skipped += 1
            continue

        if new_label not in (1, 0, -1, -2):
            skipped += 1
            continue

        existing = db.get_comment_by_rpid(rpid)
        if existing is not None:
            db.update_comment_review(
                rpid=rpid,
                label=new_label,
                label_source="userscript_manual",
                reviewed=1,
            )
            updated_existing += 1
            continue

        raw_content = str(r.get("raw_content") or r.get("content") or r.get("clean_content") or "").strip()
        if not raw_content:
            skipped += 1
            continue

        aid = int(str(r.get("aid") or r.get("oid") or 0).strip() or 0)
        bvid = str(r.get("bvid") or "").strip()
        if not bvid:
            bvid = f"av{aid}" if aid else "BV_USERSCRIPT"

        if bvid not in ensured_bvids:
            if db.get_video(bvid) is None:
                db.upsert_video(
                    VideoRecord(
                        bvid=bvid,
                        aid=aid,
                        title=str(r.get("video_title") or r.get("title") or "").strip(),
                    )
                )
            ensured_bvids.add(bvid)

        clean_c = cleaner.clean(raw_content) or raw_content
        masked_c = masker.mask(clean_c)
        new_records.append(
            CommentRecord(
                rpid=rpid,
                bvid=bvid,
                aid=aid,
                mid=int(str(r.get("mid") or r.get("uid") or 0).strip() or 0),
                uname=str(r.get("uname") or "未知用户").strip(),
                user_level=int(str(r.get("user_level") or r.get("level") or 0).strip() or 0),
                like_count=int(str(r.get("like_count") or r.get("like") or 0).strip() or 0),
                ctime=int(str(r.get("ctime") or r.get("timestamp") or 0).strip() or 0),
                raw_content=raw_content,
                clean_content=clean_c,
                masked_content=masked_c,
                label=new_label,
                label_source="userscript_manual",
                reviewed=1,
            )
        )

    if new_records:
        db.upsert_comments(new_records)
        inserted_new = len(new_records)

    return {
        "total_read": len(rows),
        "updated_existing": updated_existing,
        "inserted_new": inserted_new,
        "skipped": skipped,
    }
