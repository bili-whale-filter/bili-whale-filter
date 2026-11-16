"""Lightweight Web Interactive Review, Deduplication & Deletion Server (FastAPI).

Launch via:
    python -m src.cli web-review --port 7860
"""

from __future__ import annotations

from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from src.config import load_anchor_rules, load_settings, resolve_project_path
from src.preprocessing.cleaner import TextCleaner
from src.preprocessing.masker import StructuralMasker
from src.rules.anchor import AnchorJudge
from src.storage import StorageDB


class LabelUpdateReq(BaseModel):
    rpid: int
    label: int
    reviewed: int = 1


class BatchLabelUpdateReq(BaseModel):
    rpids: list[int]
    label: int
    reviewed: int = 1


class DeleteReq(BaseModel):
    rpids: list[int] | None = None
    bvid: str | None = None
    uname: str | None = None
    label: int | None = None
    delete_video_record: bool = False


class CleanupReq(BaseModel):
    delete_duplicates: bool = True
    delete_spam: bool = True
    delete_too_short: bool = True
    fix_summon_fp: str = "delete"
    bvid: str | None = None


def create_review_app(db_path: str | None = None) -> FastAPI:
    settings = load_settings()
    rules = load_anchor_rules()
    rel_db = db_path or settings.get("storage", {}).get("db_path", "data/storage.db")
    db = StorageDB(resolve_project_path(rel_db))
    cleaner = TextCleaner(rules)
    masker = StructuralMasker(rules)
    judge = AnchorJudge(rules)

    app = FastAPI(title="Bili-Whale-Filter Web Review Panel")

    @app.get("/", response_class=HTMLResponse)
    def index_page() -> str:
        return WEB_UI_HTML

    @app.get("/api/overview")
    def get_overview() -> dict[str, Any]:
        stats = db.get_stats()
        videos = db.get_all_videos(infected_only=False)
        all_comments = db.get_comments(exclude_discarded=False)
        counts_by_bvid: dict[str, dict[str, int]] = {}
        for c in all_comments:
            entry = counts_by_bvid.setdefault(
                c.bvid, {"total": 0, "pos": 0, "neg": 0, "gray": 0, "reviewed": 0}
            )
            entry["total"] += 1
            if c.label == 1:
                entry["pos"] += 1
            elif c.label == 0:
                entry["neg"] += 1
            elif c.label == -1:
                entry["gray"] += 1
            if c.reviewed == 1:
                entry["reviewed"] += 1

        video_list = [
            {
                "bvid": v.bvid,
                "title": v.title or v.bvid,
                "has_subtitle": bool(v.subtitle_text),
                **counts_by_bvid.get(
                    v.bvid, {"total": 0, "pos": 0, "neg": 0, "gray": 0, "reviewed": 0}
                ),
            }
            for v in videos
        ]
        return {"stats": stats, "videos": video_list}

    @app.get("/api/comments")
    def list_comments(
        bvid: str | None = Query(default=None),
        label: str | None = Query(default=None),
        reviewed: str | None = Query(default=None),
        search: str | None = Query(default=None),
        sort: str | None = Query(default="default"),
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=40, ge=5, le=200),
    ) -> dict[str, Any]:
        special_mode = label if label in ("gray_suspect", "cv_errors") else None
        if special_mode == "gray_suspect":
            label_int: int | None = -1
        elif special_mode == "cv_errors":
            label_int = None
        else:
            label_int = int(label) if (label is not None and label != "" and label != "all") else None

        exclude_disc = label_int != -2 and label != "all_with_discarded"

        comments = db.get_comments(
            label=label_int,
            bvid=bvid if bvid and bvid != "all" else None,
            verified_only=(reviewed == "1"),
            unreviewed_only=(reviewed == "0"),
            exclude_discarded=exclude_disc,
        )

        if special_mode == "gray_suspect":
            comments = [
                c
                for c in comments
                if "AI" in str(c.features.get("ai_verdict", ""))
            ]
        elif special_mode == "cv_errors":
            comments = [
                c
                for c in comments
                if c.features.get("cv_error") and c.features.get("cv_error") != "OK"
            ]

        if search and search.strip():
            q = search.strip().lower()
            comments = [
                c
                for c in comments
                if q in c.uname.lower()
                or q in c.raw_content.lower()
                or q in c.clean_content.lower()
                or q == str(c.rpid)
            ]

        if sort == "ai_score_desc" or special_mode in ("gray_suspect", "cv_errors"):
            comments.sort(
                key=lambda c: float(c.features.get("ai_score", -999.0)),
                reverse=True,
            )
        elif sort == "ai_score_asc":
            comments.sort(
                key=lambda c: float(c.features.get("ai_score", 999.0)),
            )
        elif sort == "likes_desc":
            comments.sort(key=lambda c: c.like_count, reverse=True)

        total = len(comments)
        start = (page - 1) * page_size
        page_items = comments[start : start + page_size]

        videos_map = {v.bvid: v.title for v in db.get_all_videos(infected_only=False)}
        items_out = [
            {
                "rpid": str(c.rpid),
                "bvid": c.bvid,
                "video_title": videos_map.get(c.bvid, c.bvid),
                "uname": c.uname,
                "user_level": c.user_level,
                "like_count": c.like_count,
                "label": c.label,
                "label_source": c.label_source,
                "reviewed": c.reviewed,
                "ai_score": c.features.get("ai_score"),
                "ai_verdict": c.features.get("ai_verdict", ""),
                "cv_error": c.features.get("cv_error", ""),
                "raw_content": c.raw_content,
                "clean_content": c.clean_content,
                "masked_content": c.masked_content,
                "is_spam_hint": cleaner.is_repetitive_spam(c.raw_content, c.clean_content),
                "is_summon_hint": judge.is_human_summon_command(c.uname, c.raw_content),
            }
            for c in page_items
        ]
        return {
            "total": total,
            "page": page,
            "page_size": page_size,
            "items": items_out,
        }

    @app.post("/api/comments/update")
    def update_single_comment(req: LabelUpdateReq) -> dict[str, Any]:
        ok = db.update_comment_review(
            rpid=int(req.rpid),
            label=int(req.label),
            label_source="manual_review",
            reviewed=int(req.reviewed),
        )
        if not ok:
            raise HTTPException(status_code=404, detail=f"Comment rpid={req.rpid} not found")
        return {"ok": True, "rpid": str(req.rpid), "label": req.label, "reviewed": req.reviewed}

    @app.post("/api/comments/batch-update")
    def update_batch_comments(req: BatchLabelUpdateReq) -> dict[str, Any]:
        updated = db.batch_update_comment_review(
            rpids=[int(r) for r in req.rpids],
            label=int(req.label),
            label_source="manual_review",
            reviewed=int(req.reviewed),
        )
        return {"ok": True, "updated": updated}

    @app.post("/api/comments/delete")
    def delete_comments_api(req: DeleteReq) -> dict[str, Any]:
        deleted = db.delete_comments(
            rpids=[int(r) for r in req.rpids] if req.rpids else None,
            bvid=req.bvid,
            uname=req.uname,
            label=req.label,
            delete_video_record=req.delete_video_record,
        )
        return {"ok": True, "deleted": deleted}

    @app.get("/api/scan-duplicates")
    def scan_duplicates_api(bvid: str | None = Query(default=None)) -> dict[str, Any]:
        target_bvid = bvid if (bvid and bvid != "all") else None
        scan = db.scan_duplicates_and_spam(cleaner=cleaner, judge=judge, bvid=target_bvid)
        return {
            "total_scanned": scan["total_scanned"],
            "duplicate_count": len(scan["duplicate_rpids"]),
            "duplicate_groups": scan["duplicate_groups"][:25],
            "repetitive_spam_count": len(scan["repetitive_spam_rpids"]),
            "repetitive_spam_samples": scan["repetitive_spam_samples"],
            "summon_fp_count": len(scan["summon_fp_rpids"]),
            "summon_fp_samples": scan["summon_fp_samples"],
            "too_short_count": len(scan["too_short_rpids"]),
        }

    @app.post("/api/execute-cleanup")
    def execute_cleanup_api(req: CleanupReq) -> dict[str, Any]:
        target_bvid = req.bvid if (req.bvid and req.bvid != "all") else None
        result = db.execute_cleanup_and_reclean(
            cleaner=cleaner,
            masker=masker,
            judge=judge,
            delete_duplicates=req.delete_duplicates,
            delete_spam=req.delete_spam,
            delete_too_short=req.delete_too_short,
            fix_summon_fp=req.fix_summon_fp,
            bvid=target_bvid,
        )
        return {"ok": True, "result": result}

    return app


def run_web_review_server(
    host: str = "127.0.0.1",
    port: int = 7860,
    open_browser: bool = True,
    db_path: str | None = None,
) -> None:
    app = create_review_app(db_path=db_path)
    url = f"http://{host}:{port}"
    if open_browser:
        import threading
        import webbrowser

        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")


WEB_UI_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Bili-Whale-Filter 评论复核台</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --card-hover: #263449;
      --border: #334155;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --ai: #ef4444;
      --ai-bg: rgba(239, 68, 68, 0.15);
      --human: #10b981;
      --human-bg: rgba(16, 185, 129, 0.15);
      --gray: #f59e0b;
      --gray-bg: rgba(245, 158, 11, 0.15);
      --accent: #38bdf8;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      background: var(--bg);
      color: var(--text);
      font-size: 14px;
    }
    header {
      background: #0b1120;
      border-bottom: 1px solid var(--border);
      padding: 14px 24px;
      position: sticky;
      top: 0;
      z-index: 50;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 10px;
      font-size: 17px;
      font-weight: 700;
      color: var(--accent);
    }
    .stats-bar {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
    }
    .stat-pill {
      background: var(--card);
      border: 1px solid var(--border);
      padding: 5px 12px;
      border-radius: 999px;
      font-size: 13px;
      display: flex;
      align-items: center;
      gap: 6px;
    }
    .stat-pill b { font-size: 14px; }
    .container {
      max-width: 1440px;
      margin: 0 auto;
      padding: 16px 24px 60px;
    }
    .toolbar {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 16px;
      margin-bottom: 14px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
    }
    .filter-group, .action-group {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }
    select, input[type="text"] {
      background: #0f172a;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px 10px;
      font-size: 13px;
    }
    input[type="text"] { min-width: 220px; }
    button {
      cursor: pointer;
      border: 1px solid var(--border);
      background: #1e293b;
      color: var(--text);
      padding: 6px 12px;
      border-radius: 6px;
      font-size: 13px;
      font-weight: 500;
      transition: all 0.15s;
    }
    button:hover { background: #334155; }
    .btn-primary { background: #0284c7; border-color: #0369a1; color: #fff; }
    .btn-primary:hover { background: #0369a1; }
    .btn-danger { background: rgba(239, 68, 68, 0.2); border-color: #dc2626; color: #fca5a5; }
    .btn-danger:hover { background: #dc2626; color: #fff; }
    .btn-ai { background: var(--ai-bg); border-color: var(--ai); color: #fca5a5; }
    .btn-ai:hover, .btn-ai.active { background: var(--ai); color: #fff; }
    .btn-human { background: var(--human-bg); border-color: var(--human); color: #6ee7b7; }
    .btn-human:hover, .btn-human.active { background: var(--human); color: #fff; }
    .btn-gray { background: var(--gray-bg); border-color: var(--gray); color: #fcd34d; }
    .btn-gray:hover, .btn-gray.active { background: var(--gray); color: #000; }

    /* Dedup Drawer */
    #dedup-panel {
      display: none;
      background: #172033;
      border: 1px solid #38bdf8;
      border-radius: 10px;
      padding: 16px;
      margin-bottom: 16px;
    }
    .dedup-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 12px;
      margin-top: 12px;
    }
    .dedup-box {
      background: #0f172a;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
      max-height: 240px;
      overflow-y: auto;
      font-size: 12px;
    }
    .dedup-box h4 { margin: 0 0 8px 0; color: var(--accent); font-size: 13px; }
    .dedup-item {
      border-bottom: 1px dashed #1e293b;
      padding: 4px 0;
      color: #cbd5e1;
    }

    /* Comment Cards */
    .comment-list {
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .comment-row {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px 16px;
      display: grid;
      grid-template-columns: 28px 1fr 290px;
      gap: 12px;
      align-items: start;
      transition: background 0.12s, border-color 0.12s;
    }
    .comment-row:hover { background: var(--card-hover); }
    .comment-row.focused {
      border-color: var(--accent);
      box-shadow: 0 0 0 1px var(--accent);
    }
    .meta-line {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      margin-bottom: 6px;
      font-size: 12px;
      color: var(--muted);
    }
    .uname { font-weight: 600; color: #38bdf8; font-size: 13px; }
    .badge {
      padding: 2px 8px;
      border-radius: 4px;
      font-size: 11px;
      font-weight: 600;
    }
    .badge-ai { background: var(--ai-bg); color: #fca5a5; border: 1px solid var(--ai); }
    .badge-human { background: var(--human-bg); color: #6ee7b7; border: 1px solid var(--human); }
    .badge-gray { background: var(--gray-bg); color: #fcd34d; border: 1px solid var(--gray); }
    .badge-disc { background: #334155; color: #94a3b8; }
    .badge-lock { background: rgba(56, 189, 248, 0.15); color: #38bdf8; border: 1px solid #0284c7; }
    .badge-warn { background: rgba(244, 63, 94, 0.2); color: #fda4af; border: 1px solid #e11d48; }

    .raw-text {
      font-size: 14px;
      line-height: 1.5;
      color: #f8fafc;
      margin-bottom: 6px;
      word-break: break-word;
    }
    .sub-text {
      font-size: 12px;
      color: #94a3b8;
      line-height: 1.4;
      background: rgba(15, 23, 42, 0.6);
      padding: 5px 8px;
      border-radius: 4px;
      word-break: break-word;
    }
    .sub-text span { color: #64748b; }
    .row-actions {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      justify-content: flex-end;
    }
    .row-actions button {
      padding: 5px 9px;
      font-size: 12px;
    }
    .pagination {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-top: 16px;
      padding: 10px 16px;
      background: var(--card);
      border-radius: 8px;
      border: 1px solid var(--border);
    }
    .shortcut-tip {
      font-size: 12px;
      color: var(--muted);
    }
    kbd {
      background: #0f172a;
      border: 1px solid #475569;
      border-radius: 4px;
      padding: 1px 5px;
      font-size: 11px;
      color: #e2e8f0;
    }
    #toast {
      position: fixed;
      bottom: 20px;
      right: 24px;
      background: #0284c7;
      color: #fff;
      padding: 10px 18px;
      border-radius: 8px;
      font-size: 13px;
      display: none;
      z-index: 100;
      box-shadow: 0 4px 12px rgba(0,0,0,0.4);
    }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      Bili-Whale-Filter 评论复核台
    </div>
    <div class="stats-bar" id="stats-bar">
      加载中...
    </div>
  </header>

  <div class="container">
    <!-- Filter & Search Toolbar -->
    <div class="toolbar">
      <div class="filter-group">
        <select id="filter-bvid" onchange="resetPageAndLoad()">
          <option value="all">全部视频</option>
        </select>
        <select id="filter-label" onchange="resetPageAndLoad()">
          <option value="all">全部有效评论</option>
          <option value="gray_suspect">未标注疑似 AI</option>
          <option value="cv_errors">交叉验证误判/漏判</option>
          <option value="1">1: AI 样本</option>
          <option value="0">0: 人类样本</option>
          <option value="-1">-1: 未标注</option>
          <option value="-2">-2: 已丢弃</option>
        </select>
        <select id="filter-reviewed" onchange="resetPageAndLoad()">
          <option value="all">全部复核状态</option>
          <option value="0">未复核 (0)</option>
          <option value="1">已锁定 (1)</option>
        </select>
        <select id="filter-sort" onchange="resetPageAndLoad()">
          <option value="default">默认时间顺序</option>
          <option value="ai_score_desc">AI 得分从高到低</option>
          <option value="ai_score_asc">AI 得分从低到高</option>
          <option value="likes_desc">点赞数从高到低</option>
        </select>
        <input type="text" id="filter-search" placeholder="搜索昵称 / 评论内容 / rpid..." onkeydown="if(event.key==='Enter') resetPageAndLoad()" />
        <button class="btn-primary" onclick="resetPageAndLoad()">搜索 / 刷新</button>
      </div>

      <div class="action-group">
        <button class="btn-primary" onclick="openDedupScanner()">查重与刷屏清理</button>
        <button onclick="deleteCurrentVideoComments()" class="btn-danger" title="删除当前选中视频及其全部评论">删除当前视频</button>
      </div>
    </div>

    <!-- Deduplication & Spam Cleanup Drawer -->
    <div id="dedup-panel">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
        <div>
          <strong style="font-size:15px; color:#38bdf8;">查重、刷屏与 @机器人误判扫描</strong>
          <span id="dedup-summary" style="margin-left:12px; color:#cbd5e1;">正在扫描...</span>
        </div>
        <div style="display:flex; gap:8px;">
          <button class="btn-danger" onclick="executeCleanup()">删除噪声并重新清洗</button>
          <button onclick="document.getElementById('dedup-panel').style.display='none'">关闭</button>
        </div>
      </div>
      <div class="dedup-grid" id="dedup-details"></div>
    </div>

    <!-- Batch Selection & Keyboard Shortcut Bar -->
    <div class="toolbar" style="padding: 8px 16px;">
      <div class="filter-group">
        <label style="display:flex; align-items:center; gap:6px; cursor:pointer;">
          <input type="checkbox" id="select-all-cb" onchange="toggleSelectAll(this.checked)" />
          <span>全选本页</span>
        </label>
        <span id="selected-count" style="color:var(--accent); font-size:12px;">已选 0 条</span>
        <button class="btn-ai" onclick="batchUpdateSelected(1)">批量标为 AI (1)</button>
        <button class="btn-human" onclick="batchUpdateSelected(0)">批量标为人类 (0)</button>
        <button class="btn-gray" onclick="batchUpdateSelected(-1)">批量标为未标注 (-1)</button>
        <button class="btn-danger" onclick="batchDeleteSelected()">批量删除</button>
      </div>
      <div class="shortcut-tip">
        快捷键：点击任意行后按 <kbd>↑</kbd><kbd>↓</kbd> 切换，<kbd>1</kbd> AI，<kbd>0</kbd> 人类，<kbd>g</kbd> 未标注，<kbd>Enter</kbd> 确认锁定，<kbd>x</kbd> 删除
      </div>
    </div>

    <!-- Comments List -->
    <div class="comment-list" id="comment-list"></div>

    <!-- Pagination -->
    <div class="pagination">
      <div id="page-info">共 0 条</div>
      <div style="display:flex; gap:8px; align-items:center;">
        <button onclick="changePage(-1)">上一页</button>
        <span id="page-num">第 1 页</span>
        <button onclick="changePage(1)">下一页</button>
      </div>
    </div>
  </div>

  <div id="toast"></div>

  <script>
    let currentPage = 1;
    let pageSize = 40;
    let totalItems = 0;
    let currentItems = [];
    let focusedIndex = -1;
    let selectedRpids = new Set();

    function showToast(msg) {
      const t = document.getElementById('toast');
      t.textContent = msg;
      t.style.display = 'block';
      clearTimeout(window._toastTimer);
      window._toastTimer = setTimeout(() => { t.style.display = 'none'; }, 2400);
    }

    async function loadOverview() {
      const res = await fetch('/api/overview');
      const data = await res.json();
      const s = data.stats;
      document.getElementById('stats-bar').innerHTML = `
        <div class="stat-pill">视频: <b>${s.total_videos}</b></div>
        <div class="stat-pill" style="border-color:var(--ai)">AI(1): <b style="color:#fca5a5">${s.positive_ai_comments}</b></div>
        <div class="stat-pill" style="border-color:var(--human)">人类(0): <b style="color:#6ee7b7">${s.negative_human_comments}</b></div>
        <div class="stat-pill" style="border-color:var(--gray)">未标注(-1): <b style="color:#fcd34d">${s.unlabeled_gray_comments}</b></div>
        <div class="stat-pill">已锁定: <b style="color:#38bdf8">${s.reviewed_comments}</b></div>
      `;

      const sel = document.getElementById('filter-bvid');
      const curVal = sel.value;
      sel.innerHTML = `<option value="all">全部视频 (${s.total_videos})</option>`;
      for (const v of data.videos) {
        const subTag = v.has_subtitle ? '[字幕] ' : '';
        const titleShort = v.title.length > 26 ? v.title.slice(0, 26) + '…' : v.title;
        sel.innerHTML += `<option value="${v.bvid}">${subTag}[${v.bvid}] ${titleShort} (总:${v.total} | AI:${v.pos} | 人:${v.neg})</option>`;
      }
      if ([...sel.options].some(o => o.value === curVal)) {
        sel.value = curVal;
      }
    }

    function resetPageAndLoad() {
      currentPage = 1;
      selectedRpids.clear();
      document.getElementById('select-all-cb').checked = false;
      updateSelectedCount();
      loadComments();
    }

    async function loadComments() {
      const bvid = document.getElementById('filter-bvid').value;
      const label = document.getElementById('filter-label').value;
      const reviewed = document.getElementById('filter-reviewed').value;
      const sort = document.getElementById('filter-sort').value;
      const search = document.getElementById('filter-search').value;

      const params = new URLSearchParams({
        bvid, label, reviewed, sort, search,
        page: currentPage,
        page_size: pageSize
      });
      const res = await fetch('/api/comments?' + params.toString());
      const data = await res.json();
      totalItems = data.total;
      currentItems = data.items;
      focusedIndex = currentItems.length > 0 ? 0 : -1;
      renderComments();
    }

    function labelBadgeHtml(label) {
      if (label === 1) return `<span class="badge badge-ai">1: AI 样本</span>`;
      if (label === 0) return `<span class="badge badge-human">0: 人类样本</span>`;
      if (label === -1) return `<span class="badge badge-gray">-1: 未标注</span>`;
      return `<span class="badge badge-disc">-2: 已丢弃</span>`;
    }

    function aiScoreBadgeHtml(c) {
      if (c.ai_score === null || c.ai_score === undefined) return '';
      const scoreStr = Number(c.ai_score).toFixed(3);
      const v = c.ai_verdict || '';
      if (v.includes('高置信') || v.includes('FP')) {
        return `<span class="badge badge-warn">AI分: ${scoreStr} (${escapeHtml(v)})</span>`;
      }
      if (v.includes('疑似') || v.includes('FN')) {
        return `<span class="badge badge-gray">AI分: ${scoreStr} (${escapeHtml(v)})</span>`;
      }
      return `<span class="badge badge-disc">AI分: ${scoreStr}</span>`;
    }

    function escapeHtml(str) {
      return (str || '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    }

    function renderComments() {
      const container = document.getElementById('comment-list');
      if (currentItems.length === 0) {
        container.innerHTML = `<div style="text-align:center; padding:40px; color:var(--muted);">当前筛选条件下没有评论数据</div>`;
      } else {
        container.innerHTML = currentItems.map((c, idx) => {
          const checked = selectedRpids.has(c.rpid) ? 'checked' : '';
          const focused = idx === focusedIndex ? 'focused' : '';
          const lockBadge = c.reviewed === 1
            ? `<span class="badge badge-lock">已锁定 (${escapeHtml(c.label_source)})</span>`
            : `<span class="badge badge-disc">未复核 (${escapeHtml(c.label_source)})</span>`;
          const scoreBadge = aiScoreBadgeHtml(c);
          const spamWarn = c.is_spam_hint ? `<span class="badge badge-warn">疑似刷屏</span>` : '';
          const summonWarn = c.is_summon_hint ? `<span class="badge badge-warn">@机器人指令</span>` : '';

          return `
            <div class="comment-row ${focused}" id="row-${c.rpid}" onclick="focusRow(${idx})">
              <div style="padding-top:4px;">
                <input type="checkbox" class="row-cb" data-rpid="${c.rpid}" ${checked} onclick="event.stopPropagation(); toggleRowSelect('${c.rpid}', this.checked)" />
              </div>
              <div>
                <div class="meta-line">
                  <span class="uname">${escapeHtml(c.uname)}</span>
                  <span>LV${c.user_level}</span>
                  <span>赞 ${c.like_count}</span>
                  <span>${escapeHtml(c.bvid)} 《${escapeHtml(c.video_title.slice(0, 24))}》</span>
                  <span id="badge-${c.rpid}">${labelBadgeHtml(c.label)}</span>
                  <span id="lock-${c.rpid}">${lockBadge}</span>
                  ${scoreBadge} ${spamWarn} ${summonWarn}
                  <span style="color:#475569">rpid: ${c.rpid}</span>
                </div>
                <div class="raw-text">${escapeHtml(c.raw_content)}</div>
                <div class="sub-text">
                  <div><span>[清洗]</span> ${escapeHtml(c.clean_content)}</div>
                  <div><span>[骨架]</span> ${escapeHtml(c.masked_content)}</div>
                </div>
              </div>
              <div class="row-actions" onclick="event.stopPropagation()">
                <button class="btn-ai ${c.label===1?'active':''}" onclick="setLabel('${c.rpid}', 1)">AI (1)</button>
                <button class="btn-human ${c.label===0?'active':''}" onclick="setLabel('${c.rpid}', 0)">人类 (0)</button>
                <button class="btn-gray ${c.label===-1?'active':''}" onclick="setLabel('${c.rpid}', -1)">未标注 (-1)</button>
                <button onclick="setLabel('${c.rpid}', ${c.label})" title="确认当前标签并锁定">确认</button>
                <button class="btn-danger" onclick="deleteSingle('${c.rpid}')" title="从数据库删除该条评论">删除</button>
              </div>
            </div>
          `;
        }).join('');
      }

      const maxPage = Math.max(1, Math.ceil(totalItems / pageSize));
      document.getElementById('page-info').textContent = `共 ${totalItems} 条评论 (每页 ${pageSize} 条)`;
      document.getElementById('page-num').textContent = `第 ${currentPage} / ${maxPage} 页`;
    }

    function focusRow(idx) {
      focusedIndex = idx;
      document.querySelectorAll('.comment-row').forEach((el, i) => {
        el.classList.toggle('focused', i === idx);
      });
    }

    function toggleRowSelect(rpid, checked) {
      if (checked) selectedRpids.add(rpid);
      else selectedRpids.delete(rpid);
      updateSelectedCount();
    }

    function toggleSelectAll(checked) {
      currentItems.forEach(c => {
        if (checked) selectedRpids.add(c.rpid);
        else selectedRpids.delete(c.rpid);
      });
      document.querySelectorAll('.row-cb').forEach(cb => { cb.checked = checked; });
      updateSelectedCount();
    }

    function updateSelectedCount() {
      document.getElementById('selected-count').textContent = `已选 ${selectedRpids.size} 条`;
    }

    async function setLabel(rpid, label, advanceFocus = false) {
      const res = await fetch('/api/comments/update', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ rpid: Number(rpid), label: Number(label), reviewed: 1 })
      });
      if (res.ok) {
        const item = currentItems.find(x => x.rpid === String(rpid));
        if (item) {
          item.label = label;
          item.reviewed = 1;
          item.label_source = 'manual_review';
        }
        if (advanceFocus && focusedIndex < currentItems.length - 1) {
          focusedIndex++;
        }
        renderComments();
        loadOverview();
        showToast(`已锁定 rpid=${rpid} 为 ${label}`);
      }
    }

    async function deleteSingle(rpid, advanceFocus = false) {
      const res = await fetch('/api/comments/delete', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ rpids: [Number(rpid)] })
      });
      if (res.ok) {
        selectedRpids.delete(String(rpid));
        currentItems = currentItems.filter(x => x.rpid !== String(rpid));
        totalItems = Math.max(0, totalItems - 1);
        if (focusedIndex >= currentItems.length) {
          focusedIndex = Math.max(0, currentItems.length - 1);
        }
        renderComments();
        updateSelectedCount();
        loadOverview();
        showToast(`已删除评论 rpid=${rpid}`);
      }
    }

    async function batchUpdateSelected(label) {
      if (selectedRpids.size === 0) {
        alert('请先勾选需要操作的评论');
        return;
      }
      const rpids = [...selectedRpids].map(Number);
      const res = await fetch('/api/comments/batch-update', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ rpids, label, reviewed: 1 })
      });
      const data = await res.json();
      showToast(`已批量更新 ${data.updated} 条评论为 label=${label}`);
      selectedRpids.clear();
      document.getElementById('select-all-cb').checked = false;
      updateSelectedCount();
      loadComments();
      loadOverview();
    }

    async function batchDeleteSelected() {
      if (selectedRpids.size === 0) {
        alert('请先勾选需要删除的评论');
        return;
      }
      if (!confirm(`确定删除已勾选的 ${selectedRpids.size} 条评论吗？`)) return;
      const rpids = [...selectedRpids].map(Number);
      const res = await fetch('/api/comments/delete', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ rpids })
      });
      const data = await res.json();
      showToast(`已删除 ${data.deleted} 条评论`);
      selectedRpids.clear();
      document.getElementById('select-all-cb').checked = false;
      updateSelectedCount();
      loadComments();
      loadOverview();
    }

    async function deleteCurrentVideoComments() {
      const bvid = document.getElementById('filter-bvid').value;
      if (!bvid || bvid === 'all') {
        alert('请先在左上角选择一个具体的视频 BV 号');
        return;
      }
      if (!confirm(`确定删除视频 ${bvid} 及其全部评论吗？`)) return;
      const res = await fetch('/api/comments/delete', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ bvid, delete_video_record: true })
      });
      const data = await res.json();
      showToast(`已删除视频 ${bvid} 及 ${data.deleted} 条评论`);
      document.getElementById('filter-bvid').value = 'all';
      await loadOverview();
      resetPageAndLoad();
    }

    async function openDedupScanner() {
      const panel = document.getElementById('dedup-panel');
      panel.style.display = 'block';
      document.getElementById('dedup-summary').textContent = '正在扫描...';
      document.getElementById('dedup-details').innerHTML = '';

      const bvid = document.getElementById('filter-bvid').value;
      const res = await fetch('/api/scan-duplicates?bvid=' + encodeURIComponent(bvid));
      const d = await res.json();

      document.getElementById('dedup-summary').innerHTML =
        `共扫描 <b>${d.total_scanned}</b> 条 | ` +
        `重复评论: <b style="color:#fca5a5">${d.duplicate_count}</b> 条 | ` +
        `单条刷屏: <b style="color:#fca5a5">${d.repetitive_spam_count}</b> 条 | ` +
        `@机器人误判: <b style="color:#fcd34d">${d.summon_fp_count}</b> 条 | ` +
        `过短评论: <b>${d.too_short_count}</b> 条`;

      const dupHtml = d.duplicate_groups.map(g =>
        `<div class="dedup-item">[重复 ${g.duplicate_count} 条 | ${g.bvid}] ${escapeHtml(g.sample_text.slice(0, 55))}</div>`
      ).join('') || '<div style="color:var(--muted)">无重复评论</div>';

      const spamHtml = d.repetitive_spam_samples.map(s =>
        `<div class="dedup-item">[${escapeHtml(s.uname)}] ${escapeHtml(s.raw_content)}</div>`
      ).join('') || '<div style="color:var(--muted)">无刷屏评论</div>';

      const summonHtml = d.summon_fp_samples.map(s =>
        `<div class="dedup-item">[${escapeHtml(s.uname)} | 原label=${s.old_label}] ${escapeHtml(s.raw_content)}</div>`
      ).join('') || '<div style="color:var(--muted)">无误判记录</div>';

      document.getElementById('dedup-details').innerHTML = `
        <div class="dedup-box"><h4>重复评论组 (保留 1 条，其余 ${d.duplicate_count} 条)</h4>${dupHtml}</div>
        <div class="dedup-box"><h4>单条重复刷屏 (${d.repetitive_spam_count} 条)</h4>${spamHtml}</div>
        <div class="dedup-box"><h4>@机器人指令误判 (${d.summon_fp_count} 条)</h4>${summonHtml}</div>
      `;
    }

    async function executeCleanup() {
      const bvid = document.getElementById('filter-bvid').value;
      const res = await fetch('/api/execute-cleanup', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          delete_duplicates: true,
          delete_spam: true,
          delete_too_short: true,
          fix_summon_fp: 'delete',
          bvid
        })
      });
      const data = await res.json();
      const r = data.result;
      showToast(`清理完成：删除 ${r.deleted_total} 条，重新清洗 ${r.recleaned_comments} 条`);
      await openDedupScanner();
      await loadOverview();
      await loadComments();
    }

    function changePage(delta) {
      const maxPage = Math.max(1, Math.ceil(totalItems / pageSize));
      const next = currentPage + delta;
      if (next >= 1 && next <= maxPage) {
        currentPage = next;
        loadComments();
        window.scrollTo({ top: 0, behavior: 'smooth' });
      }
    }

    // Keyboard shortcuts
    document.addEventListener('keydown', (e) => {
      if (['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement.tagName)) return;
      if (currentItems.length === 0 || focusedIndex < 0) return;
      const cur = currentItems[focusedIndex];
      if (!cur) return;

      if (e.key === 'ArrowDown' || e.key === 'j') {
        e.preventDefault();
        if (focusedIndex < currentItems.length - 1) {
          focusRow(focusedIndex + 1);
          document.getElementById('row-' + currentItems[focusedIndex].rpid)?.scrollIntoView({ block: 'nearest' });
        }
      } else if (e.key === 'ArrowUp' || e.key === 'k') {
        e.preventDefault();
        if (focusedIndex > 0) {
          focusRow(focusedIndex - 1);
          document.getElementById('row-' + currentItems[focusedIndex].rpid)?.scrollIntoView({ block: 'nearest' });
        }
      } else if (e.key === '1') {
        e.preventDefault();
        setLabel(cur.rpid, 1, true);
      } else if (e.key === '0') {
        e.preventDefault();
        setLabel(cur.rpid, 0, true);
      } else if (e.key === 'g' || e.key === 'G') {
        e.preventDefault();
        setLabel(cur.rpid, -1, true);
      } else if (e.key === 'Enter' || e.key === 'y') {
        e.preventDefault();
        setLabel(cur.rpid, cur.label, true);
      } else if (e.key === 'x' || e.key === 'Delete') {
        e.preventDefault();
        deleteSingle(cur.rpid, true);
      }
    });

    loadOverview().then(() => loadComments());
  </script>
</body>
</html>
"""
