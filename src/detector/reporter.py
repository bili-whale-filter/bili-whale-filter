"""Export evaluation reports (Markdown) and full prediction tables (Excel-friendly CSV)."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Any

from .evaluator import CVPredictionItem, EvalMetrics
from .knn_scorer import ScoreBreakdown


def _safe_write_csv(
    target_path: Path,
    fieldnames: list[str],
    rows: list[dict[str, Any]],
) -> Path:
    """Write UTF-8-SIG CSV for Excel compatibility; fallback to `*_new.csv` if locked by Excel."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    actual_path = target_path
    try:
        f = actual_path.open("w", encoding="utf-8-sig", newline="")
    except PermissionError:
        actual_path = target_path.with_name(f"{target_path.stem}_new{target_path.suffix}")
        f = actual_path.open("w", encoding="utf-8-sig", newline="")

    with f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return actual_path


def export_cv_predictions_csv(
    predictions: list[CVPredictionItem],
    output_path: Path,
) -> Path:
    """Export all Leave-One-Out Cross-Validation predictions with sub-scores to CSV."""
    fieldnames = [
        "rpid",
        "bvid",
        "uname",
        "true_label",
        "pred_label",
        "error_type",
        "final_score",
        "delta_struct",
        "delta_content",
        "s_rhetoric",
        "s_meta",
        "s_sub_global",
        "s_punct",
        "clean_content",
        "masked_content",
    ]
    # Put FP and FN errors at the top, then sort by final_score descending
    sorted_preds = sorted(
        predictions,
        key=lambda x: (0 if x.error_type != "OK" else 1, -x.final_score),
    )
    rows: list[dict[str, Any]] = []
    for p in sorted_preds:
        rows.append(
            {
                "rpid": p.rpid,
                "bvid": p.bvid,
                "uname": p.uname,
                "true_label": p.true_label,
                "pred_label": p.pred_label,
                "error_type": p.error_type,
                "final_score": f"{p.final_score:.4f}",
                "delta_struct": f"{p.delta_struct:.4f}",
                "delta_content": f"{p.delta_content:.4f}",
                "s_rhetoric": f"{p.s_rhetoric:.4f}",
                "s_meta": f"{p.s_meta:.4f}",
                "s_sub_global": f"{p.s_sub_global:.4f}",
                "s_punct": f"{p.s_punct:.4f}",
                "clean_content": p.clean_content,
                "masked_content": p.masked_content,
            }
        )
    return _safe_write_csv(output_path, fieldnames, rows)


def export_gray_predictions_csv(
    gray_items: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Export all gray-zone comment predictions sorted by AI score descending."""
    fieldnames = [
        "rank",
        "rpid",
        "bvid",
        "video_title",
        "uname",
        "user_level",
        "like_count",
        "db_label",
        "db_label_source",
        "channel_a_label",
        "channel_a_rule",
        "combined_verdict",
        "verdict",
        "final_score",
        "threshold",
        "strict_threshold",
        "delta_style",
        "delta_content",
        "sim_pos",
        "sim_neg",
        "s_rhetoric",
        "s_meta",
        "s_sub_global",
        "s_spread",
        "s_punct",
        "clean_content",
        "masked_content",
        "raw_content",
    ]
    sorted_items = sorted(gray_items, key=lambda x: x["breakdown"].final_score, reverse=True)
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(sorted_items, start=1):
        bd: ScoreBreakdown = item["breakdown"]
        if bd.is_strict_ai:
            verdict = "高置信 AI (Strict)"
        elif bd.is_ai:
            verdict = "疑似 AI (Standard)"
        else:
            verdict = "人类评论"
        ch_a_label = item.get("channel_a_label", "")
        combined_verdict = item.get("combined_verdict")
        if not combined_verdict:
            if ch_a_label == 1 or str(ch_a_label) == "1":
                combined_verdict = "规则命中 AI"
            else:
                combined_verdict = verdict
        rows.append(
            {
                "rank": idx,
                "rpid": item["rpid"],
                "bvid": item["bvid"],
                "video_title": item.get("video_title", ""),
                "uname": item["uname"],
                "user_level": item.get("user_level", 0),
                "like_count": item.get("like_count", 0),
                "db_label": item.get("db_label", ""),
                "db_label_source": item.get("db_label_source", ""),
                "channel_a_label": ch_a_label,
                "channel_a_rule": item.get("channel_a_rule", ""),
                "combined_verdict": combined_verdict,
                "verdict": verdict,
                "final_score": f"{bd.final_score:.4f}",
                "threshold": f"{bd.threshold:.4f}",
                "strict_threshold": f"{bd.strict_threshold:.4f}",
                "delta_style": f"{bd.delta_style:.4f}",
                "delta_content": f"{bd.delta_content:.4f}",
                "sim_pos": f"{bd.sim_pos:.4f}",
                "sim_neg": f"{bd.sim_neg:.4f}",
                "s_rhetoric": f"{bd.s_rhetoric:.4f}",
                "s_meta": f"{bd.s_meta:.4f}",
                "s_sub_global": f"{bd.s_sub_global:.4f}",
                "s_spread": f"{bd.s_spread:.4f}",
                "s_punct": f"{bd.s_punct:.4f}",
                "clean_content": item["clean_content"],
                "masked_content": item["masked_content"],
                "raw_content": item.get("raw_content", item["clean_content"]),
            }
        )
    return _safe_write_csv(output_path, fieldnames, rows)


def export_evaluation_markdown(
    metrics_list: list[EvalMetrics],
    cv_predictions: list[CVPredictionItem],
    gray_items: list[dict[str, Any]],
    calibration: dict[str, Any],
    pool_stats: dict[str, int],
    output_path: Path,
    top_gray_n: int = 50,
) -> Path:
    """Generate a comprehensive Markdown evaluation & error analysis report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    fp_items = [p for p in cv_predictions if "FP" in p.error_type]
    fn_items = [p for p in cv_predictions if "FN" in p.error_type]
    fp_items.sort(key=lambda x: x.final_score, reverse=True)
    fn_items.sort(key=lambda x: x.final_score)

    sorted_gray = sorted(gray_items, key=lambda x: x["breakdown"].final_score, reverse=True)
    strict_ai_gray = [x for x in sorted_gray if x["breakdown"].is_strict_ai]
    std_ai_gray = [x for x in sorted_gray if x["breakdown"].is_ai]

    lines: list[str] = [
        "# Bilibili AI 评论识别 — 评估与误差报告",
        "",
        f"- **生成时间**: `{now_str}`",
        f"- **AI 样本池**: `{pool_stats.get('pos_size', 0)}` 条",
        f"- **人类样本池**: `{pool_stats.get('neg_size', 0)}` 条",
        f"- **未标注评论 (`label=-1`)**: `{len(gray_items)}` 条（高置信 AI `{len(strict_ai_gray)}` 条，标准阈值命中 `{len(std_ai_gray)}` 条）",
        "",
        "---",
        "",
        "## 一、留一法交叉验证 (LOO-CV) 与四阶段消融实验",
        "",
        "| 实验阶段 | Accuracy | Precision | Recall | F1-Score | ROC-AUC | 误判率 (FPR) | TP / FP / TN / FN | 最优阈值 τ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for m in metrics_list:
        lines.append(
            f"| **{m.name}** | {m.accuracy:.2%} | {m.precision:.2%} | {m.recall:.2%} | "
            f"**{m.f1:.4f}** | **{m.roc_auc:.4f}** | {m.fpr:.2%} ({m.fp}/{m.fp + m.tn}) | "
            f"{m.tp} / {m.fp} / {m.tn} / {m.fn} | `{m.best_threshold:.4f}` |"
        )

    weights = calibration.get("weights", {})
    threshold = float(calibration.get("threshold", 0.0))
    strict_threshold = float(calibration.get("strict_threshold", threshold + 0.18))

    lines.extend(
        [
            "",
            "### 校准参数与判定阈值",
            "",
            f"- **标准阈值 (`threshold`)**: `{threshold:.4f}`",
            f"- **离线 k-NN 严格阈值 (`strict_threshold`, 目标 FPR <= 2.5%)**: `{strict_threshold:.4f}`",
            "- **特征融合权重 (Z-Score 标准化)**:",
            f"  - 句式结构对比 (`w_style`): `{weights.get('w_style', 1.0):.2f}`",
            f"  - 原文语义对比 (`w_content`): `{weights.get('w_content', 0.45):.2f}`",
            f"  - AI 修辞特征 (`w_rhetoric`): `{weights.get('w_rhetoric', 0.25):.2f}`",
            f"  - 视频标题/简介相关度 (`w_meta`): `{weights.get('w_meta', 0.0):.2f}`",
            f"  - 字幕全局/分段相关度 (`w_sub_global` / `w_sub_chunk`): `{weights.get('w_sub_global', 0.0):.2f}` / `{weights.get('w_sub_chunk', 0.0):.2f}`",
            f"  - 字数与标点规范度 (`w_punct`): `{weights.get('w_punct', 0.0):.2f}`",
            "",
            "---",
            "",
            "## 二、交叉验证误判分析 (FP / FN)",
            "",
            "> 提示：如发现误判 (FP) 实际为 AI 评论，或漏判 (FN) 实际为人类评论，可在网页复核台 (`python -m src.cli web-review`) 按 `rpid` 搜索并修正标签。",
            "",
            f"### 2.1 误判人类评论 (False Positives, {len(fp_items)} 条)",
            "",
        ]
    )

    if not fp_items:
        lines.append("_无误判样本 (FPR = 0.00%)_")
    else:
        lines.extend(
            [
                "| rpid | 视频 BV | 昵称 | 综合得分 | Δ_struct | Δ_content | 修辞分 | 清洗后评论内容 |",
                "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
        for p in fp_items:
            text_clean = p.clean_content.replace("|", "｜").replace("\n", " ")
            lines.append(
                f"| `{p.rpid}` | `{p.bvid}` | {p.uname} | `{p.final_score:.4f}` | "
                f"`{p.delta_struct:+.4f}` | `{p.delta_content:+.4f}` | `{p.s_rhetoric:.2f}` | {text_clean} |"
            )

    lines.extend(
        [
            "",
            f"### 2.2 漏判 AI 评论 (False Negatives, {len(fn_items)} 条)",
            "",
        ]
    )

    if not fn_items:
        lines.append("_无漏判样本 (Recall = 100.00%)_")
    else:
        lines.extend(
            [
                "| rpid | 视频 BV | 昵称 | 综合得分 | Δ_struct | Δ_content | 修辞分 | 清洗后评论内容 |",
                "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
        for p in fn_items:
            text_clean = p.clean_content.replace("|", "｜").replace("\n", " ")
            lines.append(
                f"| `{p.rpid}` | `{p.bvid}` | {p.uname} | `{p.final_score:.4f}` | "
                f"`{p.delta_struct:+.4f}` | `{p.delta_content:+.4f}` | `{p.s_rhetoric:.2f}` | {text_clean} |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            f"## 三、未标注评论 (`label=-1`) 向量判别排名 (Top {min(top_gray_n, len(sorted_gray))})",
            "",
            "| 排名 | 判定结果 | rpid | 视频 BV | 昵称 (等级) | 综合得分 | Δ_style | Δ_content | 修辞分 | 评论内容 |",
            "| :---: | :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
        ]
    )

    for idx, item in enumerate(sorted_gray[:top_gray_n], start=1):
        bd: ScoreBreakdown = item["breakdown"]
        if bd.is_strict_ai:
            tag = "**高置信 AI**"
        elif bd.is_ai:
            tag = "疑似 AI"
        else:
            tag = "人类"
        text_clean = item["clean_content"].replace("|", "｜").replace("\n", " ")
        lines.append(
            f"| {idx} | {tag} | `{item['rpid']}` | `{item['bvid']}` | "
            f"{item['uname']} (LV{item.get('user_level', 0)}) | **`{bd.final_score:.4f}`** | "
            f"`{bd.delta_style:+.4f}` | `{bd.delta_content:+.4f}` | `{bd.s_rhetoric:.2f}` | {text_clean} |"
        )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path
