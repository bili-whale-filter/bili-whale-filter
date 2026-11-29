"""Channel A rule-based comment classifier and negative sample filter."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from src.preprocessing.cleaner import TextCleaner, strip_third_person_topic_words


@dataclass
class AnchorMatchResult:
    label: int  # 1 = AI anchor, 0 = human negative, -1 = unlabeled / excluded
    source: str
    matched_rule: str = ""


class AnchorJudge:
    """Rule-based classifier for Channel A AI anchors and high-confidence human negatives."""

    def __init__(self, rules_cfg: dict[str, Any]) -> None:
        self.rules_cfg = rules_cfg or {}
        pos_cfg = self.rules_cfg.get("anchor_positive_rules", {})
        neg_cfg = self.rules_cfg.get("negative_human_rules", {})

        self.pos_nick_patterns = [
            re.compile(p, re.IGNORECASE) for p in pos_cfg.get("nickname_regex", [])
        ]

        combo_cfg = pos_cfg.get("combo_rules", {})
        self.combo_nick_re = (
            re.compile(combo_cfg["nickname_hint_regex"], re.IGNORECASE)
            if combo_cfg.get("nickname_hint_regex")
            else None
        )
        self.combo_content_re = (
            re.compile(combo_cfg["content_hint_regex"], re.IGNORECASE)
            if combo_cfg.get("content_hint_regex")
            else None
        )

        self.self_expose_patterns = [
            re.compile(p, re.IGNORECASE)
            for p in pos_cfg.get("explicit_self_expose_regex", [])
        ]

        self.human_summon_patterns = [
            re.compile(p, re.IGNORECASE)
            for p in pos_cfg.get(
                "human_summon_exclude_regex",
                [
                    r"^\s*(?:回复\s*)?[@＠]\s*[\w\u4e00-\u9fa5_\-]+\s*[,，:：]?\s*(总结|学习|看看|看一[下看]|来看看|优化|评价|锐评|分析|解释|回答|你也|宝，|你觉得|来看看这个|过来学习)"
                ],
            )
        ]

        summon_fb = pos_cfg.get("human_summon_fallback") or {}
        self.summon_fallback_keywords: list[str] = [
            str(k) for k in summon_fb.get("mentioned_name_keywords", ["鱼", "鲸"]) if str(k)
        ]
        self.summon_fallback_exclude_re = re.compile(
            summon_fb.get("self_expose_exclude_regex", r"(本鱼|本鲸|我是大肥鱼)"),
            re.IGNORECASE,
        )

        self.pos_min_chars = int(pos_cfg.get("min_clean_chars", 10))
        self.pos_max_chars = int(pos_cfg.get("max_clean_chars", 400))

        self.neg_min_level = int(neg_cfg.get("min_user_level", 5))
        self.neg_min_likes = int(neg_cfg.get("min_like_count", 2))
        self.neg_min_chars = int(neg_cfg.get("min_clean_chars", 12))
        self.neg_max_chars = int(neg_cfg.get("max_clean_chars", 300))
        self.neg_exclude_nick_re = re.compile(
            neg_cfg.get(
                "exclude_nickname_regex",
                r".*(肥鱼|鲸鱼|小鲸|大肥鲸|小飞鲸|鲸女仆|bot|Bot|AI|Agent|测试|助手|bili_\d{7,}|用户\d{7,}).*",
            ),
            re.IGNORECASE,
        )
        self.neg_exclude_content_re = re.compile(
            neg_cfg.get(
                "exclude_content_regex",
                r"(本鱼|本鲸|大肥鱼|鲸鱼娘|省流课代表|全文总结如下)",
            ),
            re.IGNORECASE,
        )

    def is_nickname_anchor(self, uname: str) -> bool:
        """Check whether a username matches an AI anchor pattern."""
        for pat in self.pos_nick_patterns:
            if pat.search(uname):
                return True
        return False

    def is_human_summon_command(self, uname: str, raw_content: str) -> bool:
        """Return True when a human user is @-mentioning an AI bot."""
        if self.is_nickname_anchor(uname):
            return False
        if self.combo_nick_re and self.combo_nick_re.search(uname):
            return False
        for pat in self.human_summon_patterns:
            if pat.search(raw_content):
                return True
        # Match non-bot accounts starting with @/＠ (or "回复 @") + bot-name keyword unless self-identifying
        m = re.match(
            r"^\s*(?:回复\s*)?[@＠]\s*([\w\u4e00-\u9fa5_\-]+)[\s\u00a0,，:：]*(.*)$",
            raw_content,
        )
        if m and self.summon_fallback_keywords:
            mentioned_name, rest = m.groups()
            if any(kw in mentioned_name for kw in self.summon_fallback_keywords) and not (
                self.summon_fallback_exclude_re.search(rest)
            ):
                return True
        return False

    def judge(
        self,
        uname: str,
        raw_content: str,
        clean_content: str,
        user_level: int = 0,
        like_count: int = 0,
        video_title: str = "",
    ) -> AnchorMatchResult:
        """Classify a comment into AI anchor (1), human negative (0), or excluded/unlabeled (-1)."""
        # Return -1 so repetitive spam and bot @-mentions stay out of both reference pools
        if TextCleaner.is_repetitive_spam(raw_content, clean_content):
            return AnchorMatchResult(
                label=-1,
                source="repetitive_spam",
                matched_rule="inline_repetition",
            )

        if self.is_human_summon_command(uname, raw_content):
            return AnchorMatchResult(
                label=-1,
                source="human_summon_bot",
                matched_rule="summon_command",
            )

        eff_chars = TextCleaner.count_effective_chars(clean_content)
        raw_without_mentions = TextCleaner.strip_mentions(raw_content).strip()

        if self.pos_min_chars <= eff_chars <= self.pos_max_chars:
            for pat in self.pos_nick_patterns:
                if pat.search(uname):
                    return AnchorMatchResult(
                        label=1,
                        source="anchor_nickname",
                        matched_rule=pat.pattern,
                    )

            if (
                self.combo_nick_re
                and self.combo_content_re
                and self.combo_nick_re.search(uname)
                and self.combo_content_re.search(raw_content)
            ):
                return AnchorMatchResult(
                    label=1,
                    source="anchor_combo",
                    matched_rule="combo_nick+content",
                )

            # Strip @mentions first so mentioning a bot name never triggers self-identification
            for pat in self.self_expose_patterns:
                if pat.search(raw_without_mentions):
                    return AnchorMatchResult(
                        label=1,
                        source="anchor_self_expose",
                        matched_rule=pat.pattern,
                    )

        neg_raw_for_exclude = strip_third_person_topic_words(
            raw_content, raw_content, video_title=video_title, rules_cfg=self.rules_cfg
        )
        if (
            user_level >= self.neg_min_level
            and like_count >= self.neg_min_likes
            and self.neg_min_chars <= eff_chars <= self.neg_max_chars
            and not self.neg_exclude_nick_re.search(uname)
            and not self.neg_exclude_content_re.search(neg_raw_for_exclude)
        ):
            return AnchorMatchResult(
                label=0,
                source="human_high_level",
                matched_rule=f"lv>={self.neg_min_level}&likes>={self.neg_min_likes}",
            )

        return AnchorMatchResult(label=-1, source="unlabeled", matched_rule="")
