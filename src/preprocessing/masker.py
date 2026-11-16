"""Structural POS masker (`[N]` skeleton extraction) using jieba.posseg."""

from __future__ import annotations

import logging
import re
import warnings
from typing import Any

warnings.filterwarnings("ignore", message=".*pkg_resources is deprecated.*", category=UserWarning)

import jieba  # noqa: E402
import jieba.posseg as pseg  # noqa: E402

jieba.setLogLevel(logging.WARNING)


class StructuralMasker:
    """Convert cleaned comment text into a topic-agnostic syntactic skeleton."""

    RE_CONSECUTIVE_MASKS = re.compile(r"(?:\[N\]\s*){2,}")
    RE_ASCII_ALNUM = re.compile(r"^[A-Za-z0-9]+$")
    RE_HAS_ALPHA = re.compile(r"[A-Za-z]")

    def __init__(self, rules_cfg: dict[str, Any] | None = None) -> None:
        mask_cfg = (rules_cfg or {}).get("structural_masking", {})
        self.mask_pos_tags: set[str] = set(
            mask_cfg.get(
                "mask_pos_tags",
                ["n", "nr", "ns", "nt", "nz", "nw", "eng"],
            )
        )
        self.keep_words_whitelist: set[str] = set(
            mask_cfg.get(
                "keep_words_whitelist",
                [
                    "问题",
                    "角度",
                    "方面",
                    "核心",
                    "逻辑",
                    "本质",
                    "细节",
                    "观点",
                    "节奏",
                    "干货",
                    "内容",
                    "视频",
                    "感觉",
                    "意思",
                    "大家",
                    "个人",
                    "时候",
                    "地方",
                    "部分",
                    "整体",
                    "最后",
                    "总结",
                    "分析",
                    "看法",
                    "水准",
                    "质量",
                    "深度",
                    "宝宝",
                    "妈妈",
                    "爸爸",
                    "主人",
                    "人类",
                    "网友",
                    "观众",
                    "弹幕",
                    "评论",
                    "评论区",
                    "剧情",
                    "故事",
                    "开头",
                    "结局",
                    "世界",
                ],
            )
        )

    def extract_title_words(self, title: str) -> set[str]:
        """Extract content words from video title using deterministic jieba (HMM=False) for topic masking."""
        if not title:
            return set()
        words: set[str] = set()
        for word, flag in pseg.cut(title, HMM=False):
            t = word.strip()
            if (
                len(t) >= 2
                and not self.RE_ASCII_ALNUM.match(t)
                and t not in self.keep_words_whitelist
            ):
                if flag.startswith("n") or flag in ("vn", "v", "nz", "eng"):
                    words.add(t)
        return words

    def mask_deterministic(self, clean_text: str, title_words: set[str] | None = None) -> str:
        """Topic-agnostic skeleton masking using jieba (HMM=False), 1:1 aligned with jieba-wasm."""
        if not clean_text:
            return ""
        twords = title_words or set()
        tokens: list[str] = []
        for word, flag in pseg.cut(clean_text, HMM=False):
            t = word.strip()
            if t in twords:
                tokens.append("[N]")
            elif self.RE_ASCII_ALNUM.match(t):
                if (
                    self.RE_HAS_ALPHA.search(t)
                    and len(t) >= 2
                    and t.lower() not in self.keep_words_whitelist
                ):
                    tokens.append("[N]")
                else:
                    tokens.append(word)
            elif (
                len(t) >= 2
                and t not in self.keep_words_whitelist
                and (self._should_mask(t, flag) or flag in ("vn", "s", "t"))
            ):
                tokens.append("[N]")
            else:
                tokens.append(word)
        masked = "".join(tokens)
        return self.RE_CONSECUTIVE_MASKS.sub("[N]", masked)

    def mask(self, clean_text: str) -> str:
        """Replace topic-specific nouns with `[N]` and collapse consecutive `[N]`."""
        if not clean_text:
            return ""

        tokens: list[str] = []
        for word, flag in pseg.cut(clean_text):
            if word in self.keep_words_whitelist:
                tokens.append(word)
            elif self._should_mask(word, flag):
                tokens.append("[N]")
            else:
                tokens.append(word)

        masked = "".join(tokens)
        masked = self.RE_CONSECUTIVE_MASKS.sub("[N]", masked)
        return masked

    def _should_mask(self, word: str, pos_flag: str) -> bool:
        word_stripped = word.strip()
        if not word_stripped:
            return False
        if pos_flag in self.mask_pos_tags:
            return True
        if pos_flag.startswith(("nr", "ns", "nt", "nz", "nw")):
            return True
        return False
