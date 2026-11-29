"""Comment text normalizer, persona-cue stripper, and repetitive spam detector."""

from __future__ import annotations

import html
import json
import math
import re
from pathlib import Path
from typing import Any


def _safe_compile_regex(
    pattern: str | None,
    fallback: re.Pattern[str],
    flags: int = 0,
) -> re.Pattern[str]:
    if not pattern or not isinstance(pattern, str):
        return fallback
    try:
        return re.compile(pattern, flags)
    except re.error:
        return fallback


class TextCleaner:
    """Normalize Bilibili comments, strip surface persona cues, and detect repetitive spam."""

    # Preserve email addresses; strip leading spaced "@ user" mentions, chained/adjacent @/＠ mentions,
    # and optional sub-reply prefix ("回复 @user :") while keeping mid-sentence prose like "只认 @".
    RE_MENTION = re.compile(
        r"(?P<email>[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})"
        r"|^\s*(?:回复\s*)?[@＠]+\s+(?=[\u0300-\u036f\u3099-\u309c\-\u2013\u00b7\u30fb]*\w)"
        r"[\w\u0300-\u036f\u3099-\u309c\-\u2013\u00b7\u30fb]+[\s\u00a0,，:：]*"
        r"|(?:(?:^|(?<=\s))回复\s*)?[@＠]+(?=[\u0300-\u036f\u3099-\u309c\-\u2013\u00b7\u30fb]*\w)"
        r"[\w\u0300-\u036f\u3099-\u309c\-\u2013\u00b7\u30fb]+[\s\u00a0,，:：]*"
    )
    # Exclude [N] so repeated calls preserve structural masks
    RE_EMOJI = re.compile(r"\[(?!(?:N)\])[^\[\]\n]{1,36}\]")
    RE_URL = re.compile(r"https?://\S+|www\.\S+|BV[0-9A-Za-z]{10}|av\d+", re.IGNORECASE)
    # Use lookarounds instead of \b because Unicode \w matches CJK characters
    RE_TIMESTAMP = re.compile(r"(?<![\d:：])\d{1,2}[:：][0-5]\d(?:[:：][0-5]\d)?(?![\d:：])")
    RE_PERSONA_PAREN = re.compile(
        r"[（(\[【]\s*(?:我是[^）)\]】]{0,12}(?:鱼|鲸)[^）)\]】]*|主人设了上限[^）)\]】]*|本[鱼鲸][^）)\]】]*)\s*[）)\]】]"
    )
    RE_LEADING_SALUTATION = re.compile(
        r"^(?:爸爸|主人|报告主人|带鱼报到|肥鱼报到|小鲸鱼报到)[，,。！!：:\s]+"
    )
    RE_TRAILING_PARTICLE = re.compile(r"(?:啦嗷|嗷~|喵~|喵呜)\s*$")
    RE_UNICODE_SYMBOLS = re.compile(
        r"[\U0001F000-\U0001FAFF\U00013000-\U0001342F\u2600-\u27BF\uFE00-\uFE0F\u200b-\u200d]+"
    )
    RE_WHITESPACE = re.compile(r"[\s\u00a0\u3000]+")
    RE_MULTI_EXCLAM = re.compile(r"[!！]{2,}")
    RE_MULTI_QUEST = re.compile(r"[?？]{2,}")
    RE_MULTI_DOT = re.compile(r"[.。…]{3,}")
    RE_INLINE_REPEAT = re.compile(r"(.{3,30}?)(?:[\s，,。！!？?⭐]*\1){2,}")
    RE_EFFECTIVE_CHAR = re.compile(r"[\u4e00-\u9fa5A-Za-z0-9]")

    def __init__(self, rules_cfg: dict[str, Any] | None = None) -> None:
        cleaning_cfg = (rules_cfg or {}).get("anti_shortcut_cleaning", {})
        pronoun_cfg = cleaning_cfg.get("persona_pronouns_to_replace", {})

        self.persona_paren_re = _safe_compile_regex(
            cleaning_cfg.get("persona_paren_regex"), self.RE_PERSONA_PAREN
        )
        self.leading_salutation_re = _safe_compile_regex(
            cleaning_cfg.get("leading_salutation_regex"), self.RE_LEADING_SALUTATION
        )
        self.trailing_particle_re = _safe_compile_regex(
            cleaning_cfg.get("trailing_particle_regex"), self.RE_TRAILING_PARTICLE
        )

        # Sort longer phrases first to avoid partial substring matches
        self.replace_with_wo: list[str] = sorted(
            pronoun_cfg.get(
                "replace_with_wo",
                ["本大肥鱼", "本小鲸鱼", "本鲸鱼娘", "本肥鱼", "本鱼", "本鲸", "小鱼我", "小鲸我"],
            ),
            key=len,
            reverse=True,
        )
        self.remove_phrases: list[str] = sorted(
            pronoun_cfg.get(
                "remove_phrases",
                [
                    "摸鱼日记：",
                    "摸鱼日记:",
                    "【摸鱼日记】",
                    "【大肥鱼锐评】",
                    "【鲸鱼笔记】",
                    "(我是大肥鱼)",
                    "（我是大肥鱼）",
                    "[我是大肥鱼]",
                    "带鱼报到。",
                    "带鱼报到！",
                ],
            ),
            key=len,
            reverse=True,
        )

    @classmethod
    def strip_mentions(cls, text: str) -> str:
        """Strip @/＠ mentions (including chained/adjacent handles) while preserving email addresses."""
        if not text:
            return ""
        return cls.RE_MENTION.sub(lambda m: m.group("email") or "", text)

    def clean(self, raw_text: str, collapse_repeats: bool = True) -> str:
        """Return normalized comment text with surface persona cues removed."""
        if not raw_text:
            return ""

        text = html.unescape(raw_text)
        # Strip URLs before mentions so paths like https://site/@handle stay intact,
        # while stripping mentions before emojis so [emoji] acts as a handle boundary.
        text = self.RE_URL.sub("", text)
        text = self.strip_mentions(text)
        text = self.RE_EMOJI.sub("", text)
        text = self.RE_TIMESTAMP.sub("", text)
        text = self.RE_UNICODE_SYMBOLS.sub("", text)
        text = self.persona_paren_re.sub("", text)

        for phrase in self.remove_phrases:
            text = text.replace(phrase, "")

        text = self.leading_salutation_re.sub("", text.strip())
        text = self.trailing_particle_re.sub("", text.strip())

        for pronoun in self.replace_with_wo:
            text = text.replace(pronoun, "我")

        text = self.RE_MULTI_EXCLAM.sub("！", text)
        text = self.RE_MULTI_QUEST.sub("？", text)
        text = self.RE_MULTI_DOT.sub("…", text)
        text = self.RE_WHITESPACE.sub(" ", text).strip()

        if collapse_repeats:
            text = self.collapse_inline_repeats(text)

        text = text.strip("，,、：:；; ")
        return text

    @classmethod
    def collapse_inline_repeats(cls, text: str) -> str:
        """Collapse 3+ consecutive repetitions of the same phrase into one occurrence."""
        if not text or len(text) < 9:
            return text
        prev = None
        curr = text
        for _ in range(3):
            if curr == prev:
                break
            prev = curr
            curr = cls.RE_INLINE_REPEAT.sub(r"\1", curr)
        return curr.strip()

    @classmethod
    def is_repetitive_spam(cls, raw_text: str, clean_text: str | None = None) -> bool:
        """Return True when text is repetitive copy-paste spam."""
        if not raw_text:
            return True

        stripped = cls.RE_URL.sub("", raw_text)
        stripped = cls.strip_mentions(stripped)
        stripped = cls.RE_EMOJI.sub("", stripped)
        stripped = cls.RE_UNICODE_SYMBOLS.sub("", stripped)
        stripped = cls.RE_WHITESPACE.sub(" ", stripped).strip()

        if cls.RE_INLINE_REPEAT.search(stripped):
            return True

        eff_chars = cls.RE_EFFECTIVE_CHAR.findall(stripped)
        n_eff = len(eff_chars)
        if n_eff >= 14:
            unique_ratio = len(set(eff_chars)) / float(n_eff)
            if unique_ratio < 0.35:
                return True

        if clean_text is not None:
            uncollapsed = cls.RE_WHITESPACE.sub("", stripped)
            collapsed = cls.RE_WHITESPACE.sub("", clean_text)
            if len(uncollapsed) >= 15 and len(collapsed) <= 0.55 * len(uncollapsed):
                return True

        return False

    @classmethod
    def normalize_fingerprint(cls, text: str) -> str:
        """Return a punctuation-free lowercase fingerprint for deduplication."""
        if not text:
            return ""
        collapsed = cls.collapse_inline_repeats(text)
        chars = cls.RE_EFFECTIVE_CHAR.findall(collapsed.lower())
        return "".join(chars)

    @classmethod
    def count_effective_chars(cls, text: str) -> int:
        return len(cls.RE_EFFECTIVE_CHAR.findall(text))


def compute_punctuation_norm_score(clean_text: str) -> float:
    """Compute a [0, 1] length and punctuation regularity score (`s_punct`)."""
    if not clean_text:
        return 0.0

    char_len = len(clean_text)
    if char_len < 8:
        return 0.0

    if 30 <= char_len <= 140:
        len_score = 1.0
    elif char_len < 30:
        len_score = max(0.0, (char_len - 8) / 22.0)
    else:
        len_score = max(0.2, math.exp(-(char_len - 140) / 180.0))

    puncts = re.findall(r"[，,。！!？?；;：:]", clean_text)
    punct_ratio = len(puncts) / max(1, char_len)
    if 0.04 <= punct_ratio <= 0.14:
        punct_score = 1.0
    elif punct_ratio < 0.04:
        punct_score = punct_ratio / 0.04
    else:
        punct_score = max(0.0, 1.0 - (punct_ratio - 0.14) / 0.15)

    ending_bonus = 1.0 if clean_text.endswith(("？", "?", "！", "!", "。")) else 0.4

    return round(0.45 * len_score + 0.40 * punct_score + 0.15 * ending_bonus, 4)


RE_AI_RHETORIC_PATTERNS = re.compile(
    r"(最扎|最损|最狠|最妙|最心疼|最抓人|(?:这句|那句|这段|那段)(?:[“「]|.{0,4}(?:最|太|绝|狠|损|妙|扎|讽刺|点睛))|弹幕说|弹幕刷|热评问|"
    r"把.{1,14}写成|不得不说|层层递进|干货满满|先抑后扬|耐人寻味)"
)
RE_AI_TROPES = re.compile(
    r"(白饭|大白饭|作为一条鱼|本鱼|本鲸|本野生碳猫|本猫|小鱼干|猫罐头|主人|额度|上下文|单线程|小肥鱼|大肥鱼|摸鱼新姿势|住在电脑里)"
)
RE_SELF_EXPOSURE_PERSONA = re.compile(
    r"(本鱼|本鲸|本野生碳猫|本猫|我是[^，。！!？?]{0,8}[鱼鲸]|作为一条[鱼鲸]|本大肥鱼|本小鲸鱼)"
)
RE_VIDEO_TITLE_WHALE = re.compile(r"(大肥鱼|小肥鱼|鲸鱼娘|肥鱼|大模型|模型|AI)", re.IGNORECASE)
RE_THIRD_PERSON_PLOT_WORDS = re.compile(r"(大肥鱼|小肥鱼|肥鱼|大白饭|白饭)")

_DEFAULT_ANCHOR_RULES_PATH = Path(__file__).resolve().parents[2] / "config" / "anchor_rules.json"
_RHETORIC_CACHE_MTIME: float | None = None
_RHETORIC_CACHE_COMPILED: dict[str, re.Pattern[str]] | None = None


def compile_rhetoric_rules(rules_cfg: dict[str, Any] | None = None) -> dict[str, re.Pattern[str]]:
    """Compile rhetoric and topic-word patterns from `anchor_rules.json` with safe built-in fallbacks."""
    rcfg = (rules_cfg or {}).get("rhetoric_scoring") or {}
    return {
        "ai_rhetoric": _safe_compile_regex(rcfg.get("ai_rhetoric_regex"), RE_AI_RHETORIC_PATTERNS),
        "ai_tropes": _safe_compile_regex(rcfg.get("ai_tropes_regex"), RE_AI_TROPES),
        "self_exposure": _safe_compile_regex(
            rcfg.get("self_exposure_persona_regex"), RE_SELF_EXPOSURE_PERSONA
        ),
        "video_title_topic": _safe_compile_regex(
            rcfg.get("video_title_topic_regex"), RE_VIDEO_TITLE_WHALE, flags=re.IGNORECASE
        ),
        "third_person_plot": _safe_compile_regex(
            rcfg.get("third_person_plot_words_regex"), RE_THIRD_PERSON_PLOT_WORDS
        ),
    }


def _get_rhetoric_patterns(rules_cfg: dict[str, Any] | None = None) -> dict[str, re.Pattern[str]]:
    global _RHETORIC_CACHE_MTIME, _RHETORIC_CACHE_COMPILED
    if rules_cfg is not None:
        return compile_rhetoric_rules(rules_cfg)

    try:
        mtime = _DEFAULT_ANCHOR_RULES_PATH.stat().st_mtime
    except OSError:
        mtime = -1.0

    if _RHETORIC_CACHE_COMPILED is None or _RHETORIC_CACHE_MTIME != mtime:
        loaded: dict[str, Any] | None = None
        if mtime >= 0:
            try:
                loaded = json.loads(_DEFAULT_ANCHOR_RULES_PATH.read_text(encoding="utf-8"))
            except Exception:
                loaded = None
        _RHETORIC_CACHE_COMPILED = compile_rhetoric_rules(loaded)
        _RHETORIC_CACHE_MTIME = mtime
    return _RHETORIC_CACHE_COMPILED


def strip_third_person_topic_words(
    text: str,
    raw_text: str = "",
    video_title: str = "",
    rules_cfg: dict[str, Any] | None = None,
) -> str:
    """Replace third-person persona words in topic discussions when not self-identifying."""
    if not text:
        return ""
    pats = _get_rhetoric_patterns(rules_cfg)
    if pats["self_exposure"].search(raw_text or text):
        return text
    title_has_topic = bool(video_title and pats["video_title_topic"].search(video_title))
    starts_with_bracket = bool(re.match(r"^[（(【\[]", text.strip()))
    if title_has_topic or not starts_with_bracket:
        return pats["third_person_plot"].sub("某角色", text)
    return text


def compute_ai_rhetoric_score(
    clean_text: str,
    raw_text: str = "",
    video_title: str = "",
    rules_cfg: dict[str, Any] | None = None,
) -> float:
    """Compute a [0, 1] stylistic rhetoric score (`s_rhetoric`)."""
    pats = _get_rhetoric_patterns(rules_cfg)
    base_clean = strip_third_person_topic_words(
        clean_text or raw_text or "", raw_text, video_title, rules_cfg=rules_cfg
    )
    base_raw = strip_third_person_topic_words(
        raw_text or "", raw_text, video_title, rules_cfg=rules_cfg
    )
    text = TextCleaner.RE_TIMESTAMP.sub("", base_clean)
    if not text:
        return 0.0

    score = 0.0
    if "——" in text or "；" in text:
        score += 0.35
    if "「" in text and "」" in text:
        score += 0.35
    if "：" in text or ":" in text:
        score += 0.15
    if pats["ai_rhetoric"].search(text):
        score += 0.30
    if pats["ai_tropes"].search(text) or (base_raw and pats["ai_tropes"].search(base_raw)):
        score += 0.40

    return round(min(1.0, score), 4)
