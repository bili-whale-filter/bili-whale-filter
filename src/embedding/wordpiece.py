"""Pure-Python / NumPy WordPiece tokenizer matching HuggingFace BertNormalizer + WordPiece."""

from __future__ import annotations

import unicodedata

import numpy as np


def _is_whitespace(ch: str) -> bool:
    if ch in (" ", "\t", "\n", "\r"):
        return True
    return unicodedata.category(ch) == "Zs"


def _is_control(ch: str) -> bool:
    if ch in ("\t", "\n", "\r"):
        return False
    cat = unicodedata.category(ch)
    return cat.startswith("C")


def _is_punctuation(cp: int) -> bool:
    if (
        (33 <= cp <= 47)
        or (58 <= cp <= 64)
        or (91 <= cp <= 96)
        or (123 <= cp <= 126)
    ):
        return True
    cat = unicodedata.category(chr(cp))
    return cat.startswith("P")


def _is_chinese_char(cp: int) -> bool:
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0x20000 <= cp <= 0x2A6DF)
        or (0x2A700 <= cp <= 0x2B73F)
        or (0x2B740 <= cp <= 0x2B81F)
        or (0x2B820 <= cp <= 0x2CEAF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x2F800 <= cp <= 0x2FA1F)
    )


def _clean_and_pad_text(text: str) -> str:
    out: list[str] = []
    for ch in text:
        cp = ord(ch)
        if cp == 0 or cp == 0xFFFD or _is_control(ch):
            continue
        if _is_whitespace(ch):
            out.append(" ")
        elif _is_chinese_char(cp):
            out.extend((" ", ch, " "))
        else:
            out.append(ch)
    return "".join(out)


def _split_punctuation(token: str) -> list[str]:
    result: list[str] = []
    buf: list[str] = []
    for ch in token:
        if _is_punctuation(ord(ch)):
            if buf:
                result.append("".join(buf))
                buf = []
            result.append(ch)
        else:
            buf.append(ch)
    if buf:
        result.append("".join(buf))
    return result


def wordpiece_tokenize(
    text: str,
    vocab: dict[str, int],
    unk_id: int = 100,
    max_chars_per_word: int = 100,
) -> list[int]:
    """Deterministic BERT WordPiece tokenizer without [CLS]/[SEP], aligned 1:1 with JS."""
    if not text:
        return []
    normalized = _clean_and_pad_text(text).lower()
    basic_tokens: list[str] = []
    for raw_tok in normalized.split():
        basic_tokens.extend(_split_punctuation(raw_tok))

    ids: list[int] = []
    for tok in basic_tokens:
        if len(tok) > max_chars_per_word:
            ids.append(unk_id)
            continue
        start = 0
        sub_tokens: list[int] = []
        is_bad = False
        while start < len(tok):
            end = len(tok)
            found_id: int | None = None
            while start < end:
                sub = tok[start:end]
                if start > 0:
                    sub = "##" + sub
                if sub in vocab:
                    found_id = vocab[sub]
                    break
                end -= 1
            if found_id is None:
                is_bad = True
                break
            sub_tokens.append(found_id)
            start = end
        ids.extend([unk_id] if is_bad else sub_tokens)
    return ids


def encode_with_wordpiece_f32(
    texts: list[str],
    emb_f32: np.ndarray,
    vocab: dict[str, int],
    unk_id: int = 100,
) -> np.ndarray:
    """Encode texts using WordPiece mean-pooling + L2 normalization over F32 embeddings."""
    dim = int(emb_f32.shape[1]) if emb_f32.ndim == 2 else 256
    if not texts:
        return np.zeros((0, dim), dtype=np.float32)
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for idx, text in enumerate(texts):
        ids = wordpiece_tokenize(text, vocab, unk_id=unk_id)
        if not ids:
            continue
        vec = emb_f32[ids].mean(axis=0, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            out[idx] = vec / norm
    return out
