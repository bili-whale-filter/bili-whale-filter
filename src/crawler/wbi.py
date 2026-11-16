"""Bilibili Web API WBI dynamic signature (`w_rid` and `wts`) implementation."""

from __future__ import annotations

import hashlib
import time
import urllib.parse
from functools import reduce
from typing import Any

MIXIN_KEY_ENC_TAB = [
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35,
    27, 43, 5, 49, 33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13,
    37, 48, 7, 16, 24, 55, 40, 61, 26, 17, 0, 1, 60, 51, 30, 4,
    22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11, 36, 20, 34, 44, 52,
]


class WbiSigner:
    """Computes Bilibili WBI `w_rid` and `wts` query parameters."""

    # Fallback keys in case nav endpoint hasn't been called yet
    DEFAULT_IMG_KEY = "7cd084941338484aae1ad9425b84077c"
    DEFAULT_SUB_KEY = "4932caff0ff746eab6f01bf08b70ac45"

    def __init__(self) -> None:
        self.img_key: str = self.DEFAULT_IMG_KEY
        self.sub_key: str = self.DEFAULT_SUB_KEY
        self.last_updated: float = 0.0

    def update_keys(self, img_url: str, sub_url: str) -> None:
        if img_url:
            self.img_key = img_url.rsplit("/", 1)[-1].split(".")[0]
        if sub_url:
            self.sub_key = sub_url.rsplit("/", 1)[-1].split(".")[0]
        self.last_updated = time.time()

    @property
    def mixin_key(self) -> str:
        raw_wbi_key = self.img_key + self.sub_key
        return reduce(lambda s, i: s + raw_wbi_key[i], MIXIN_KEY_ENC_TAB, "")[:32]

    def sign_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """Return a new parameter dict augmented with `w_rid` and `wts`."""
        signed = dict(params)
        wts = int(time.time())
        signed["wts"] = wts
        sorted_items = sorted(signed.items(), key=lambda item: item[0])
        # Strip "!'()*" from values as required by the Bilibili WBI spec
        filtered_params = {
            k: "".join(ch for ch in str(v) if ch not in "!'()*")
            for k, v in sorted_items
        }
        query = urllib.parse.urlencode(filtered_params)
        w_rid = hashlib.md5((query + self.mixin_key).encode("utf-8")).hexdigest()
        signed["w_rid"] = w_rid
        return signed
