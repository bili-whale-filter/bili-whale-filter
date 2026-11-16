"""Bilibili HTTP client supporting Popular/Ranking feeds, WBI comments, and CC/AI subtitles."""

from __future__ import annotations

import json
import logging
import random
import time
from typing import Any

import httpx

from src.crawler.wbi import WbiSigner

logger = logging.getLogger(__name__)


class BiliClient:
    """Synchronous HTTPX client with rate-limiting, WBI signing, and subtitle extraction."""

    NAV_URL = "https://api.bilibili.com/x/web-interface/nav"
    POPULAR_URL = "https://api.bilibili.com/x/web-interface/popular"
    RANKING_URL = "https://api.bilibili.com/x/web-interface/ranking/v2"
    VIEW_DETAIL_URL = "https://api.bilibili.com/x/web-interface/view/detail"
    PLAYER_WBI_URL = "https://api.bilibili.com/x/player/wbi/v2"
    REPLY_WBI_URL = "https://api.bilibili.com/x/v2/reply/wbi/main"

    def __init__(self, bili_cfg: dict[str, Any]) -> None:
        self.cfg = bili_cfg
        self.delay_min = float(bili_cfg.get("request_delay_min", 1.2))
        self.delay_max = float(bili_cfg.get("request_delay_max", 2.5))
        self.max_retries = int(bili_cfg.get("max_retries", 3))
        self.timeout = float(bili_cfg.get("timeout_seconds", 15.0))

        headers = {
            "User-Agent": bili_cfg.get(
                "user_agent",
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
            ),
            "Referer": "https://www.bilibili.com/",
            "Origin": "https://www.bilibili.com",
        }
        cookie_str = self._build_cookie_header(bili_cfg)
        if cookie_str:
            headers["Cookie"] = cookie_str

        self.client = httpx.Client(
            headers=headers,
            timeout=self.timeout,
            follow_redirects=True,
        )
        self.wbi = WbiSigner()
        self._last_req_ts: float = 0.0

    @staticmethod
    def _build_cookie_header(bili_cfg: dict[str, Any]) -> str:
        raw_cookie = (bili_cfg.get("cookie") or "").strip()
        if raw_cookie:
            return raw_cookie
        parts: list[str] = []
        if bili_cfg.get("sessdata"):
            parts.append(f"SESSDATA={bili_cfg['sessdata']}")
        if bili_cfg.get("bili_jct"):
            parts.append(f"bili_jct={bili_cfg['bili_jct']}")
        if bili_cfg.get("buvid3"):
            parts.append(f"buvid3={bili_cfg['buvid3']}")
        return "; ".join(parts)

    def _throttle(self) -> None:
        elapsed = time.time() - self._last_req_ts
        target_wait = random.uniform(self.delay_min, self.delay_max)
        if elapsed < target_wait:
            time.sleep(target_wait - elapsed)
        self._last_req_ts = time.time()

    def _get_json(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        use_wbi: bool = False,
    ) -> dict[str, Any]:
        if use_wbi and (time.time() - self.wbi.last_updated > 3600):
            self.refresh_wbi_keys()

        for attempt in range(1, self.max_retries + 1):
            self._throttle()
            req_params = (
                self.wbi.sign_params(params or {}) if use_wbi else (params or {})
            )
            try:
                resp = self.client.get(url, params=req_params)
                if resp.status_code in (412, 429):
                    backoff = attempt * 5.0 + random.uniform(1.0, 3.0)
                    logger.warning(
                        "HTTP %d rate limit on %s, backing off %.1fs...",
                        resp.status_code,
                        url,
                        backoff,
                    )
                    time.sleep(backoff)
                    continue
                resp.raise_for_status()
                data = resp.json()
                return data
            except Exception as exc:
                logger.warning(
                    "Request error (%d/%d) on %s: %s",
                    attempt,
                    self.max_retries,
                    url,
                    exc,
                )
                if attempt < self.max_retries:
                    time.sleep(attempt * 2.0)
        return {"code": -1, "message": "Max retries exceeded"}

    def refresh_wbi_keys(self) -> None:
        """Fetch latest WBI `img_url` and `sub_url` from Bilibili nav API."""
        try:
            resp = self.client.get(self.NAV_URL)
            data = resp.json()
            wbi_img = (data.get("data") or {}).get("wbi_img") or {}
            img_url = wbi_img.get("img_url", "")
            sub_url = wbi_img.get("sub_url", "")
            if img_url and sub_url:
                self.wbi.update_keys(img_url, sub_url)
                logger.debug("Refreshed WBI mixin_key: %s", self.wbi.mixin_key)
        except Exception as exc:
            logger.warning("Failed to refresh WBI keys (using fallback): %s", exc)
            self.wbi.last_updated = time.time()

    def fetch_popular_videos(self, pn: int = 1, ps: int = 20) -> list[dict[str, Any]]:
        """Fetch Bilibili site-wide popular video list."""
        res = self._get_json(self.POPULAR_URL, params={"pn": pn, "ps": ps})
        if res.get("code") != 0:
            logger.warning("fetch_popular_videos failed: %s", res.get("message"))
            return []
        return (res.get("data") or {}).get("list") or []

    def fetch_ranking_videos(self, rid: int = 188) -> list[dict[str, Any]]:
        """Fetch partition ranking videos."""
        res = self._get_json(
            self.RANKING_URL,
            params={"rid": rid, "type": "all"},
            use_wbi=True,
        )
        if res.get("code") != 0:
            logger.warning(
                "fetch_ranking_videos(rid=%d) failed: %s", rid, res.get("message")
            )
            return []
        return (res.get("data") or {}).get("list") or []

    def fetch_video_detail(self, bvid: str) -> dict[str, Any] | None:
        """Fetch video `aid`, `cid`, `title`, `desc`, and `tags`."""
        res = self._get_json(self.VIEW_DETAIL_URL, params={"bvid": bvid})
        if res.get("code") != 0:
            logger.warning(
                "fetch_video_detail(%s) failed: %s", bvid, res.get("message")
            )
            return None
        data = res.get("data") or {}
        view = data.get("View") or {}
        tags_raw = data.get("Tags") or []
        tags = [t.get("tag_name", "") for t in tags_raw if t.get("tag_name")]
        return {
            "bvid": view.get("bvid", bvid),
            "aid": int(view.get("aid", 0)),
            "cid": int(view.get("cid", 0)),
            "title": view.get("title", ""),
            "desc": view.get("desc", ""),
            "tags": tags,
        }

    def fetch_video_subtitle(self, aid: int, cid: int) -> tuple[str, str]:
        """Fetch CC or AI subtitle text (`(subtitle_text, lan)`) for `(aid, cid)`."""
        if not aid or not cid:
            return "", ""
        res = self._get_json(
            self.PLAYER_WBI_URL,
            params={"aid": aid, "cid": cid},
            use_wbi=True,
        )
        if res.get("code") != 0:
            return "", ""
        sub_info = ((res.get("data") or {}).get("subtitle") or {}).get("subtitles") or []
        if not sub_info:
            return "", ""

        # Prioritize Chinese subtitles (`ai-zh`, `zh-CN`, `zh-Hans`)
        chosen = sub_info[0]
        for item in sub_info:
            lan = item.get("lan", "")
            if "zh" in lan.lower():
                chosen = item
                break

        sub_url = chosen.get("subtitle_url", "")
        lan = chosen.get("lan", "")
        if not sub_url:
            return "", ""
        if sub_url.startswith("//"):
            sub_url = "https:" + sub_url

        try:
            self._throttle()
            resp = self.client.get(sub_url)
            resp.raise_for_status()
            sub_json = resp.json()
            body = sub_json.get("body") or []
            lines = [
                str(line.get("content", "")).strip()
                for line in body
                if line.get("content")
            ]
            return "。".join(lines), lan
        except Exception as exc:
            logger.warning("Failed to download subtitle JSON from %s: %s", sub_url, exc)
            return "", ""

    def fetch_comment_page(
        self,
        aid: int,
        mode: int = 3,
        next_offset: str = "",
    ) -> tuple[list[dict[str, Any]], str, bool]:
        """Fetch a single page of top-level comments using WBI cursor pagination.

        Args:
            aid: Video `aid` (`oid`).
            mode: `2` = latest comments, `3` = hot comments.
            next_offset: Cursor `offset` string from previous page (empty for first page).

        Returns:
            `(replies_list, next_offset_str, is_end)`
        """
        pagination_payload = {"offset": next_offset} if next_offset else {"offset": ""}
        params = {
            "oid": aid,
            "type": 1,
            "mode": mode,
            "pagination_str": json.dumps(pagination_payload, separators=(",", ":")),
            "plat": 1,
            "web_location": 1315875,
        }
        res = self._get_json(self.REPLY_WBI_URL, params=params, use_wbi=True)
        if res.get("code") != 0:
            logger.warning(
                "fetch_comment_page(aid=%d, mode=%d) failed: %s",
                aid,
                mode,
                res.get("message"),
            )
            return [], "", True

        data = res.get("data") or {}
        replies = data.get("replies") or []
        # Also include top-pinned / upper replies on the first page if any
        if not next_offset and data.get("top_replies"):
            replies = list(data["top_replies"]) + list(replies)

        cursor = data.get("cursor") or {}
        is_end = bool(cursor.get("is_end", not replies))
        pagination_reply = cursor.get("pagination_reply") or {}
        next_offset_out = str(pagination_reply.get("next_offset", ""))
        if not next_offset_out:
            is_end = True

        return replies, next_offset_out, is_end

    def close(self) -> None:
        self.client.close()
