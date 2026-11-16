"""Two-stage video discovery and comment sampler."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from src.crawler.bili_client import BiliClient
from src.preprocessing.cleaner import TextCleaner, compute_punctuation_norm_score
from src.preprocessing.masker import StructuralMasker
from src.rules.anchor import AnchorJudge
from src.storage import CommentRecord, StorageDB, VideoRecord

logger = logging.getLogger(__name__)


class ProbeSampler:
    """Discovers videos with anchor AI comments and samples paired positive/negative data."""

    def __init__(
        self,
        settings: dict[str, Any],
        rules_cfg: dict[str, Any],
        db: StorageDB,
        client: BiliClient | None = None,
    ) -> None:
        self.settings = settings
        self.bili_cfg = settings.get("bilibili", {})
        self.db = db
        self.client = client or BiliClient(self.bili_cfg)
        self.cleaner = TextCleaner(rules_cfg)
        self.masker = StructuralMasker(rules_cfg)
        self.judge = AnchorJudge(rules_cfg)

        self.probe_latest_pages = int(self.bili_cfg.get("probe_latest_pages", 2))
        self.probe_hot_pages = int(self.bili_cfg.get("probe_hot_pages", 2))
        self.min_anchor_hits = int(
            self.bili_cfg.get("min_anchor_hits_to_deep_crawl", 1)
        )
        self.deep_max_pages = int(self.bili_cfg.get("deep_crawl_max_pages", 10))
        self.neg_to_pos_ratio = float(
            self.bili_cfg.get("neg_to_pos_sample_ratio", 2.5)
        )
        self.min_neg_per_video = int(
            self.bili_cfg.get("min_neg_per_infected_video", 6)
        )

    def load_seed_bvids(self, seeds_path: Path | str | None = None) -> list[str]:
        path = Path(
            seeds_path
            or self.settings.get("storage", {}).get(
                "seeds_file", "data/seeds/bvid_seeds.txt"
            )
        )
        if not path.exists():
            return []
        bvids: list[str] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            clean_line = line.split("#", 1)[0].strip()
            if clean_line.startswith("BV"):
                bvids.append(clean_line)
        return bvids

    def collect_candidate_videos(
        self,
        max_candidates: int = 40,
        extra_bvids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Gather candidate videos from explicit `--bvid` args or seeds plus Popular/Ranking feeds."""
        seen_bvids: set[str] = set()
        candidates: list[dict[str, Any]] = []

        if extra_bvids:
            for bvid in extra_bvids:
                if bvid not in seen_bvids:
                    detail = self.client.fetch_video_detail(bvid)
                    if detail and detail.get("aid"):
                        detail["is_seed"] = True
                        seen_bvids.add(bvid)
                        candidates.append(detail)
                        if len(candidates) >= max_candidates:
                            break
            return candidates

        for bvid in self.load_seed_bvids():
            if bvid not in seen_bvids:
                detail = self.client.fetch_video_detail(bvid)
                if detail and detail.get("aid"):
                    detail["is_seed"] = True
                    seen_bvids.add(bvid)
                    candidates.append(detail)
                    if len(candidates) >= max_candidates:
                        return candidates

        pop_pages = int(self.bili_cfg.get("popular_pages", 2))
        for pn in range(1, pop_pages + 1):
            items = self.client.fetch_popular_videos(pn=pn, ps=20)
            for item in items:
                bvid = item.get("bvid", "")
                aid = int(item.get("aid", 0))
                if bvid and aid and bvid not in seen_bvids:
                    seen_bvids.add(bvid)
                    candidates.append(
                        {
                            "bvid": bvid,
                            "aid": aid,
                            "cid": int(item.get("cid", 0)),
                            "title": item.get("title", ""),
                            "desc": item.get("desc", ""),
                            "tags": [],
                        }
                    )
                    if len(candidates) >= max_candidates:
                        return candidates

        ranking_tids = self.bili_cfg.get("ranking_tids", [188, 36, 202, 160, 4])
        for tid in ranking_tids:
            items = self.client.fetch_ranking_videos(rid=int(tid))
            for item in items:
                bvid = item.get("bvid", "")
                aid = int(item.get("aid", 0))
                if bvid and aid and bvid not in seen_bvids:
                    seen_bvids.add(bvid)
                    candidates.append(
                        {
                            "bvid": bvid,
                            "aid": aid,
                            "cid": int(item.get("cid", 0)),
                            "title": item.get("title", ""),
                            "desc": item.get("desc", ""),
                            "tags": [],
                        }
                    )
                    if len(candidates) >= max_candidates:
                        return candidates

        return candidates

    def probe_and_sample_video(
        self,
        video_meta: dict[str, Any],
        force_deep: bool = False,
    ) -> dict[str, int]:
        """Pre-screen a video and deep-crawl comments if anchor hits meet the threshold or `force_deep` is True."""
        bvid = video_meta["bvid"]
        aid = int(video_meta["aid"])

        raw_replies_by_rpid: dict[int, dict[str, Any]] = {}

        for mode, max_p in [
            (2, self.probe_latest_pages),
            (3, self.probe_hot_pages),
        ]:
            offset = ""
            for _ in range(max_p):
                replies, offset, is_end = self.client.fetch_comment_page(
                    aid=aid, mode=mode, next_offset=offset
                )
                for r in replies:
                    rpid = int(r.get("rpid", 0))
                    if rpid:
                        raw_replies_by_rpid[rpid] = r
                if is_end:
                    break

        parsed_probe = [
            self._parse_reply(r, bvid=bvid, aid=aid)
            for r in raw_replies_by_rpid.values()
        ]
        probe_pos_hits = sum(1 for c in parsed_probe if c.label == 1)

        if not force_deep and probe_pos_hits < self.min_anchor_hits:
            # Skip unmatched videos to avoid storing empty video records
            return {"infected": 0, "pos": 0, "neg": 0, "gray": 0}

        detail = self.client.fetch_video_detail(bvid) or video_meta
        cid = int(detail.get("cid") or video_meta.get("cid") or 0)
        subtitle_text, subtitle_lan = self.client.fetch_video_subtitle(aid=aid, cid=cid)

        remaining_pages = max(0, self.deep_max_pages - self.probe_latest_pages)
        for mode in (2, 3):
            offset = ""
            for page_idx in range(self.deep_max_pages):
                if page_idx < 2 and remaining_pages == 0:
                    break
                replies, offset, is_end = self.client.fetch_comment_page(
                    aid=aid, mode=mode, next_offset=offset
                )
                for r in replies:
                    rpid = int(r.get("rpid", 0))
                    if rpid and rpid not in raw_replies_by_rpid:
                        raw_replies_by_rpid[rpid] = r
                if is_end:
                    break

        all_comments = [
            self._parse_reply(r, bvid=bvid, aid=aid)
            for r in raw_replies_by_rpid.values()
        ]

        deduped_comments: list[CommentRecord] = []
        seen_fingerprints: set[str] = set()
        for c in sorted(all_comments, key=lambda x: (x.label == 1, x.like_count), reverse=True):
            if c.label_source == "repetitive_spam":
                continue
            fp = TextCleaner.normalize_fingerprint(c.clean_content)
            if len(fp) < 6:
                continue
            if fp in seen_fingerprints and c.label != 1:
                continue
            seen_fingerprints.add(fp)
            deduped_comments.append(c)

        pos_list = [c for c in deduped_comments if c.label == 1]
        neg_candidates = sorted(
            [c for c in deduped_comments if c.label == 0],
            key=lambda x: x.like_count,
            reverse=True,
        )
        gray_list = [
            c
            for c in deduped_comments
            if c.label == -1 and len(c.clean_content) >= 10
        ]

        target_neg_count = max(
            self.min_neg_per_video,
            int(len(pos_list) * self.neg_to_pos_ratio),
        )
        selected_neg = neg_candidates[:target_neg_count]

        # Keep up to 5 top-liked human comments as fallback context when desc/subtitles are sparse
        top_human_texts = [c.clean_content for c in selected_neg[:5] if c.clean_content]

        v_rec = VideoRecord(
            bvid=bvid,
            aid=aid,
            cid=cid,
            title=detail.get("title", ""),
            desc=detail.get("desc", ""),
            tags=detail.get("tags", []),
            subtitle_text=subtitle_text,
            subtitle_lan=subtitle_lan,
            top_human_comments=top_human_texts,
            infected=len(pos_list) > 0 or force_deep,
            anchor_hit_count=len(pos_list),
        )
        self.db.upsert_video(v_rec)
        self.db.upsert_comments(pos_list + selected_neg + gray_list)

        return {
            "infected": 1,
            "pos": len(pos_list),
            "neg": len(selected_neg),
            "gray": len(gray_list),
        }

    def _parse_reply(
        self,
        reply: dict[str, Any],
        bvid: str,
        aid: int,
    ) -> CommentRecord:
        rpid = int(reply.get("rpid", 0))
        mid = int(reply.get("mid", 0))
        member = reply.get("member") or {}
        uname = str(member.get("uname", ""))
        level_info = member.get("level_info") or {}
        user_level = int(level_info.get("current_level", 0))
        like_count = int(reply.get("like", 0))
        ctime = int(reply.get("ctime", 0))
        content_obj = reply.get("content") or {}
        raw_msg = str(content_obj.get("message", ""))

        clean_msg = self.cleaner.clean(raw_msg)
        masked_msg = self.masker.mask(clean_msg)
        match = self.judge.judge(
            uname=uname,
            raw_content=raw_msg,
            clean_content=clean_msg,
            user_level=user_level,
            like_count=like_count,
        )
        s_punct = compute_punctuation_norm_score(clean_msg)

        return CommentRecord(
            rpid=rpid,
            bvid=bvid,
            aid=aid,
            mid=mid,
            uname=uname,
            user_level=user_level,
            like_count=like_count,
            ctime=ctime,
            raw_content=raw_msg,
            clean_content=clean_msg,
            masked_content=masked_msg,
            label=match.label,
            label_source=match.source,
            features={"s_punct": s_punct},
        )
