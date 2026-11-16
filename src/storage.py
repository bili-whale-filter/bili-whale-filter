"""SQLite storage layer for Bilibili videos, subtitles, and comment samples."""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class VideoRecord:
    bvid: str
    aid: int
    cid: int = 0
    title: str = ""
    desc: str = ""
    tags: list[str] = field(default_factory=list)
    subtitle_text: str = ""
    subtitle_lan: str = ""
    top_human_comments: list[str] = field(default_factory=list)
    infected: bool = False
    anchor_hit_count: int = 0
    crawled_at: int = field(default_factory=lambda: int(time.time()))


@dataclass
class CommentRecord:
    rpid: int
    bvid: str
    aid: int
    mid: int
    uname: str
    user_level: int
    like_count: int
    ctime: int
    raw_content: str
    clean_content: str = ""
    masked_content: str = ""
    # label: 1 = positive (AI), 0 = negative (human), -1 = unlabeled/gray, -2 = discarded noise
    label: int = -1
    label_source: str = "unlabeled"
    # reviewed: 0 = unreviewed (auto), 1 = human reviewed & locked against crawler overwrite
    reviewed: int = 0
    # Computed coupling & style features (cached as JSON)
    features: dict[str, float] = field(default_factory=dict)
    created_at: int = field(default_factory=lambda: int(time.time()))


class StorageDB:
    """Lightweight SQLite persistence for scraped videos, subtitles, and comments."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS videos (
                    bvid TEXT PRIMARY KEY,
                    aid INTEGER NOT NULL,
                    cid INTEGER DEFAULT 0,
                    title TEXT DEFAULT '',
                    desc TEXT DEFAULT '',
                    tags_json TEXT DEFAULT '[]',
                    subtitle_text TEXT DEFAULT '',
                    subtitle_lan TEXT DEFAULT '',
                    top_human_json TEXT DEFAULT '[]',
                    infected INTEGER DEFAULT 0,
                    anchor_hit_count INTEGER DEFAULT 0,
                    crawled_at INTEGER DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS comments (
                    rpid INTEGER PRIMARY KEY,
                    bvid TEXT NOT NULL,
                    aid INTEGER NOT NULL,
                    mid INTEGER NOT NULL,
                    uname TEXT NOT NULL,
                    user_level INTEGER DEFAULT 0,
                    like_count INTEGER DEFAULT 0,
                    ctime INTEGER DEFAULT 0,
                    raw_content TEXT NOT NULL,
                    clean_content TEXT DEFAULT '',
                    masked_content TEXT DEFAULT '',
                    label INTEGER DEFAULT -1,
                    label_source TEXT DEFAULT 'unlabeled',
                    reviewed INTEGER DEFAULT 0,
                    features_json TEXT DEFAULT '{}',
                    created_at INTEGER DEFAULT 0,
                    FOREIGN KEY (bvid) REFERENCES videos(bvid)
                );

                CREATE INDEX IF NOT EXISTS idx_comments_bvid ON comments(bvid);
                CREATE INDEX IF NOT EXISTS idx_comments_label ON comments(label);
                CREATE INDEX IF NOT EXISTS idx_comments_ctime ON comments(ctime);
                """
            )
            # Smooth migration for existing databases created before `reviewed` column was added
            cols = [
                row["name"]
                for row in conn.execute("PRAGMA table_info(comments)").fetchall()
            ]
            if "reviewed" not in cols:
                conn.execute(
                    "ALTER TABLE comments ADD COLUMN reviewed INTEGER DEFAULT 0"
                )

    def upsert_video(self, video: VideoRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO videos (
                    bvid, aid, cid, title, desc, tags_json,
                    subtitle_text, subtitle_lan, top_human_json,
                    infected, anchor_hit_count, crawled_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(bvid) DO UPDATE SET
                    aid = excluded.aid,
                    cid = excluded.cid,
                    title = excluded.title,
                    desc = excluded.desc,
                    tags_json = excluded.tags_json,
                    subtitle_text = CASE
                        WHEN excluded.subtitle_text != '' THEN excluded.subtitle_text
                        ELSE videos.subtitle_text
                    END,
                    subtitle_lan = CASE
                        WHEN excluded.subtitle_lan != '' THEN excluded.subtitle_lan
                        ELSE videos.subtitle_lan
                    END,
                    top_human_json = CASE
                        WHEN excluded.top_human_json != '[]' THEN excluded.top_human_json
                        ELSE videos.top_human_json
                    END,
                    infected = excluded.infected,
                    anchor_hit_count = excluded.anchor_hit_count,
                    crawled_at = excluded.crawled_at
                """,
                (
                    video.bvid,
                    video.aid,
                    video.cid,
                    video.title,
                    video.desc,
                    json.dumps(video.tags, ensure_ascii=False),
                    video.subtitle_text,
                    video.subtitle_lan,
                    json.dumps(video.top_human_comments, ensure_ascii=False),
                    1 if video.infected else 0,
                    video.anchor_hit_count,
                    video.crawled_at,
                ),
            )

    def upsert_comments(self, comments: list[CommentRecord]) -> int:
        if not comments:
            return 0
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO comments (
                    rpid, bvid, aid, mid, uname, user_level, like_count, ctime,
                    raw_content, clean_content, masked_content,
                    label, label_source, reviewed, features_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(rpid) DO UPDATE SET
                    like_count = excluded.like_count,
                    clean_content = excluded.clean_content,
                    masked_content = excluded.masked_content,
                    label = CASE
                        WHEN comments.reviewed = 1 AND excluded.reviewed = 0 THEN comments.label
                        ELSE excluded.label
                    END,
                    label_source = CASE
                        WHEN comments.reviewed = 1 AND excluded.reviewed = 0 THEN comments.label_source
                        ELSE excluded.label_source
                    END,
                    reviewed = CASE
                        WHEN comments.reviewed = 1 THEN 1
                        ELSE excluded.reviewed
                    END,
                    features_json = CASE
                        WHEN excluded.features_json != '{}' THEN excluded.features_json
                        ELSE comments.features_json
                    END
                """,
                [
                    (
                        c.rpid,
                        c.bvid,
                        c.aid,
                        c.mid,
                        c.uname,
                        c.user_level,
                        c.like_count,
                        c.ctime,
                        c.raw_content,
                        c.clean_content,
                        c.masked_content,
                        c.label,
                        c.label_source,
                        c.reviewed,
                        json.dumps(c.features, ensure_ascii=False),
                        c.created_at,
                    )
                    for c in comments
                ],
            )
        return len(comments)

    def get_video(self, bvid: str) -> VideoRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM videos WHERE bvid = ?", (bvid,)
            ).fetchone()
            if not row:
                return None
            return self._row_to_video(row)

    def get_all_videos(self, infected_only: bool = False) -> list[VideoRecord]:
        query = "SELECT * FROM videos"
        if infected_only:
            query += " WHERE infected = 1"
        query += " ORDER BY crawled_at DESC"
        with self._connect() as conn:
            rows = conn.execute(query).fetchall()
            return [self._row_to_video(r) for r in rows]

    def get_comments(
        self,
        label: int | None = None,
        bvid: str | None = None,
        verified_only: bool = False,
        unreviewed_only: bool = False,
        exclude_discarded: bool = True,
        limit: int | None = None,
    ) -> list[CommentRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if label is not None:
            clauses.append("label = ?")
            params.append(label)
        elif exclude_discarded:
            clauses.append("label != -2")
        if bvid is not None:
            clauses.append("bvid = ?")
            params.append(bvid)
        if verified_only:
            clauses.append("reviewed = 1")
        if unreviewed_only:
            clauses.append("reviewed = 0")
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit_sql = f"LIMIT {int(limit)}" if limit else ""
        query = f"SELECT * FROM comments {where_sql} ORDER BY ctime DESC {limit_sql}"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [self._row_to_comment(r) for r in rows]

    def get_comment_by_rpid(self, rpid: int) -> CommentRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM comments WHERE rpid = ?", (rpid,)
            ).fetchone()
            return self._row_to_comment(row) if row else None

    def update_comment_review(
        self,
        rpid: int,
        label: int,
        label_source: str = "manual_review",
        reviewed: int = 1,
    ) -> bool:
        """Apply a human review decision and lock the comment against future auto-overwrites."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE comments
                SET label = ?, label_source = ?, reviewed = ?
                WHERE rpid = ?
                """,
                (int(label), label_source, int(reviewed), int(rpid)),
            )
            return cur.rowcount > 0

    def batch_update_comment_review(
        self,
        rpids: list[int],
        label: int,
        label_source: str = "manual_review",
        reviewed: int = 1,
    ) -> int:
        """Batch update label and review status for a list of comment `rpid`s."""
        if not rpids:
            return 0
        with self._connect() as conn:
            cur = conn.executemany(
                """
                UPDATE comments
                SET label = ?, label_source = ?, reviewed = ?
                WHERE rpid = ?
                """,
                [(int(label), label_source, int(reviewed), int(r)) for r in rpids],
            )
            return cur.rowcount

    def delete_comments(
        self,
        rpids: list[int] | None = None,
        bvid: str | None = None,
        uname: str | None = None,
        label: int | None = None,
        delete_video_record: bool = False,
    ) -> int:
        """Physically delete comments matching the given criteria from SQLite."""
        deleted = 0
        with self._connect() as conn:
            if rpids:
                placeholders = ",".join("?" for _ in rpids)
                cur = conn.execute(
                    f"DELETE FROM comments WHERE rpid IN ({placeholders})",
                    [int(r) for r in rpids],
                )
                deleted += cur.rowcount

            clauses: list[str] = []
            params: list[Any] = []
            if bvid:
                clauses.append("bvid = ?")
                params.append(bvid)
            if uname:
                clauses.append("uname = ?")
                params.append(uname)
            if label is not None:
                clauses.append("label = ?")
                params.append(int(label))

            if clauses and not rpids:
                where_sql = " AND ".join(clauses)
                cur = conn.execute(
                    f"DELETE FROM comments WHERE {where_sql}",
                    params,
                )
                deleted += cur.rowcount

            if bvid and delete_video_record:
                conn.execute("DELETE FROM videos WHERE bvid = ?", (bvid,))

        return deleted

    def scan_duplicates_and_spam(
        self,
        cleaner: Any,
        judge: Any | None = None,
        bvid: str | None = None,
    ) -> dict[str, Any]:
        """Scan stored comments for duplicates, repetitive spam, and bot-summon false positives."""
        comments = self.get_comments(
            bvid=bvid,
            exclude_discarded=False,
        )

        fp_groups: dict[str, list[CommentRecord]] = {}
        repetitive_spam_list: list[CommentRecord] = []
        summon_fp_list: list[CommentRecord] = []
        too_short_list: list[CommentRecord] = []

        for c in comments:
            new_clean = cleaner.clean(c.raw_content)
            if (
                c.reviewed == 0
                and judge is not None
                and judge.is_human_summon_command(c.uname, c.raw_content)
            ):
                summon_fp_list.append(c)

            if c.reviewed == 0 and cleaner.is_repetitive_spam(c.raw_content, new_clean):
                repetitive_spam_list.append(c)
                continue

            eff_len = cleaner.count_effective_chars(new_clean)
            if c.reviewed == 0 and eff_len < 6:
                too_short_list.append(c)
                continue

            fp = cleaner.normalize_fingerprint(new_clean)
            if fp:
                fp_groups.setdefault(fp, []).append(c)

        duplicate_groups: list[dict[str, Any]] = []
        duplicate_rpids_to_delete: list[int] = []

        for fp, group in fp_groups.items():
            if len(group) <= 1:
                continue
            # Prefer reviewed > labeled > higher likes > earlier rpid
            sorted_group = sorted(
                group,
                key=lambda x: (
                    x.reviewed,
                    1 if x.label in (0, 1) else 0,
                    x.like_count,
                    -x.rpid,
                ),
                reverse=True,
            )
            keep_item = sorted_group[0]
            dup_items = [item for item in sorted_group[1:] if item.reviewed == 0]
            if not dup_items:
                continue

            duplicate_rpids_to_delete.extend(item.rpid for item in dup_items)
            duplicate_groups.append(
                {
                    "fingerprint": fp[:40],
                    "sample_text": keep_item.clean_content or keep_item.raw_content,
                    "keep_rpid": keep_item.rpid,
                    "keep_uname": keep_item.uname,
                    "duplicate_count": len(dup_items),
                    "duplicate_rpids": [item.rpid for item in dup_items],
                    "bvid": keep_item.bvid,
                }
            )

        duplicate_groups.sort(key=lambda g: g["duplicate_count"], reverse=True)

        return {
            "total_scanned": len(comments),
            "duplicate_groups": duplicate_groups,
            "duplicate_rpids": duplicate_rpids_to_delete,
            "repetitive_spam_rpids": [c.rpid for c in repetitive_spam_list],
            "repetitive_spam_samples": [
                {
                    "rpid": c.rpid,
                    "bvid": c.bvid,
                    "uname": c.uname,
                    "raw_content": c.raw_content[:80],
                }
                for c in repetitive_spam_list[:30]
            ],
            "summon_fp_rpids": [c.rpid for c in summon_fp_list],
            "summon_fp_samples": [
                {
                    "rpid": c.rpid,
                    "bvid": c.bvid,
                    "uname": c.uname,
                    "raw_content": c.raw_content[:80],
                    "old_label": c.label,
                }
                for c in summon_fp_list
            ],
            "too_short_rpids": [c.rpid for c in too_short_list],
        }

    def execute_cleanup_and_reclean(
        self,
        cleaner: Any,
        masker: Any,
        judge: Any,
        delete_duplicates: bool = True,
        delete_spam: bool = True,
        delete_too_short: bool = True,
        fix_summon_fp: str = "delete",  # 'delete' or 'relab_gray'
        bvid: str | None = None,
    ) -> dict[str, int]:
        """Run full deduplication, spam deletion, summon-FP correction, and text re-cleaning."""
        scan = self.scan_duplicates_and_spam(cleaner=cleaner, judge=judge, bvid=bvid)

        to_delete: set[int] = set()
        if delete_duplicates:
            to_delete.update(scan["duplicate_rpids"])
        if delete_spam:
            to_delete.update(scan["repetitive_spam_rpids"])
        if delete_too_short:
            to_delete.update(scan["too_short_rpids"])
        if fix_summon_fp == "delete":
            to_delete.update(scan["summon_fp_rpids"])

        deleted_count = self.delete_comments(rpids=list(to_delete)) if to_delete else 0

        if fix_summon_fp == "relab_gray" and scan["summon_fp_rpids"]:
            remaining_summon = [
                r for r in scan["summon_fp_rpids"] if r not in to_delete
            ]
            if remaining_summon:
                with self._connect() as conn:
                    placeholders = ",".join("?" for _ in remaining_summon)
                    conn.execute(
                        f"UPDATE comments SET label = -1, label_source = 'human_summon_bot' "
                        f"WHERE rpid IN ({placeholders}) AND reviewed = 0",
                        remaining_summon,
                    )

        with self._connect() as conn:
            conn.execute(
                "DELETE FROM videos WHERE bvid NOT IN (SELECT DISTINCT bvid FROM comments)"
            )

        remaining = self.get_comments(bvid=bvid, exclude_discarded=False)
        recleaned_count = 0
        with self._connect() as conn:
            for c in remaining:
                new_clean = cleaner.clean(c.raw_content)
                new_masked = masker.mask(new_clean)
                if new_clean != c.clean_content or new_masked != c.masked_content:
                    conn.execute(
                        "UPDATE comments SET clean_content = ?, masked_content = ? WHERE rpid = ?",
                        (new_clean, new_masked, c.rpid),
                    )
                    recleaned_count += 1

        return {
            "scanned": scan["total_scanned"],
            "deleted_total": deleted_count,
            "deleted_duplicates": len(scan["duplicate_rpids"]) if delete_duplicates else 0,
            "deleted_repetitive_spam": len(scan["repetitive_spam_rpids"]) if delete_spam else 0,
            "deleted_too_short": len(scan["too_short_rpids"]) if delete_too_short else 0,
            "handled_summon_fp": len(scan["summon_fp_rpids"]),
            "recleaned_comments": recleaned_count,
        }

    def update_comment_features(
        self,
        rpid: int,
        clean_content: str,
        masked_content: str,
        features: dict[str, Any],
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE comments
                SET clean_content = ?, masked_content = ?, features_json = ?
                WHERE rpid = ?
                """,
                (
                    clean_content,
                    masked_content,
                    json.dumps(features, ensure_ascii=False),
                    rpid,
                ),
            )

    def batch_update_comment_features(
        self,
        items: list[tuple[int, str, str, dict[str, Any]]],
    ) -> int:
        """Batch update `clean_content`, `masked_content`, and `features_json` in a single transaction."""
        if not items:
            return 0
        with self._connect() as conn:
            cur = conn.executemany(
                """
                UPDATE comments
                SET clean_content = ?, masked_content = ?, features_json = ?
                WHERE rpid = ?
                """,
                [
                    (
                        clean_content,
                        masked_content,
                        json.dumps(features, ensure_ascii=False),
                        int(rpid),
                    )
                    for rpid, clean_content, masked_content, features in items
                ],
            )
            return cur.rowcount

    def batch_update_ai_scores(
        self,
        score_map: dict[int, dict[str, Any]],
    ) -> int:
        """Merge model prediction scores (`ai_score`, `ai_is_ai`, `cv_error`) into `features_json`."""
        if not score_map:
            return 0
        updated = 0
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT rpid, features_json FROM comments"
            ).fetchall()
            to_update: list[tuple[str, int]] = []
            for row in rows:
                rpid = int(row["rpid"])
                if rpid not in score_map:
                    continue
                feats = json.loads(row["features_json"] or "{}")
                feats.update(score_map[rpid])
                to_update.append((json.dumps(feats, ensure_ascii=False), rpid))
            if to_update:
                cur = conn.executemany(
                    "UPDATE comments SET features_json = ? WHERE rpid = ?",
                    to_update,
                )
                updated = cur.rowcount
        return updated

    def get_stats(self) -> dict[str, int]:
        with self._connect() as conn:
            total_videos = conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0]
            infected_videos = conn.execute(
                "SELECT COUNT(*) FROM videos WHERE infected = 1"
            ).fetchone()[0]
            sub_videos = conn.execute(
                "SELECT COUNT(*) FROM videos WHERE subtitle_text != ''"
            ).fetchone()[0]
            pos_comments = conn.execute(
                "SELECT COUNT(*) FROM comments WHERE label = 1"
            ).fetchone()[0]
            neg_comments = conn.execute(
                "SELECT COUNT(*) FROM comments WHERE label = 0"
            ).fetchone()[0]
            gray_comments = conn.execute(
                "SELECT COUNT(*) FROM comments WHERE label = -1"
            ).fetchone()[0]
            reviewed_comments = conn.execute(
                "SELECT COUNT(*) FROM comments WHERE reviewed = 1"
            ).fetchone()[0]
            discarded_comments = conn.execute(
                "SELECT COUNT(*) FROM comments WHERE label = -2"
            ).fetchone()[0]
        return {
            "total_videos": total_videos,
            "infected_videos": infected_videos,
            "videos_with_subtitles": sub_videos,
            "positive_ai_comments": pos_comments,
            "negative_human_comments": neg_comments,
            "unlabeled_gray_comments": gray_comments,
            "reviewed_comments": reviewed_comments,
            "discarded_comments": discarded_comments,
        }

    @staticmethod
    def _row_to_video(row: sqlite3.Row) -> VideoRecord:
        return VideoRecord(
            bvid=row["bvid"],
            aid=row["aid"],
            cid=row["cid"],
            title=row["title"],
            desc=row["desc"],
            tags=json.loads(row["tags_json"] or "[]"),
            subtitle_text=row["subtitle_text"] or "",
            subtitle_lan=row["subtitle_lan"] or "",
            top_human_comments=json.loads(row["top_human_json"] or "[]"),
            infected=bool(row["infected"]),
            anchor_hit_count=row["anchor_hit_count"],
            crawled_at=row["crawled_at"],
        )

    @staticmethod
    def _row_to_comment(row: sqlite3.Row) -> CommentRecord:
        keys = row.keys()
        return CommentRecord(
            rpid=row["rpid"],
            bvid=row["bvid"],
            aid=row["aid"],
            mid=row["mid"],
            uname=row["uname"],
            user_level=row["user_level"],
            like_count=row["like_count"],
            ctime=row["ctime"],
            raw_content=row["raw_content"],
            clean_content=row["clean_content"] or "",
            masked_content=row["masked_content"] or "",
            label=row["label"],
            label_source=row["label_source"],
            reviewed=int(row["reviewed"]) if "reviewed" in keys else 0,
            features=json.loads(row["features_json"] or "{}"),
            created_at=row["created_at"],
        )
