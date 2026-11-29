"""End-to-end unit and integration tests for `bili-whale-filter`."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.config import load_anchor_rules, load_settings
from src.crawler.wbi import WbiSigner
from src.detector.evaluator import AblationEvaluator
from src.detector.knn_scorer import ContrastiveKNNScorer
from src.detector.vector_pool import DynamicDualVectorPool
from src.embedding.base import split_subtitle_chunks
from src.preprocessing.cleaner import TextCleaner, compute_punctuation_norm_score
from src.preprocessing.masker import StructuralMasker
from src.review import export_review_file, import_review_file
from src.rules.anchor import AnchorJudge
from src.storage import CommentRecord, StorageDB
from tests.synthetic_data import populate_synthetic_dataset


def test_wbi_signer_deterministic() -> None:
    signer = WbiSigner()
    signer.update_keys(
        "https://i0.hdslb.com/bfs/wbi/7cd084941338484aae1ad9425b84077c.png",
        "https://i0.hdslb.com/bfs/wbi/4932caff0ff746eab6f01bf08b70ac45.png",
    )
    assert signer.mixin_key == "ea1db124af3c7062474693fa704f4ff8"
    signed = signer.sign_params({"oid": 100001, "type": 1, "mode": 3})
    assert "w_rid" in signed and len(signed["w_rid"]) == 32
    assert "wts" in signed


def test_anti_shortcut_cleaner_and_masker() -> None:
    rules = load_anchor_rules()
    cleaner = TextCleaner(rules)
    masker = StructuralMasker(rules)

    raw = (
        "【摸鱼日记】本鱼看完对固态电池有了全新的认识！"
        "不得不说偶玛吉利这波技术分析太透彻了，大家怎么看？[doge] @测试用户A"
    )
    clean = cleaner.clean(raw)
    assert "@测试用户A" not in clean
    assert "[doge]" not in clean
    assert "本鱼" not in clean
    assert "【摸鱼日记】" not in clean
    assert "我看完对固态电池有了全新的认识" in clean

    masked = masker.mask(clean)
    assert "[N]" in masked
    assert "不得不说" in masked
    assert "大家怎么看" in masked

    s_punct = compute_punctuation_norm_score(clean)
    assert 0.7 <= s_punct <= 1.0

    # Strip decorated emojis, parenthetical self-references, and Unicode symbols
    raw_garb = "(我是大肥鱼) 评论区里的其他鱼好像都魔了[哈基米3·光辉测试_剪掉] 🐳𓀁𓀂"
    clean_garb = cleaner.clean(raw_garb)
    assert "(我是大肥鱼)" not in clean_garb
    assert "[哈基米3·光辉测试_剪掉]" not in clean_garb
    assert "🐳" not in clean_garb
    assert "𓀁" not in clean_garb
    assert "评论区里的其他鱼好像都魔了" in clean_garb

    spam_text = "哈基米猫老大 哈基米猫老大 哈基米猫老大 哈基米猫老大 哈基米猫老大"
    assert cleaner.is_repetitive_spam(spam_text) is True

    # Full-width colon timestamps and CJK-adjacent timestamps without spaces
    from src.preprocessing.cleaner import compute_ai_rhetoric_score

    raw_ts_1 = "00：00：00这段开场动画太丝滑了 00：01：24 好可爱的角色立绘 01：11：23 谢谢大家"
    clean_ts_1 = cleaner.clean(raw_ts_1)
    assert "00：00：00" not in clean_ts_1
    assert "00：01：24" not in clean_ts_1
    assert "01：11：23" not in clean_ts_1
    assert "这段开场动画太丝滑了" in clean_ts_1

    raw_ts_2 = "在3：06的红色弹幕，02:42往后部分的歌曲，1：37那一段是Sandbox3D吗？"
    clean_ts_2 = cleaner.clean(raw_ts_2)
    assert "3：06" not in clean_ts_2
    assert "02:42" not in clean_ts_2
    assert "1：37" not in clean_ts_2
    assert compute_ai_rhetoric_score(clean_ts_2, raw_ts_2) == 0.0

    # Non-timestamp ratios (seconds >= 60) must be preserved
    raw_ratio = "胜率大概是40：60左右"
    assert "40：60" in cleaner.clean(raw_ratio)

    # Multi-mention, CJK-adjacent, full-width, double-@@, and Unicode handle stripping
    assert cleaner.clean("来看看这个视频@用户1 @用户2 @用户3") == "来看看这个视频"
    assert cleaner.clean("@用户1 @用户2 @用户3") == ""
    assert cleaner.clean("@用户1 @用户2 @用户3 哈哈") == "哈哈"
    assert cleaner.clean("@用户1@用户2@用户3") == ""
    assert cleaner.clean("看看@用户1@用户2 这个") == "看看这个"
    assert cleaner.clean("看看@用户1@用户2，这个") == "看看这个"
    assert cleaner.clean("这不@各大手机厂商 来看看[doge]") == "这不来看看"
    assert cleaner.clean("这不@各大手机厂商来看看[doge]") == "这不"
    assert cleaner.clean("ai@Demo西西") == "ai"
    assert cleaner.clean("@@双符测试\xa0学完了") == "学完了"
    assert cleaner.clean("＠用户1 ＠用户2 你好") == "你好"
    assert cleaner.clean("@゚TestAscii @テスト太郎 @甲–乙–丙 @星·Demo 你好") == "你好"
    assert cleaner.clean("回复 @测试用户2099 :您当初退出文坛我是持反对意见的") == "您当初退出文坛我是持反对意见的"
    assert cleaner.clean("请回复@用户1 的问题") == "请回复的问题"
    assert cleaner.clean("@张三[doge]觉得很棒") == "觉得很棒"
    assert cleaner.clean("https://www.youtube.com/@handle 好看") == "好看"

    # Leading spaced "@ user" mentions (including after "回复") must be stripped
    assert cleaner.clean("@ Demo-User01 视频分享了插件配置与实操。") == "视频分享了插件配置与实操。"
    assert cleaner.clean("回复 @ 合成用户02 :这条说得很对") == "这条说得很对"

    # Emails, standalone @, and mid-sentence "@ + space" prose must be preserved
    assert cleaner.clean("联系邮箱 foo@bar.com 或 @用户1") == "联系邮箱 foo@bar.com 或"
    assert cleaner.clean("发完还要 @ 一个人") == "发完还要 @ 一个人"
    assert cleaner.clean("只认 @、不要再说屏蔽@ 了") == "只认 @、不要再说屏蔽@ 了"
    assert cleaner.clean("半夜被这条 @ 过来，两小时我还没看完") == "半夜被这条 @ 过来，两小时我还没看完"

    # is_repetitive_spam must strip mentions & URLs first (aligned with JS)
    short_mention_ts = "@alpha-TEST\xa001：07那段英文。"
    assert cleaner.is_repetitive_spam(short_mention_ts, cleaner.clean(short_mention_ts)) is False
    mention_plus_spam = "@用户1 @用户2 @用户3 哈哈哈 哈哈哈 哈哈哈 哈哈哈"
    assert cleaner.is_repetitive_spam(mention_plus_spam, cleaner.clean(mention_plus_spam)) is True


def test_anchor_judge_channels() -> None:
    rules = load_anchor_rules()
    cleaner = TextCleaner(rules)
    judge = AnchorJudge(rules)

    c1 = "看完这期视频收获很大，不得不说分析得太到位了，大家怎么看？"
    r1 = judge.judge("基米的蓝色大肥鱼", c1, cleaner.clean(c1), user_level=2, like_count=0)
    assert r1.label == 1 and r1.source == "anchor_nickname"

    c2 = "03:15 那个实验手套箱一旦漏气直接全员撤离，成本根本下不来。"
    r2 = judge.judge("材料狗不秃头", c2, cleaner.clean(c2), user_level=6, like_count=42)
    assert r2.label == 0 and r2.source == "human_high_level"

    # Incognito comment (normal nickname, LV2, no self-identification) -> unlabeled (-1)
    c3 = "看完对固态电池格局有了全新的认识，不得不说剖析太到位了，大家怎么看？"
    r3 = judge.judge("清风徐来2026", c3, cleaner.clean(c3), user_level=2, like_count=0)
    assert r3.label == -1

    # Human @-mentioning an AI bot must not be labeled as AI
    c4 = "@星辰的大肥鱼 总结一下这个视频，看要不要按推荐放进preset里"
    r4 = judge.judge("星辰", c4, cleaner.clean(c4), user_level=5, like_count=1)
    assert r4.label == -1 and r4.source == "human_summon_bot"

    # Repetitive copy-paste spam must not enter positive or negative pools
    c5 = "哈基米稳坐神坛 哈基米稳坐神坛 哈基米稳坐神坛 哈基米稳坐神坛 哈基米稳坐神坛"
    r5 = judge.judge("刷屏水军号", c5, cleaner.clean(c5), user_level=5, like_count=10)
    assert r5.label == -1 and r5.source == "repetitive_spam"

    # Chained @mentions referencing a bot must be stripped before self-exposure checks
    c6 = "来看看@路人甲 @星辰的大肥鱼 @另一个大肥鱼 你们怎么看这个视频"
    r6 = judge.judge("普通观众", c6, cleaner.clean(c6), user_level=4, like_count=0)
    assert r6.label == -1 and r6.source == "unlabeled"

    # Sub-reply "回复 @" and full-width "＠" summon commands must align with JS
    c7 = "回复 ＠星辰的大肥鱼 :过来看看这个视频"
    r7 = judge.judge("普通观众", c7, cleaner.clean(c7), user_level=5, like_count=3)
    assert r7.label == -1 and r7.source == "human_summon_bot"

    # Third-person topic words in high-level human discussion should not be wrongly excluded
    c8 = "这期聊大肥鱼和白饭的剧情设计挺有意思，前因后果都圆回来了。"
    r8 = judge.judge(
        "普通高赞观众",
        c8,
        cleaner.clean(c8),
        user_level=6,
        like_count=15,
        video_title="聊聊大肥鱼相关话题",
    )
    assert r8.label == 0 and r8.source == "human_high_level"


def test_fifo_pool_and_ablation_pipeline(tmp_path: Path) -> None:
    settings = load_settings()
    rules = load_anchor_rules()
    db = StorageDB(tmp_path / "test_storage.db")
    cleaner = TextCleaner(rules)
    masker = StructuralMasker(rules)
    judge = AnchorJudge(rules)

    stats = populate_synthetic_dataset(db, cleaner, masker, judge)
    assert stats["total_videos"] == 4
    assert stats["positive_ai_comments"] == 16
    assert stats["negative_human_comments"] == 20
    assert stats["unlabeled_gray_comments"] == 6

    # Test subtitle chunking
    v1 = db.get_video("BV1WhaleTech01")
    assert v1 is not None
    chunks = split_subtitle_chunks(v1.subtitle_text, chunk_chars=80, max_chunks=10)
    assert len(chunks) >= 2

    # Construct synthetic Dual-View vectors simulating structural vs topic clustering
    rng = np.random.default_rng(42)
    dim = 64
    pool = DynamicDualVectorPool(
        store_dir=tmp_path / "vec_store",
        capacity=30,
        dim=dim,
        drift_threshold=0.15,
    )

    pos_comments = db.get_comments(label=1)
    neg_comments = db.get_comments(label=0)

    # AI structural template center vs Human structural center
    ai_style_center = rng.normal(0, 1, size=(dim,)).astype(np.float32)
    ai_style_center /= np.linalg.norm(ai_style_center)
    human_style_center = -0.5 * ai_style_center + rng.normal(0, 0.5, size=(dim,)).astype(np.float32)
    human_style_center /= np.linalg.norm(human_style_center)

    pos_struct = []
    pos_content = []
    pos_meta = []
    for c in pos_comments:
        v_s = ai_style_center + rng.normal(0, 0.18, size=(dim,)).astype(np.float32)
        v_s /= np.linalg.norm(v_s)
        v_c = rng.normal(0, 1, size=(dim,)).astype(np.float32)
        v_c /= np.linalg.norm(v_c)
        pos_struct.append(v_s)
        pos_content.append(v_c)
        feat = {
            "s_meta": 0.78,
            "s_sub_global": 0.74,
            "s_spread": 0.85,
            "s_punct": c.features.get("s_punct", 0.9),
            "has_subtitle": 1.0,
        }
        pos_meta.append({"rpid": c.rpid, "bvid": c.bvid, "uname": c.uname, "features": feat})

    neg_struct = []
    neg_content = []
    neg_meta = []
    for c in neg_comments:
        v_s = human_style_center + rng.normal(0, 0.25, size=(dim,)).astype(np.float32)
        v_s /= np.linalg.norm(v_s)
        v_c = rng.normal(0, 1, size=(dim,)).astype(np.float32)
        v_c /= np.linalg.norm(v_c)
        neg_struct.append(v_s)
        neg_content.append(v_c)
        feat = {
            "s_meta": 0.32,
            "s_sub_global": 0.28,
            "s_spread": 0.42,
            "s_punct": c.features.get("s_punct", 0.5),
            "has_subtitle": 1.0,
        }
        neg_meta.append({"rpid": c.rpid, "bvid": c.bvid, "uname": c.uname, "features": feat})

    drift1 = pool.push_positive_batch(
        np.vstack(pos_struct), np.vstack(pos_content), pos_meta
    )
    assert not drift1.is_drifted
    pool.push_negative_batch(
        np.vstack(neg_struct), np.vstack(neg_content), neg_meta
    )
    pool.save()

    # Run 4-Stage Ablation Evaluator (default top_k == 5, max_neighbors_per_video == 2)
    evaluator = AblationEvaluator(pool=pool, alpha=0.85)
    assert evaluator.top_k == 5
    assert evaluator.max_neighbors_per_video == 2
    results = evaluator.run_ablation_suite(update_pool_calibration=True)
    assert len(results) == 4
    full_res = results[-1]
    assert full_res.f1 >= 0.90
    assert full_res.roc_auc >= 0.95

    # Test Scorer with and without subtitles (graceful degradation)
    scorer = ContrastiveKNNScorer(pool=pool, det_cfg=settings.get("detector", {}))
    assert scorer.top_k == 5
    assert scorer.max_neighbors_per_video == 2
    bd_with_sub = scorer.score_single(
        struct_vec=pos_struct[0],
        features=pos_meta[0]["features"],
        rpid=999999,
    )
    assert bd_with_sub.is_ai is True

    no_sub_feat = dict(pos_meta[0]["features"])
    no_sub_feat["has_subtitle"] = 0.0
    no_sub_feat["s_sub_global"] = 0.0
    no_sub_feat["s_spread"] = 0.0
    bd_no_sub = scorer.score_single(
        struct_vec=pos_struct[0],
        features=no_sub_feat,
        rpid=999998,
    )
    assert bd_no_sub.is_ai is True
    assert bd_no_sub.has_subtitle is False

    # Test Drift Detection when a shifted distribution arrives
    shifted_vecs = -ai_style_center + rng.normal(0, 0.05, size=(5, dim)).astype(np.float32)
    shifted_vecs /= np.linalg.norm(shifted_vecs, axis=1, keepdims=True)
    drift_alert = pool.check_drift(shifted_vecs)
    assert drift_alert.is_drifted is True
    assert drift_alert.cosine_distance > 0.15


def test_review_export_import_and_overwrite_lock(tmp_path: Path) -> None:
    rules = load_anchor_rules()
    db = StorageDB(tmp_path / "review_test.db")
    cleaner = TextCleaner(rules)
    masker = StructuralMasker(rules)
    judge = AnchorJudge(rules)

    populate_synthetic_dataset(db, cleaner, masker, judge)

    # 1. Export all comments to CSV
    csv_path = tmp_path / "review.csv"
    exported_count = export_review_file(db, csv_path, filter_mode="all")
    assert exported_count == 42
    assert csv_path.exists()

    # 2. Simulate human editing the CSV:
    #    - Change rpid=900001 (originally label=1 AI) to label=0 (human false positive correction)
    #    - Change rpid=900010 (originally label=-1 gray incognito AI) to label=1 (confirmed AI)
    import csv

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if int(r["rpid"]) == 900001:
            r["label"] = "0"
        elif int(r["rpid"]) == 900010:
            r["label"] = "1"

    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # 3. Import the edited CSV back into DB
    res = import_review_file(db, csv_path)
    assert res["changed_labels"] == 2
    assert res["locked_reviewed"] == 2

    c_900001 = db.get_comment_by_rpid(900001)
    assert c_900001 is not None
    assert c_900001.label == 0
    assert c_900001.reviewed == 1
    assert c_900001.label_source == "manual_review"

    # 4. Simulate crawler re-crawling the same comment (rpid=900001) with auto label=1 (reviewed=0)
    #    The anti-overwrite lock must preserve the human label=0 and reviewed=1!
    auto_overwrite_attempt = CommentRecord(
        rpid=900001,
        bvid=c_900001.bvid,
        aid=c_900001.aid,
        mid=c_900001.mid,
        uname=c_900001.uname,
        user_level=c_900001.user_level,
        like_count=99,
        ctime=c_900001.ctime,
        raw_content=c_900001.raw_content,
        clean_content=c_900001.clean_content,
        masked_content=c_900001.masked_content,
        label=1,
        label_source="anchor_nickname",
        reviewed=0,
    )
    db.upsert_comments([auto_overwrite_attempt])

    after_crawl = db.get_comment_by_rpid(900001)
    assert after_crawl is not None
    assert after_crawl.label == 0  # Human label preserved!
    assert after_crawl.reviewed == 1
    assert after_crawl.label_source == "manual_review"
    assert after_crawl.like_count == 99  # Non-label metadata still updated!


def test_bvid_explicit_vs_seed_candidate_collection(tmp_path: Path) -> None:
    from src.crawler.sampler import ProbeSampler

    class DummyBiliClient:
        def fetch_video_detail(self, bvid: str) -> dict:
            return {"bvid": bvid, "aid": 12345, "cid": 67890, "title": f"Title {bvid}", "desc": "", "tags": []}

        def fetch_popular_videos(self, pn: int = 1, ps: int = 20) -> list[dict]:
            return [{"bvid": f"BV1Pop{i:02d}", "aid": 2000 + i, "cid": 3000 + i, "title": "Pop"} for i in range(5)]

        def fetch_ranking_videos(self, rid: int = 188) -> list[dict]:
            return []

    settings = load_settings()
    rules = load_anchor_rules()
    db = StorageDB(tmp_path / "cand_test.db")
    seed_file = tmp_path / "seeds.txt"
    seed_file.write_text("BV1SeedFromFile01\n", encoding="utf-8")
    settings["storage"]["seeds_file"] = str(seed_file)

    sampler = ProbeSampler(settings=settings, rules_cfg=rules, db=db, client=DummyBiliClient())  # type: ignore[arg-type]

    # Case A: Explicit `--bvid` passed -> ONLY crawl that 1 video, do NOT pad with seeds.txt or popular!
    cands_explicit = sampler.collect_candidate_videos(max_candidates=20, extra_bvids=["BV1Explicit01"])
    assert len(cands_explicit) == 1
    assert cands_explicit[0]["bvid"] == "BV1Explicit01"

    # Case B: No `--bvid` passed -> read `seeds.txt` AND pad with popular up to max_candidates=4
    cands_default = sampler.collect_candidate_videos(max_candidates=4, extra_bvids=None)
    assert len(cands_default) == 4
    assert cands_default[0]["bvid"] == "BV1SeedFromFile01"
    assert cands_default[1]["bvid"] == "BV1Pop00"


def test_dedup_and_delete_workflow(tmp_path: Path) -> None:
    rules = load_anchor_rules()
    db = StorageDB(tmp_path / "dedup_test.db")
    cleaner = TextCleaner(rules)
    masker = StructuralMasker(rules)
    judge = AnchorJudge(rules)

    populate_synthetic_dataset(db, cleaner, masker, judge)

    # Insert duplicate comments, repetitive spam, and a false-positive human summon command
    extra_noisy = [
        CommentRecord(
            rpid=990001,
            bvid="BV1WhaleTech01",
            aid=100001,
            mid=1,
            uname="刷屏号A",
            user_level=4,
            like_count=0,
            ctime=100,
            raw_content="公平对待哈基米❗️补偿哈基米缺少的相关营业❗️拒绝敷衍运营❗",
            clean_content="公平对待哈基米❗️补偿哈基米缺少的相关营业❗️拒绝敷衍运营❗",
            masked_content="",
            label=-1,
        ),
        CommentRecord(
            rpid=990002,
            bvid="BV1WhaleTech01",
            aid=100001,
            mid=2,
            uname="刷屏号B",
            user_level=4,
            like_count=1,
            ctime=101,
            raw_content="公平对待哈基米❗️补偿哈基米缺少的相关营业❗️拒绝敷衍运营❗。",
            clean_content="公平对待哈基米❗️补偿哈基米缺少的相关营业❗️拒绝敷衍运营❗。",
            masked_content="",
            label=-1,
        ),
        CommentRecord(
            rpid=990003,
            bvid="BV1WhaleTech01",
            aid=100001,
            mid=3,
            uname="刷屏水军号",
            user_level=5,
            like_count=0,
            ctime=102,
            raw_content="哈基米猫老大 哈基米猫老大 哈基米猫老大 哈基米猫老大 哈基米猫老大",
            clean_content="哈基米猫老大 哈基米猫老大 哈基米猫老大 哈基米猫老大 哈基米猫老大",
            masked_content="",
            label=-1,
        ),
        CommentRecord(
            rpid=990004,
            bvid="BV1WhaleTech01",
            aid=100001,
            mid=4,
            uname="普通人类主人",
            user_level=5,
            like_count=0,
            ctime=103,
            raw_content="@普通人类的大肥鱼 总结一下这个视频",
            clean_content="总结一下这个视频",
            masked_content="",
            label=1,
            label_source="anchor_self_expose",
            reviewed=0,
        ),
    ]
    db.upsert_comments(extra_noisy)

    scan = db.scan_duplicates_and_spam(cleaner=cleaner, judge=judge)
    assert len(scan["duplicate_rpids"]) == 1  # One of 990001/990002 is marked redundant
    assert 990003 in scan["repetitive_spam_rpids"]
    assert 990004 in scan["summon_fp_rpids"]

    res = db.execute_cleanup_and_reclean(cleaner=cleaner, masker=masker, judge=judge)
    assert res["deleted_total"] >= 3
    assert db.get_comment_by_rpid(990003) is None
    assert db.get_comment_by_rpid(990004) is None
    # One copy of the duplicate pair (990002 with higher likes) survives
    assert db.get_comment_by_rpid(990002) is not None
    assert db.get_comment_by_rpid(990001) is None

    # Test physical deletion by rpid
    del_cnt = db.delete_comments(rpids=[990002])
    assert del_cnt == 1
    assert db.get_comment_by_rpid(990002) is None


def test_rhetoric_score_and_report_exports(tmp_path: Path) -> None:
    import numpy as np

    from src.detector.evaluator import AblationEvaluator
    from src.detector.knn_scorer import ContrastiveKNNScorer
    from src.detector.reporter import (
        export_cv_predictions_csv,
        export_evaluation_markdown,
        export_gray_predictions_csv,
    )
    from src.detector.vector_pool import DynamicDualVectorPool
    from src.preprocessing.cleaner import compute_ai_rhetoric_score

    # Verify rhetoric score separates bot-style prose from casual human comments
    ai_text = "改按钮颜色那段最扎。不过翻完这一千多条我停了一下——满屏「五条我全中」，跟我这句一个毛病。"
    human_text = "笑死我了哈哈哈哈"
    assert compute_ai_rhetoric_score(ai_text) >= 0.65
    assert compute_ai_rhetoric_score(human_text) == 0.0

    rng = np.random.default_rng(123)
    dim = 32
    pool = DynamicDualVectorPool(store_dir=tmp_path / "vec_report", capacity=50, dim=dim)
    pos_s = rng.normal(loc=0.5, scale=0.1, size=(8, dim)).astype(np.float32)
    neg_s = rng.normal(loc=-0.5, scale=0.1, size=(8, dim)).astype(np.float32)
    pos_s /= np.linalg.norm(pos_s, axis=1, keepdims=True)
    neg_s /= np.linalg.norm(neg_s, axis=1, keepdims=True)

    pos_meta = [
        {"rpid": 100 + i, "bvid": "BV1Test", "uname": f"pos_{i}", "clean_content": ai_text, "masked_content": ai_text, "features": {"s_rhetoric": 0.8}}
        for i in range(8)
    ]
    neg_meta = [
        {"rpid": 200 + i, "bvid": "BV1Test", "uname": f"neg_{i}", "clean_content": human_text, "masked_content": human_text, "features": {"s_rhetoric": 0.0}}
        for i in range(8)
    ]
    pool.push_positive_batch(pos_s, pos_s, pos_meta)
    pool.push_negative_batch(neg_s, neg_s, neg_meta)

    evaluator = AblationEvaluator(pool=pool, top_k=3, alpha=0.85)
    metrics = evaluator.run_ablation_suite(update_pool_calibration=True)
    scorer = ContrastiveKNNScorer(pool=pool)
    bd = scorer.score_single(struct_vec=pos_s[0], content_vec=pos_s[0], features={"s_rhetoric": 0.8}, rpid=999)

    gray_items = [
        {
            "rpid": 999,
            "bvid": "BV1Test",
            "video_title": "Test Video",
            "uname": "incognito_whale",
            "user_level": 2,
            "like_count": 1,
            "clean_content": ai_text,
            "masked_content": ai_text,
            "raw_content": ai_text,
            "breakdown": bd,
        }
    ]

    md_path = export_evaluation_markdown(
        metrics_list=metrics,
        cv_predictions=evaluator.last_cv_predictions,
        gray_items=gray_items,
        calibration=pool.calibrated_params,
        pool_stats={"pos_size": pool.pos_size, "neg_size": pool.neg_size},
        output_path=tmp_path / "evaluation_report.md",
    )
    cv_csv = export_cv_predictions_csv(evaluator.last_cv_predictions, tmp_path / "cv_predictions.csv")
    gray_csv = export_gray_predictions_csv(gray_items, tmp_path / "gray_predictions.csv")

    assert md_path.exists() and "留一法交叉验证" in md_path.read_text(encoding="utf-8")
    assert cv_csv.exists()
    assert gray_csv.exists()


def test_shared_video_context_cache_and_batch_knn_scoring(tmp_path: Path) -> None:
    from src.embedding.teacher_encoder import TeacherDualViewEncoder
    from src.storage import CommentRecord, VideoRecord

    rng = np.random.default_rng(77)
    dim = 384

    class MockEncoder(TeacherDualViewEncoder):
        def __init__(self, cache_dir: Path) -> None:
            super().__init__({"teacher_dim": dim}, cache_dir=cache_dir)
            self.doc_encode_calls = 0
            self.encoded_doc_count = 0

        def encode_documents(self, doc_texts: list[str], on_batch_done=None) -> np.ndarray:  # type: ignore[override]
            self.doc_encode_calls += 1
            self.encoded_doc_count += len(doc_texts)
            vecs = rng.normal(0, 1, size=(len(doc_texts), dim)).astype(np.float32)
            vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
            if on_batch_done:
                on_batch_done(len(doc_texts), len(doc_texts))
            return vecs

    v1 = VideoRecord(
        bvid="BV1Shared01",
        aid=101,
        title="测试共享视频向量",
        desc="同一视频下的所有评论应当共用同一个视频标题简介与字幕向量。",
        tags=["科技", "AI"],
        subtitle_text="第一段字幕内容，介绍背景与核心痛点。" * 10 + "第二段字幕内容，给出详细实验结论。" * 10,
    )
    comments = [
        CommentRecord(
            rpid=5000 + i,
            bvid="BV1Shared01",
            aid=101,
            mid=i,
            uname=f"user_{i}",
            user_level=5,
            like_count=i,
            ctime=1000 + i,
            raw_content=f"评论内容 {i}，非常详尽的总结分析。",
            clean_content=f"评论内容 {i}，非常详尽的总结分析。",
            masked_content=f"[N] {i}，非常详尽的总结分析。",
        )
        for i in range(10)
    ]

    enc = MockEncoder(cache_dir=tmp_path / "v_cache")
    # 1. Encode video context once for all 10 comments
    ctxs, hits1, enc1 = enc.encode_video_contexts_batch([v1])
    assert hits1 == 0 and enc1 == 1
    assert enc.doc_encode_calls == 1

    # 2. Second call hits in-memory cache with 0 model calls
    ctxs2, hits2, enc2 = enc.encode_video_contexts_batch([v1])
    assert hits2 == 1 and enc2 == 0
    assert enc.doc_encode_calls == 1

    # 3. Reload from disk into a fresh encoder instance -> hits disk cache with 0 model calls
    enc_reloaded = MockEncoder(cache_dir=tmp_path / "v_cache")
    ctxs3, hits3, enc3 = enc_reloaded.encode_video_contexts_batch([v1])
    assert hits3 == 1 and enc3 == 0
    assert enc_reloaded.doc_encode_calls == 0

    # 4. All 10 comments share the single `VideoContextVectors`
    fake_content_vecs = rng.normal(0, 1, size=(10, dim)).astype(np.float32)
    fake_content_vecs /= np.linalg.norm(fake_content_vecs, axis=1, keepdims=True)
    feats = enc_reloaded.compute_video_coupling_features(ctxs3["BV1Shared01"], comments, fake_content_vecs)
    assert len(feats) == 10
    assert all(f["has_subtitle"] == 1.0 and -1.0 <= f["s_meta"] <= 1.0 for f in feats)

    # 5. Verify `score_batch` matches `score_single` on `ContrastiveKNNScorer`
    pool = DynamicDualVectorPool(store_dir=tmp_path / "pool_batch", capacity=20, dim=64)
    p_s = rng.normal(0.4, 0.2, size=(6, 64)).astype(np.float32)
    p_s /= np.linalg.norm(p_s, axis=1, keepdims=True)
    n_s = rng.normal(-0.4, 0.2, size=(6, 64)).astype(np.float32)
    n_s /= np.linalg.norm(n_s, axis=1, keepdims=True)
    pool.push_positive_batch(p_s, p_s, [{"rpid": i + 1, "clean_content": f"p{i}", "masked_content": f"p{i}"} for i in range(6)])
    pool.push_negative_batch(n_s, n_s, [{"rpid": i + 101, "clean_content": f"n{i}", "masked_content": f"n{i}"} for i in range(6)])

    scorer = ContrastiveKNNScorer(pool=pool)
    q_s = rng.normal(0, 1, size=(5, 64)).astype(np.float32)
    q_s /= np.linalg.norm(q_s, axis=1, keepdims=True)
    q_feats = [{"s_meta": 0.5, "s_sub_global": 0.4, "s_rhetoric": 0.35, "s_punct": 0.8, "has_subtitle": 1.0} for _ in range(5)]
    q_rpids = [1, 2, 101, 998, 999]

    batch_res = scorer.score_batch(q_s, q_s, q_feats, q_rpids, exclude_self_rpid=True)
    for i in range(5):
        single_res = scorer.score_single(
            struct_vec=q_s[i],
            content_vec=q_s[i],
            features=q_feats[i],
            rpid=q_rpids[i],
            exclude_self_rpid=True,
        )
        assert abs(batch_res[i].final_score - single_res.final_score) < 1e-4
        assert batch_res[i].is_ai == single_res.is_ai


def test_m2v_dual_view_encoder_and_cache(tmp_path: Path) -> None:
    import json

    from safetensors.numpy import save_file

    from src.embedding import Model2VecDualViewEncoder, create_encoder
    from src.storage import VideoRecord

    m2v_dir = tmp_path / "m2v"
    m2v_dir.mkdir()
    dim = 32
    tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[", "]", "n", "这", "是", "测", "试", "视", "频", "总", "结", "的"]
    vocab = {t: i for i, t in enumerate(tokens)}
    rng = np.random.default_rng(7)
    emb = rng.normal(0.0, 1.0, size=(len(vocab), dim)).astype(np.float16)
    save_file({"embeddings": emb}, str(m2v_dir / "model.safetensors"))
    (m2v_dir / "tokenizer.json").write_text(
        json.dumps(
            {
                "version": "1.0",
                "normalizer": {
                    "type": "BertNormalizer",
                    "clean_text": True,
                    "handle_chinese_chars": True,
                    "strip_accents": None,
                    "lowercase": True,
                },
                "pre_tokenizer": {"type": "BertPreTokenizer"},
                "model": {
                    "type": "WordPiece",
                    "unk_token": "[UNK]",
                    "continuing_subword_prefix": "##",
                    "max_input_chars_per_word": 100,
                    "vocab": vocab,
                },
            }
        ),
        encoding="utf-8",
    )
    (m2v_dir / "config.json").write_text(
        json.dumps({"model_type": "model2vec", "hidden_dim": dim, "normalize": True}),
        encoding="utf-8",
    )

    cache_dir = tmp_path / "m2v_cache"
    enc = create_encoder("m2v", {"m2v_local_dir": str(m2v_dir), "m2v_dim": dim}, cache_dir=cache_dir)
    assert isinstance(enc, Model2VecDualViewEncoder)
    assert enc.device == "cpu"

    s_vecs = enc.encode_structural_view(["[N]的总结", "这是测试"])
    c_vecs = enc.encode_content_queries(["视频的总结", "这是测试"])
    assert s_vecs.shape == (2, dim)
    assert c_vecs.shape == (2, dim)
    assert np.allclose(np.linalg.norm(s_vecs, axis=1), 1.0, atol=1e-5)

    vid = VideoRecord(
        bvid="BV1M2VTest01",
        aid=123456,
        title="测试视频标题",
        desc="测试描述",
        subtitle_text="这是测试总结。这是视频内容。",
    )
    ctxs, hits, encoded = enc.encode_video_contexts_batch([vid])
    assert hits == 0 and encoded == 1
    assert (cache_dir / "video_context_cache_m2v.npz").exists()

    enc2 = create_encoder("m2v", {"m2v_local_dir": str(m2v_dir), "m2v_dim": dim}, cache_dir=cache_dir)
    _, hits2, encoded2 = enc2.encode_video_contexts_batch([vid])
    assert hits2 == 1 and encoded2 == 0


def test_teacher_encoder_config_and_dynamic_pool_dim(tmp_path: Path) -> None:
    import pytest

    from src.embedding import TeacherDualViewEncoder, create_encoder

    # 1. `teacher` & `transformers` aliases resolve to config-driven TeacherDualViewEncoder
    enc = create_encoder(
        "teacher",
        {
            "teacher_model_name_or_path": "",
            "teacher_pooling": "mean",
            "teacher_dim": 768,
        },
    )
    assert isinstance(enc, TeacherDualViewEncoder)
    assert enc.dim == 768
    assert enc.pooling_cfg == "mean"

    enc_alias = create_encoder(
        "transformers",
        {"model_name_or_path": "custom/encoder-model", "pooling": "cls"},
    )
    assert isinstance(enc_alias, TeacherDualViewEncoder)
    assert enc_alias.model_name == "custom/encoder-model"
    assert enc_alias.pooling_cfg == "cls"

    # Empty texts should return empty (0, dim) without triggering model download
    empty_vecs = enc.encode_texts([])
    assert empty_vecs.shape == (0, 768)

    # Attempting actual inference without a configured model name must raise ValueError cleanly
    with pytest.raises(ValueError, match="teacher_model_name_or_path"):
        enc._ensure_loaded()

    with pytest.raises(ValueError, match="teacher_pooling"):
        TeacherDualViewEncoder({"teacher_pooling": "invalid_mode"})

    # 2. DynamicDualVectorPool adapts dynamically to arbitrary vector dimensions
    rng = np.random.default_rng(99)
    dyn_dim = 768
    pool_dir = tmp_path / "dyn_pool"
    pool = DynamicDualVectorPool(store_dir=pool_dir, capacity=10, dim=None)
    assert pool.dim == 0

    pos_vecs = rng.normal(0, 1, size=(3, dyn_dim)).astype(np.float32)
    neg_vecs = rng.normal(0, 1, size=(2, dyn_dim)).astype(np.float32)
    pool.push_positive_batch(
        pos_vecs,
        pos_vecs,
        [{"rpid": i + 1, "clean_content": f"p{i}", "masked_content": f"p{i}"} for i in range(3)],
    )
    assert pool.dim == dyn_dim
    pool.push_negative_batch(
        neg_vecs,
        neg_vecs,
        [{"rpid": i + 10, "clean_content": f"n{i}", "masked_content": f"n{i}"} for i in range(2)],
    )
    pool.save()

    reloaded = DynamicDualVectorPool(store_dir=pool_dir, capacity=10, dim=None)
    assert reloaded.dim == dyn_dim
    assert reloaded.pos_size == 3 and reloaded.neg_size == 2

    # Mismatched dimension on populated pool raises ValueError
    wrong_dim = np.zeros((1, 256), dtype=np.float32)
    with pytest.raises(ValueError, match="dimension mismatch"):
        reloaded.push_positive_batch(
            wrong_dim,
            wrong_dim,
            [{"rpid": 999, "clean_content": "bad", "masked_content": "bad"}],
        )


def test_load_settings_requires_config_file_without_example_fallback(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    import sys

    import pytest

    import src.cli as cli_mod
    import src.config as config_mod

    missing_default = tmp_path / "missing_settings.yaml"
    monkeypatch.setattr(config_mod, "DEFAULT_SETTINGS_PATH", missing_default)

    # 1. Default call (`path=None`) must raise FileNotFoundError instead of falling back to settings.example.yaml
    with pytest.raises(FileNotFoundError, match="settings.example.yaml"):
        config_mod.load_settings()

    # 2. Explicit `DEFAULT_SETTINGS_PATH` must also raise FileNotFoundError
    with pytest.raises(FileNotFoundError, match="settings.example.yaml"):
        config_mod.load_settings(missing_default)

    # 3. Custom missing path raises FileNotFoundError
    with pytest.raises(FileNotFoundError, match="Configuration file not found"):
        config_mod.load_settings(tmp_path / "other.yaml")

    # 4. Valid YAML file loads and respects env var overrides
    valid_cfg = tmp_path / "settings.yaml"
    valid_cfg.write_text("bilibili:\n  cookie: \"from_yaml\"\ndetector:\n  top_k: 7\n", encoding="utf-8")
    monkeypatch.setenv("BILI_COOKIE", "from_env")
    monkeypatch.setenv("BILI_SESSDATA", "env_sess")
    loaded = config_mod.load_settings(valid_cfg)
    assert loaded["detector"]["top_k"] == 7
    assert loaded["bilibili"]["cookie"] == "from_env"
    assert loaded["bilibili"]["sessdata"] == "env_sess"

    # 5. CLI `main()` exits cleanly with code 1 and prints readable error when config/settings.yaml is missing
    monkeypatch.setattr(sys, "argv", ["bili-whale-filter", "dedup", "--scan-only"])
    with pytest.raises(SystemExit) as exc_info:
        cli_mod.main()
    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert "settings.example.yaml" in captured.out


def test_per_video_pool_cap_author_diversity_and_cli_build_pool(tmp_path: Path, monkeypatch) -> None:
    import json
    import sys

    from safetensors.numpy import save_file

    import src.cli as cli_mod
    import src.config as config_mod
    from src.detector.vector_pool import (
        DynamicDualVectorPool,
        resolve_per_video_limits,
        select_balanced_comments_per_video,
    )
    from src.storage import CommentRecord, StorageDB, VideoRecord

    # 1. Selection prioritizes reviewed=1, then round-robins across authors (mid)
    items = [
        # Author 101 has 3 unreviewed comments with huge likes
        CommentRecord(rpid=1, bvid="BV1A", aid=1, mid=101, uname="spam_bot", user_level=2, like_count=500, ctime=100, raw_content="u1", reviewed=0, label=1),
        CommentRecord(rpid=2, bvid="BV1A", aid=1, mid=101, uname="spam_bot", user_level=2, like_count=400, ctime=101, raw_content="u2", reviewed=0, label=1),
        CommentRecord(rpid=3, bvid="BV1A", aid=1, mid=101, uname="spam_bot", user_level=2, like_count=300, ctime=102, raw_content="u3", reviewed=0, label=1),
        # Author 102 has 2 reviewed=1 comments with modest likes
        CommentRecord(rpid=4, bvid="BV1A", aid=1, mid=102, uname="rev_bot_a", user_level=2, like_count=5, ctime=103, raw_content="r1", reviewed=1, label=1),
        CommentRecord(rpid=5, bvid="BV1A", aid=1, mid=102, uname="rev_bot_a", user_level=2, like_count=1, ctime=104, raw_content="r2", reviewed=1, label=1),
        # Author 103 has 1 unreviewed comment with low likes
        CommentRecord(rpid=6, bvid="BV1A", aid=1, mid=103, uname="other_bot", user_level=2, like_count=10, ctime=105, raw_content="o1", reviewed=0, label=1),
        # Author 104 has 1 reviewed=1 comment with 0 likes
        CommentRecord(rpid=7, bvid="BV1A", aid=1, mid=104, uname="rev_bot_b", user_level=2, like_count=0, ctime=106, raw_content="r3", reviewed=1, label=1),
    ]
    picked = select_balanced_comments_per_video(items, max_per_video=4)
    picked_rpids = [c.rpid for c in picked]
    # Tier reviewed=1 takes all 3 (rpids 4, 5, 7); remaining 1 slot goes to top unreviewed author (rpid 1), preserving input order
    assert picked_rpids == [1, 4, 5, 7]

    # When 5 slots allowed, author 103 (0 previous picks) beats author 101's 2nd comment (400 likes)
    picked5 = select_balanced_comments_per_video(items, max_per_video=5)
    assert [c.rpid for c in picked5] == [1, 4, 5, 6, 7]

    # 2. DynamicDualVectorPool._fifo_merge enforces per-video cap across incremental pushes
    rng = np.random.default_rng(7)
    dim = 16
    pool = DynamicDualVectorPool(
        store_dir=tmp_path / "inc_pool",
        capacity=10,
        dim=dim,
        max_pos_per_video=3,
        max_neg_per_video=2,
    )
    vecs1 = rng.normal(0, 1, size=(5, dim)).astype(np.float32)
    meta1 = [
        {"rpid": 100 + i, "bvid": "BV1Cap", "mid": 200 + i, "uname": f"u{i}", "like_count": i, "ctime": i, "reviewed": 0, "clean_content": f"c{i}", "masked_content": f"c{i}"}
        for i in range(5)
    ]
    pool.push_positive_batch(vecs1, vecs1, meta1)
    assert pool.pos_size == 3
    assert {m["rpid"] for m in pool.pos_meta} == {102, 103, 104}

    # Incremental push of 2 reviewed=1 items for the same BV1Cap replaces older unreviewed items
    vecs2 = rng.normal(0, 1, size=(2, dim)).astype(np.float32)
    meta2 = [
        {"rpid": 201, "bvid": "BV1Cap", "mid": 301, "uname": "r1", "like_count": 0, "ctime": 10, "reviewed": 1, "clean_content": "cr1", "masked_content": "cr1"},
        {"rpid": 202, "bvid": "BV1Cap", "mid": 302, "uname": "r2", "like_count": 0, "ctime": 11, "reviewed": 1, "clean_content": "cr2", "masked_content": "cr2"},
    ]
    pool.push_positive_batch(vecs2, vecs2, meta2)
    assert pool.pos_size == 3
    assert {m["rpid"] for m in pool.pos_meta} == {104, 201, 202}
    assert resolve_per_video_limits({"max_pos_per_video": 0, "max_neg_per_video": None}) == (None, None)

    # 3. End-to-end `cmd_build_pool`: per-video cap + newest-video FIFO retention + full DB feature writeback
    m2v_dir = tmp_path / "m2v"
    m2v_dir.mkdir()
    m2v_dim = 16
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "总": 4, "结": 5, "哈": 6}
    save_file({"embeddings": rng.normal(0, 1, size=(len(vocab), m2v_dim)).astype(np.float16)}, str(m2v_dir / "model.safetensors"))
    (m2v_dir / "tokenizer.json").write_text(
        json.dumps(
            {
                "version": "1.0",
                "normalizer": {
                    "type": "BertNormalizer",
                    "clean_text": True,
                    "handle_chinese_chars": True,
                    "strip_accents": None,
                    "lowercase": True,
                },
                "pre_tokenizer": {"type": "BertPreTokenizer"},
                "model": {
                    "type": "WordPiece",
                    "unk_token": "[UNK]",
                    "continuing_subword_prefix": "##",
                    "max_input_chars_per_word": 100,
                    "vocab": vocab,
                },
            }
        ),
        encoding="utf-8",
    )
    (m2v_dir / "config.json").write_text(
        json.dumps({"model_type": "model2vec", "hidden_dim": m2v_dim, "normalize": True}),
        encoding="utf-8",
    )

    db_path = tmp_path / "cli_cap.db"
    store_root = tmp_path / "vec_root"
    db = StorageDB(db_path)
    db.upsert_video(VideoRecord(bvid="BV1OldMega", aid=1, title="老热门视频", crawled_at=100, infected=True))
    db.upsert_video(VideoRecord(bvid="BV1MidVid", aid=2, title="中期视频", crawled_at=200, infected=True))
    db.upsert_video(VideoRecord(bvid="BV1NewVid", aid=3, title="最新视频", crawled_at=300, infected=True))

    db_comments: list[CommentRecord] = []
    # BV1OldMega: 8 pos (mix same mid), 8 neg, 2 gray
    for i in range(8):
        db_comments.append(CommentRecord(rpid=1000 + i, bvid="BV1OldMega", aid=1, mid=500 + (i % 3), uname=f"ai_old_{i%3}", user_level=2, like_count=i, ctime=1000 + i, raw_content=f"总结一下老视频要点第{i}条，逻辑非常清晰。", label=1, reviewed=1 if i == 0 else 0))
        db_comments.append(CommentRecord(rpid=2000 + i, bvid="BV1OldMega", aid=1, mid=600 + i, uname=f"hum_old_{i}", user_level=6, like_count=i * 10, ctime=2000 + i, raw_content=f"哈哈哈哈老视频第{i}条太真实了吧", label=0))
    for i in range(2):
        db_comments.append(CommentRecord(rpid=3000 + i, bvid="BV1OldMega", aid=1, mid=700 + i, uname=f"gray_{i}", user_level=3, like_count=0, ctime=3000 + i, raw_content=f"未标注测试评论第{i}条看看效果", label=-1))
    # BV1MidVid & BV1NewVid: 3 pos, 3 neg each
    for vid_idx, (bv, aid, base_t) in enumerate([("BV1MidVid", 2, 4000), ("BV1NewVid", 3, 5000)]):
        for i in range(3):
            db_comments.append(CommentRecord(rpid=base_t + 100 + i, bvid=bv, aid=aid, mid=800 + vid_idx * 10 + i, uname=f"ai_{bv}_{i}", user_level=2, like_count=i, ctime=base_t + i, raw_content=f"总结{bv}核心逻辑清晰干货满满第{i}条", label=1))
            db_comments.append(CommentRecord(rpid=base_t + 200 + i, bvid=bv, aid=aid, mid=900 + vid_idx * 10 + i, uname=f"hum_{bv}_{i}", user_level=6, like_count=i + 5, ctime=base_t + 50 + i, raw_content=f"真牛啊{bv}这段笑死我了第{i}条", label=0))
    db.upsert_comments(db_comments)

    cfg_path = tmp_path / "settings.yaml"
    cfg_path.write_text(
        f"""
embedding:
  backend: "m2v"
  m2v_local_dir: "{m2v_dir.as_posix()}"
  m2v_dim: {m2v_dim}
detector:
  pool_capacity: 7
  max_pos_per_video: 3
  max_neg_per_video: 3
storage:
  db_path: "{db_path.as_posix()}"
  vector_store_dir: "{store_root.as_posix()}"
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(config_mod, "DEFAULT_SETTINGS_PATH", cfg_path)
    monkeypatch.setattr(sys, "argv", ["bili-whale-filter", "build-pool"])
    cli_mod.main()

    built_pool = cli_mod.get_pool(config_mod.load_settings())
    # Total eligible pos = 3 (OldMega) + 3 (Mid) + 3 (New) = 9; capacity=7 keeps newest 7 -> all 3 New + 3 Mid + 1 OldMega
    assert built_pool.pos_size == 7
    assert built_pool.neg_size == 7
    pos_bvids = [m["bvid"] for m in built_pool.pos_meta]
    neg_bvids = [m["bvid"] for m in built_pool.neg_meta]
    assert pos_bvids.count("BV1NewVid") == 3
    assert pos_bvids.count("BV1MidVid") == 3
    assert pos_bvids.count("BV1OldMega") == 1
    assert neg_bvids.count("BV1NewVid") == 3
    assert neg_bvids.count("BV1MidVid") == 3
    assert neg_bvids.count("BV1OldMega") == 1
    # Gray comments remain uncapped
    assert len(built_pool.gray_meta) == 2
    # All DB comments (including unselected excess) still received updated features_json
    all_after = db.get_comments(exclude_discarded=True)
    assert all("s_meta" in c.features for c in all_after)

    # Re-run with higher pool_capacity=20 to verify per-video cap and shrinkage eviction directly
    cfg_path.write_text(
        f"""
embedding:
  backend: "m2v"
  m2v_local_dir: "{m2v_dir.as_posix()}"
  m2v_dim: {m2v_dim}
detector:
  pool_capacity: 20
  max_pos_per_video: 3
  max_neg_per_video: 3
storage:
  db_path: "{db_path.as_posix()}"
  vector_store_dir: "{store_root.as_posix()}"
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["bili-whale-filter", "build-pool"])
    cli_mod.main()
    built_pool_20 = cli_mod.get_pool(config_mod.load_settings())
    assert built_pool_20.pos_size == 9
    assert [m["bvid"] for m in built_pool_20.pos_meta].count("BV1OldMega") == 3

    # Tighter CLI override `--max-pos-per-video 2` evicts the 3rd OldMega entry from existing pool
    monkeypatch.setattr(
        sys,
        "argv",
        ["bili-whale-filter", "build-pool", "--max-pos-per-video", "2", "--max-neg-per-video", "2"],
    )
    cli_mod.main()
    built_pool_2 = cli_mod.get_pool(config_mod.load_settings())
    assert built_pool_2.pos_size == 6
    assert built_pool_2.neg_size == 6
    assert [m["bvid"] for m in built_pool_2.pos_meta].count("BV1OldMega") == 2
    assert [m["bvid"] for m in built_pool_2.pos_meta].count("BV1NewVid") == 2
    assert [m["bvid"] for m in built_pool_2.pos_meta].count("BV1MidVid") == 2


def test_knn_max_neighbors_per_video_limit(tmp_path: Path) -> None:
    from src.detector.evaluator import AblationEvaluator
    from src.detector.knn_scorer import ContrastiveKNNScorer
    from src.detector.vector_pool import (
        DynamicDualVectorPool,
        resolve_max_neighbors_per_video,
        topk_mean_from_sim_matrix,
    )

    # 1. Direct matrix helper: BV1A has 4 top scores, BV1B has 3 lower scores; k=4 with cap=2 takes 2 from BV1A + 2 from BV1B
    sims = np.array([[0.95, 0.94, 0.93, 0.92, 0.70, 0.60, 0.50]], dtype=np.float32)
    bvids = ["BV1A", "BV1A", "BV1A", "BV1A", "BV1B", "BV1B", "BV1B"]

    capped_mean, capped_idx = topk_mean_from_sim_matrix(
        sims, k=4, pool_bvids=bvids, max_per_video=2, return_top_indices=4
    )
    assert capped_idx == [[0, 1, 4, 5]]
    assert np.isclose(capped_mean[0], (0.95 + 0.94 + 0.70 + 0.60) / 4.0, atol=1e-5)

    # Strict cap without backfill when fewer distinct videos exist than k
    only_one_vid = np.array([[0.90, 0.80, 0.70]], dtype=np.float32)
    strict_mean, strict_idx = topk_mean_from_sim_matrix(
        only_one_vid, k=5, pool_bvids=["BV1A", "BV1A", "BV1A"], max_per_video=2, return_top_indices=5
    )
    assert strict_idx == [[0, 1]]
    assert np.isclose(strict_mean[0], 0.85, atol=1e-5)

    # 0 or None disables per-video neighbor cap
    uncapped_mean, _ = topk_mean_from_sim_matrix(sims, k=4, pool_bvids=bvids, max_per_video=0)
    assert np.isclose(uncapped_mean[0], (0.95 + 0.94 + 0.93 + 0.92) / 4.0, atol=1e-5)

    assert resolve_max_neighbors_per_video({}) == 2
    assert resolve_max_neighbors_per_video({"max_neighbors_per_video": 0}) is None
    assert resolve_max_neighbors_per_video({"max_neighbors_per_video": 3}, {"max_neighbors_per_video": 2}) == 2

    # 2. End-to-end ContrastiveKNNScorer (single & batch parity) and AblationEvaluator respect cap=2
    dim = 16
    pool = DynamicDualVectorPool(store_dir=tmp_path / "nbr_cap_pool", capacity=20, dim=dim)
    # Construct orthogonal directions after mean centering: query aligns most with BV1Dom (4 copies), next with BV1Alt (3 copies)
    base_pos = np.zeros((7, dim), dtype=np.float32)
    for i in range(4):
        base_pos[i, 0] = 1.0
        base_pos[i, 1] = 0.05 * (4 - i)
    for i in range(4, 7):
        base_pos[i, 2] = 1.0
        base_pos[i, 0] = 0.4
        base_pos[i, 3] = 0.05 * (7 - i)
    base_pos /= np.linalg.norm(base_pos, axis=1, keepdims=True)

    base_neg = np.zeros((4, dim), dtype=np.float32)
    for i in range(4):
        base_neg[i, 4 + i] = 1.0
    pos_meta = [
        {"rpid": i + 1, "bvid": "BV1Dom" if i < 4 else "BV1Alt", "uname": f"p{i}", "clean_content": "c", "masked_content": "m", "features": {"has_subtitle": 0.0}}
        for i in range(7)
    ]
    neg_meta = [
        {"rpid": 100 + i, "bvid": f"BV1Neg{i // 2}", "uname": f"n{i}", "clean_content": "c", "masked_content": "m", "features": {"has_subtitle": 0.0}}
        for i in range(4)
    ]
    pool.push_positive_batch(base_pos, base_pos, pos_meta)
    pool.push_negative_batch(base_neg, base_neg, neg_meta)

    ev = AblationEvaluator(pool=pool, top_k=4, alpha=0.85, max_neighbors_per_video=2)
    ev.run_ablation_suite(update_pool_calibration=True)
    assert pool.calibrated_params["max_neighbors_per_video"] == 2

    q_vec = base_pos[0].copy()
    scorer_capped = ContrastiveKNNScorer(pool=pool, det_cfg={"top_k": 4, "max_neighbors_per_video": 2})
    bd_capped_single = scorer_capped.score_single(q_vec, {"has_subtitle": 0.0}, rpid=9999)
    bd_capped_batch = scorer_capped.score_batch(q_vec[None, :], None, [{"has_subtitle": 0.0}], [9999], return_neighbors=True)[0]
    assert bd_capped_single.sim_pos == bd_capped_batch.sim_pos
    assert bd_capped_single.final_score == bd_capped_batch.final_score
    # Nearest 3 returned samples must contain at most 2 from BV1Dom and include BV1Alt
    dom_count = sum(1 for n in bd_capped_single.nearest_pos_samples if n["bvid"] == "BV1Dom")
    assert dom_count == 2
    assert any(n["bvid"] == "BV1Alt" for n in bd_capped_single.nearest_pos_samples)

    # Compare against uncapped scorer (same top_k=4, max_neighbors_per_video=0): uncapped takes all 4 from BV1Dom, yielding higher sim_pos
    pool.calibrated_params["max_neighbors_per_video"] = 0
    scorer_uncapped = ContrastiveKNNScorer(pool=pool, det_cfg={"top_k": 4, "max_neighbors_per_video": 0})
    bd_uncapped = scorer_uncapped.score_single(q_vec, {"has_subtitle": 0.0}, rpid=9999)
    assert all(n["bvid"] == "BV1Dom" for n in bd_uncapped.nearest_pos_samples)
    assert bd_uncapped.sim_pos > bd_capped_single.sim_pos


def test_empty_string_config_fallback_and_configurable_rules(tmp_path: Path) -> None:
    """Verify M-01 empty-string fallbacks, W-01 externalized rules, and M-02 distillation inspection."""
    from scripts.distill_model import inspect_sentence_transformer_pipeline
    from src.embedding.m2v_encoder import Model2VecDualViewEncoder
    from src.preprocessing.cleaner import compute_ai_rhetoric_score

    # 1. Empty strings from settings.example.yaml must cleanly fall back to defaults
    enc = Model2VecDualViewEncoder(
        {"m2v_local_dir": "", "m2v_model_name_or_path": ""},
        cache_dir=tmp_path,
    )
    assert enc.local_dir_cfg == Model2VecDualViewEncoder.DEFAULT_LOCAL_DIR
    assert enc.repo_id == Model2VecDualViewEncoder.DEFAULT_REPO_ID
    assert enc.model_name == Model2VecDualViewEncoder.DEFAULT_REPO_ID

    # Custom local model dir must get an isolated model_name fingerprint
    custom_dir = tmp_path / "custom_m2v"
    custom_dir.mkdir()
    (custom_dir / "model.safetensors").write_bytes(b"stub")
    (custom_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    enc_custom = Model2VecDualViewEncoder(
        {"m2v_local_dir": str(custom_dir), "m2v_model_name_or_path": ""},
        cache_dir=tmp_path,
    )
    assert str(custom_dir) in enc_custom.model_name

    # 2. Custom anchor_rules.json overrides persona cleaning, rhetoric scoring, and summon fallback
    custom_rules = {
        "anchor_positive_rules": {
            "nickname_regex": [],
            "explicit_self_expose_regex": [],
            "human_summon_exclude_regex": [],
            "human_summon_fallback": {
                "mentioned_name_keywords": ["机甲"],
                "self_expose_exclude_regex": "(本机甲)",
            },
        },
        "anti_shortcut_cleaning": {
            "persona_paren_regex": r"\[自定义人设\]",
            "leading_salutation_regex": r"^队长[，,：:\s]+",
            "trailing_particle_regex": r"哔哔\s*$",
        },
        "rhetoric_scoring": {
            "ai_rhetoric_regex": r"(自定义修辞词)",
            "ai_tropes_regex": r"(自定义人设梗)",
        },
    }
    custom_cleaner = TextCleaner(custom_rules)
    assert custom_cleaner.clean("[自定义人设]队长，今天天气不错哔哔") == "今天天气不错"
    assert compute_ai_rhetoric_score("这句包含自定义修辞词和自定义人设梗", rules_cfg=custom_rules) == 0.7
    custom_judge = AnchorJudge(custom_rules)
    assert custom_judge.is_human_summon_command("路人", "@机甲助手 看看这段") is True
    assert custom_judge.is_human_summon_command("路人", "@普通朋友 看看这段") is False

    # 3. Distillation pipeline inspector supports both plain encoders (0 Dense) and Dense-projected models
    class _FakeTransformer:
        def __init__(self) -> None:
            self.auto_model = object()

    class _FakePooling:
        def __init__(self, *, mean: bool = True, cls: bool = False, last: bool = False) -> None:
            self.pooling_mode_mean_tokens = mean
            self.pooling_mode_cls_token = cls
            self.pooling_mode_lasttoken = last

    class _FakeDense:
        def __init__(self) -> None:
            self.linear = object()

    plain_tr = _FakeTransformer()
    auto_m, proj_mods, pool_mode = inspect_sentence_transformer_pipeline(
        [plain_tr, _FakePooling(mean=False, cls=True)]
    )
    assert auto_m is plain_tr.auto_model
    assert proj_mods == []
    assert pool_mode == "cls"

    dense_tr = _FakeTransformer()
    dense_mod = _FakeDense()
    auto_m2, proj_mods2, pool_mode2 = inspect_sentence_transformer_pipeline(
        [dense_tr, _FakePooling(mean=True), dense_mod]
    )
    assert auto_m2 is dense_tr.auto_model
    assert proj_mods2 == [dense_mod]
    assert pool_mode2 == "mean"



