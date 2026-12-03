"""CI-safe tests for pure-JSON asset export, Node.js numerical parity (<1e-5), and desensitization."""

from __future__ import annotations

import gzip
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from scripts.build_userscript_bundle import _scrub_for_public_corpus, build_userscript_bundle
from src.config import load_anchor_rules
from src.detector.edge_v1 import (
    apply_mean_centering,
    apply_num_mask,
    compute_cluster_eff_len,
    extract_cluster_char_set,
    preprocess_char_atom_num,
    score_pass1_v1_from_metadata,
    score_pass2_window_v1_from_metadata,
)
from src.embedding.base import build_video_meta_text
from src.embedding.wordpiece import encode_with_wordpiece_f32
from src.preprocessing.cleaner import (
    TextCleaner,
    compute_ai_rhetoric_score,
    compute_punctuation_norm_score,
)
from src.preprocessing.masker import StructuralMasker
from src.review import import_userscript_feedback
from src.rules.anchor import AnchorJudge
from src.storage import CommentRecord, StorageDB, VideoRecord
from tests.synthetic_data import populate_synthetic_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
JS_PATH = PROJECT_ROOT / "userscript" / "bili-whale-filter.user.js"
RULES_PATH = PROJECT_ROOT / "config" / "anchor_rules.json"


def _build_synthetic_f16_model(model_dir: Path, dim: int = 32) -> tuple[Path, dict[str, int], np.ndarray]:
    """Create a minimal deterministic F16 model.safetensors + tokenizer.json for offline tests."""
    model_dir.mkdir(parents=True, exist_ok=True)
    tokens = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
        "[", "]", "n", "e",
        "的", "了", "是", "这", "个", "视", "频", "总", "结", "如", "下",
        "总", "体", "逻", "辑", "非", "常", "清", "晰", "角", "度", "细", "节",
        "干", "货", "满", "水", "准", "很", "高", "大", "家", "怎", "么", "看",
        "卧", "槽", "转", "场", "帅", "炸", "真", "牛", "啊", "哈", "笑", "死",
        "我", "不", "得", "说", "层", "递", "进", "整", "值", "思", "考",
        "路", "线", "图", "技", "术", "算", "法", "复", "杂", "权", "衡",
        "up", "主", "肝", "久", "ai", "太", "强", "好", "棒", "喜", "欢",
        "固", "态", "电", "池", "硫", "化", "物", "量", "产", "时", "间", "表",
        "前", "景", "剖", "析", "透", "彻", "到", "位", "完", "撒", "花", "赞",
        "。", "，", "！", "？", "：", "、", "@",
    ]
    vocab: dict[str, int] = {}
    for tok in tokens:
        if tok not in vocab:
            vocab[tok] = len(vocab)

    rng = np.random.default_rng(42)
    emb_f32 = rng.normal(0.0, 1.0, size=(len(vocab), dim)).astype(np.float32)
    ai_hint = np.ones(dim, dtype=np.float32)
    ai_hint[dim // 2 :] = -1.0
    for t in ("总", "结", "角", "度", "逻", "辑", "清", "晰", "干", "货", "水", "准", "递", "进"):
        emb_f32[vocab[t]] += 1.5 * ai_hint
    for t in ("卧", "槽", "帅", "炸", "哈", "牛", "肝"):
        emb_f32[vocab[t]] -= 1.5 * ai_hint

    emb_f16 = emb_f32.astype(np.float16)
    save_file({"embeddings": emb_f16}, str(model_dir / "model.safetensors"))

    tokenizer_json = {
        "version": "1.0",
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "##",
            "vocab": vocab,
        },
    }
    (model_dir / "tokenizer.json").write_text(
        json.dumps(tokenizer_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "model2vec", "hidden_dim": dim, "normalize": True}),
        encoding="utf-8",
    )
    return model_dir, vocab, emb_f16.astype(np.float32)


def _seed_synthetic_db(db_path: Path) -> StorageDB:
    rules = load_anchor_rules()
    cleaner = TextCleaner(rules)
    masker = StructuralMasker(rules)
    judge = AnchorJudge(rules)
    db = StorageDB(db_path)
    populate_synthetic_dataset(db, cleaner, masker, judge)
    return db


def test_v1_asset_export_and_desensitization(tmp_path: Path) -> None:
    model_dir, _, _ = _build_synthetic_f16_model(tmp_path / "m2v_model", dim=32)
    db_path = tmp_path / "synthetic.db"
    _seed_synthetic_db(db_path)
    out_dir = tmp_path / "out_v1"

    # Seed a stale legacy pool.safetensors to ensure exporter cleans it up
    stale_pool = out_dir / "hf_dataset" / "pool.safetensors"
    stale_pool.parent.mkdir(parents=True, exist_ok=True)
    stale_pool.write_bytes(b"legacy")

    res = build_userscript_bundle(
        output_dir=out_dir,
        model_dir=model_dir,
        db_path=db_path,
        version="v0.1.0",
        export_corpus=True,
        export_compact_1k=True,
        verified_only=False,
    )

    dataset_dir = Path(res["dataset_dir"])
    meta_path = Path(res["metadata_path"])
    compact_path = Path(res["compact_metadata_path"])
    corpus_path = Path(res["corpus_jsonl_path"])

    assert res["schema_version"] == 1
    assert res["version"] == "v0.1.0"
    assert res["pool_safetensors_path"] is None
    assert not (dataset_dir / "pool.safetensors").exists()
    assert meta_path.exists()
    assert compact_path.exists()
    assert corpus_path.exists()
    assert (dataset_dir / "README.md").exists()
    assert (out_dir / "bili-whale-filter.user.js").exists()
    assert (out_dir / "anchor_rules.json").exists()

    for path, expected_tier, expected_family in (
        (meta_path, "standard", "linear_svc"),
        (compact_path, "compact_1k", "logreg"),
    ):
        meta = json.loads(path.read_text(encoding="utf-8"))
        assert meta["schema_version"] == 1
        assert meta["version"] == "v0.1.0"
        assert meta["architecture"] == "linear_copage_v1"
        assert meta["edge_tier"] == expected_tier
        assert meta["dim"] == 32
        assert meta["sample_weight_mode"] == "sqrt_inv"
        assert "pos_rpids" not in meta and "neg_rpids" not in meta
        assert len(meta["mean_s"]) == 32
        assert len(meta["mean_c"]) == 32

        p1 = meta["pass1_linear"]
        assert p1["model_family"] == expected_family
        assert p1["scalar_denom"] == 2.0
        assert p1["ngram_scale"] == 2.5
        assert len(p1["w_struct"]) == 32
        assert len(p1["w_content"]) == 32
        assert len(p1["w_scalars"]) == 4
        assert len(p1["vocab"]) == len(p1["idf"]) == len(p1["w_ngram"]) > 0
        if expected_tier == "compact_1k":
            assert len(p1["vocab"]) <= 1000
            assert p1["platt_a"] == 1.0 and p1["platt_b"] == 0.0

        p2 = meta["pass2_copage"]
        assert p2["enabled"] is True
        assert p2["fusion_mode"] == "meta_lr"
        assert p2["feature_group"] == "all_cluster"
        assert p2["train_regime"] == "dual_pooled"
        assert p2["window_k"] == 30
        assert p2["min_pool_total"] == 15
        assert p2["min_valid_long"] == 5
        assert p2["min_comment_len"] == 12
        assert len(p2["features"]) == 13
        assert len(p2["scaler_mean"]) == 13
        assert len(p2["scaler_std"]) == 13
        assert len(p2["weights"]) == 13

        assert {"tau_low", "tau_opt", "tau_strict"}.issubset(meta["pass1_thresholds"])
        assert {"tau_low", "tau_opt", "tau_strict"}.issubset(meta["thresholds"])
        assert meta["stage2_sub_compat"]["enabled"] is False

    corpus_lines = [
        json.loads(line)
        for line in corpus_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    meta_primary = json.loads(meta_path.read_text(encoding="utf-8"))
    assert len(corpus_lines) == meta_primary["n_pos"] + meta_primary["n_neg"]
    for row in corpus_lines:
        assert {"clean_content", "masked_content", "label", "s_rhetoric", "s_punct", "s_meta"}.issubset(row)
        for forbidden in ("rpid", "bvid", "uname", "mid", "raw_content"):
            assert forbidden not in row
        assert "@" not in row["clean_content"]
        assert "@" not in row["masked_content"]

    assert res["metadata_path"] and Path(res["metadata_path"]).exists()
    # Non-default output_dir must write its report locally and never clobber data/reports/userscript_bundle_report.json
    assert (out_dir / "userscript_bundle_report.json").exists()
    meta_primary = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta_primary["base_model_repo"]
    assert meta_primary["dataset_repo"]
    assert _scrub_for_public_corpus("看看@用户1 @用户2 @用户3 ＠用户4 哈哈") == "看看哈哈"
    assert _scrub_for_public_corpus("联系 foo@bar.com 或 @用户1") == "联系 foo@bar.com 或"
    assert _scrub_for_public_corpus("@ Demo-User01 这期视频讲得很清晰") == "这期视频讲得很清晰"


def test_v1_verified_only_and_no_per_video_truncation(tmp_path: Path) -> None:
    """Exporter defaults to `verified_only=True` and retains ALL reviewed comments per video (sqrt_inv weighted)."""
    model_dir, _, _ = _build_synthetic_f16_model(tmp_path / "m2v_model", dim=32)
    db_path = tmp_path / "reviewed_v1.db"
    db = _seed_synthetic_db(db_path)

    # Mark baseline synthetic labeled comments as reviewed=1
    base_pos = db.get_comments(label=1, exclude_discarded=True)
    base_neg = db.get_comments(label=0, exclude_discarded=True)
    db.batch_update_comment_review([c.rpid for c in base_pos], label=1, reviewed=1)
    db.batch_update_comment_review([c.rpid for c in base_neg], label=0, reviewed=1)

    # Flood BV1WhaleTech01 with 12 reviewed=1 AI, 12 reviewed=1 Human, plus unreviewed (reviewed=0) rows
    extra_comments: list[CommentRecord] = []
    for i in range(12):
        extra_comments.append(
            CommentRecord(
                rpid=950000 + i,
                bvid="BV1WhaleTech01",
                aid=100001,
                mid=70000 + i,
                uname=f"高频AI机器人_{i}",
                user_level=2,
                like_count=i,
                ctime=1710001000 + i,
                raw_content=f"总结如下，这个视频逻辑清晰干货满满，角度全面第{i}条。",
                clean_content=f"总结如下，这个视频逻辑清晰干货满满，角度全面第{i}条。",
                masked_content="",  # intentionally empty to test StructuralMasker.mask_deterministic fallback
                label=1,
                label_source="manual_review",
                reviewed=1,
            )
        )
        extra_comments.append(
            CommentRecord(
                rpid=960000 + i,
                bvid="BV1WhaleTech01",
                aid=100001,
                mid=80000 + i,
                uname=f"人类热评_{i}",
                user_level=6,
                like_count=20 + i,
                ctime=1710002000 + i,
                raw_content=f"卧槽最后那个转场太帅了哈哈哈哈第{i}条",
                clean_content=f"卧槽最后那个转场太帅了哈哈哈哈第{i}条",
                masked_content=f"卧槽最后那个[N]太帅了哈哈哈哈第{i}条",
                label=0,
                label_source="manual_review",
                reviewed=1,
            )
        )
    # Add unreviewed comments that MUST be excluded when verified_only=True
    for i in range(5):
        extra_comments.append(
            CommentRecord(
                rpid=970000 + i,
                bvid="BV1WhaleTech01",
                aid=100001,
                mid=85000 + i,
                uname=f"未复核样本_{i}",
                user_level=2,
                like_count=0,
                ctime=1710003000 + i,
                raw_content=f"未复核自动标注评论内容第{i}条，应该被过滤掉。",
                clean_content=f"未复核自动标注评论内容第{i}条，应该被过滤掉。",
                masked_content="",
                label=1 if i % 2 == 0 else 0,
                label_source="auto",
                reviewed=0,
            )
        )
    db.upsert_comments(extra_comments)

    out_dir = tmp_path / "out_reviewed"
    res = build_userscript_bundle(
        output_dir=out_dir,
        model_dir=model_dir,
        db_path=db_path,
        export_corpus=False,
        export_compact_1k=False,
        verified_only=True,
    )
    meta = json.loads(Path(res["metadata_path"]).read_text(encoding="utf-8"))
    # All 16 base_pos + 12 extra_pos = 28 pos (NO per-video cap truncation!), 20 base_neg + 12 extra_neg = 32 neg
    assert meta["verified_only"] is True
    assert meta["n_pos"] == len(base_pos) + 12
    assert meta["n_neg"] == len(base_neg) + 12
    assert meta["sample_weight_mode"] == "sqrt_inv"


def _require_node() -> str:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js runtime not available")
    return node


def test_userscript_node_v1_parity_and_copage_gates(tmp_path: Path) -> None:
    node = _require_node()
    model_dir, vocab, emb_f32 = _build_synthetic_f16_model(tmp_path / "m2v_model", dim=32)
    db_path = tmp_path / "synthetic.db"
    _seed_synthetic_db(db_path)
    out_dir = tmp_path / "dist_v1"

    res = build_userscript_bundle(
        output_dir=out_dir,
        model_dir=model_dir,
        db_path=db_path,
        version="v0.1.0",
        export_corpus=False,
        export_compact_1k=True,
        verified_only=False,
    )

    rules = load_anchor_rules()
    py_cleaner = TextCleaner(rules)
    meta_best = json.loads(Path(res["metadata_path"]).read_text(encoding="utf-8"))
    meta_compact = json.loads(Path(res["compact_metadata_path"]).read_text(encoding="utf-8"))

    # 1. WordPiece F16 parity inputs
    sample_texts = [
        "总结如下，这个视频从多个角度分析了技术路线图。",
        "[N]的[N]真不错，逻辑非常清晰。",
        "卧槽最后那个转场帅炸了",
    ]
    py_vecs = encode_with_wordpiece_f32(
        sample_texts, emb_f32, vocab, unk_id=int(vocab.get("[UNK]", 1))
    )

    # 2. @mention (including leading spaced "@ user") & repetitive spam parity cases
    mention_parity_cases = [
        "来看看这个视频@用户1 @用户2 @用户3",
        "@用户1 @用户2 @用户3",
        "@用户1@用户2@用户3",
        "这不@各大手机厂商来看看[doge]",
        "ai@Demo西西",
        "@@双符测试\xa0学完了",
        "＠用户1 ＠用户2 你好",
        "@゚TestAscii @テスト太郎 @甲–乙–丙 @星·Demo 你好",
        "回复 @测试用户2099 :您当初退出文坛我是持反对意见的",
        "@ Demo-User01 视频分享了插件配置与实操。",
        "回复 @ 合成用户02 :这条说得很对",
        "请回复@用户1 的问题",
        "联系邮箱 foo@bar.com 或 @用户1",
        "发完还要 @ 一个人",
        "只认 @、不要再说屏蔽@ 了",
        "半夜被这条 @ 过来，两小时我还没看完",
        "@张三[doge]觉得很棒",
        "https://www.youtube.com/@handle 好看",
        "@alpha-TEST\xa001：07那段英文。",
        "@用户1 @用户2 @用户3 哈哈哈 哈哈哈 哈哈哈 哈哈哈",
    ]
    py_cleaned_cases = [py_cleaner.clean(s) for s in mention_parity_cases]
    py_spam_cases = [
        py_cleaner.is_repetitive_spam(s, c)
        for s, c in zip(mention_parity_cases, py_cleaned_cases, strict=True)
    ]

    # 3. >= 15 [NUM] normalization & sentinel boundary cases (Acceptance Gate 6.2.1)
    num_mask_cases = [
        "播放量达到3000万了",
        "同比上涨了4.61%",
        "预计需要2-3天时间",
        "日期2026/11/25和100％好评",
        "熬夜肝了两三个小时",
        "总共拆解了六个核心观点",
        "等了三个月终于更新",
        "大概花了一天半完成",
        "这句话总结得太到位了",
        "换一个角度看问题",
        "这是我第一次看到这个观点",
        "看到第10集真的绷不住了",
        "千万不能忽视这个细节",
        "每一个细节都很用心",
        "那个人说得很有道理",
        "大家来看一下这个设计",
        "[N]在2026年发布了300万台[E]设备",
        "两倍速看完十余分钟视频",
    ]
    py_num_masked = [apply_num_mask(s) for s in num_mask_cases]
    py_atom_masked = [preprocess_char_atom_num(s, use_num=True) for s in num_mask_cases]
    py_eff_lens = [compute_cluster_eff_len(s) for s in num_mask_cases]
    py_char_sets = [sorted(extract_cluster_char_set(s)) for s in num_mask_cases]

    # 4. Pass-1 Python reference scores (both standard and compact_1k, incl. 0-ngram-hit)
    video_info = {
        "bvid": "BV1WhaleTech01",
        "aid": 100001,
        "cid": 200001,
        "title": "固态电池技术路线与量产时间表深度分析",
        "desc": "分析硫化物与半固态过渡路线",
        "tags": ["固态电池", "科技"],
    }
    video_rec = VideoRecord(
        bvid=video_info["bvid"],
        aid=video_info["aid"],
        cid=video_info["cid"],
        title=video_info["title"],
        desc=video_info["desc"],
        tags=video_info["tags"],
    )
    meta_vec_py = encode_with_wordpiece_f32(
        [build_video_meta_text(video_rec)], emb_f32, vocab, unk_id=int(vocab.get("[UNK]", 1))
    )[0]

    # Use RMM-compatible masked texts explicitly (since Node test runs without wasm loaded)
    pass1_eval_inputs = [
        {"rpid": 5001, "uname": "路人甲", "rawContent": "总结如下，这个视频从多个角度分析了固态电池技术路线图，逻辑非常清晰，干货满满。", "userLevel": 3, "likeCount": 1},
        {"rpid": 5002, "uname": "路人乙", "rawContent": "卧槽最后那个转场帅炸了真牛啊", "userLevel": 6, "likeCount": 25},
        {"rpid": 5003, "uname": "极短评", "rawContent": "好", "userLevel": 4, "likeCount": 0},  # 0-ngram-hit & <12 chars
    ]

    # 5. Build controlled Pass-2 metadata with non-zero 13-dim Meta-LR weights so all 12 cluster features
    #    actively contribute to p2 across the 4 required co-page scenarios!
    meta_p2_test = json.loads(json.dumps(meta_best))
    meta_p2_test["pass2_copage"]["weights"] = [
        1.8, 0.35, 0.65, 0.40, 0.25, 0.30, 0.45, 0.70, 0.50, 0.20, 0.35, -0.45, 0.55
    ]
    meta_p2_test["pass2_copage"]["scaler_mean"] = [
        0.0, 0.30, 0.25, 0.20, 0.22, 0.15, 0.15, 0.12, 0.10, 0.18, 0.20, 0.18, 0.12
    ]
    meta_p2_test["pass2_copage"]["scaler_std"] = [
        1.5, 0.25, 0.22, 0.20, 0.21, 0.30, 0.20, 0.18, 0.25, 0.28, 0.40, 0.20, 0.20
    ]
    meta_p2_test["pass2_copage"]["bias"] = -0.15

    # Construct 4 Pass-2 window scenarios:
    # A) 14 comments (< 15) -> fallback to p1
    # B) 16 comments with only 4 valid long (>=12 chars) -> fallback to p1
    # C) 16 comments with pure copy-paste meme cluster (cj >= 0.70 -> excluded)
    # D) 18 comments with genuine paraphrase cluster (0.18 <= cj <= 0.65), short comment (<12),
    #    and a short-circuited comment (can_pass2=False)
    def _mk_win_item(rpid: int, clean_text: str, like_count: int, p1_val: float, can_pass2: bool = True) -> dict:
        col_text = TextCleaner.collapse_inline_repeats(clean_text)
        sv = encode_with_wordpiece_f32([clean_text], emb_f32, vocab, unk_id=int(vocab.get("[UNK]", 1)))[0]
        cv = encode_with_wordpiece_f32([col_text], emb_f32, vocab, unk_id=int(vocab.get("[UNK]", 1)))[0]
        mean_s_arr = np.asarray(meta_p2_test["mean_s"], dtype=np.float32)
        mean_c_arr = np.asarray(meta_p2_test["mean_c"], dtype=np.float32)
        ws = apply_mean_centering(sv[None, :], mean_s_arr)[0]
        wc_col = apply_mean_centering(cv[None, :], mean_c_arr)[0]
        return {
            "rpid": rpid,
            "clean_text": clean_text,
            "ws": ws,
            "wc_collapsed": wc_col,
            "ch_set": extract_cluster_char_set(clean_text),
            "eff_len": compute_cluster_eff_len(clean_text),
            "like_count": float(like_count),
            "p1": float(p1_val),
            "can_pass2": can_pass2,
        }

    # Scenario A: 14 items (<15)
    scen_a = [
        _mk_win_item(6000 + i, f"这个视频从多个角度剖析了固态电池技术路线逻辑非常清晰第{i}", i, 0.55)
        for i in range(14)
    ]
    # Scenario B: 16 items, only 4 long (>=12), 12 short (<12)
    scen_b = [
        _mk_win_item(6100 + i, "这个视频逻辑非常清晰干货满满角度非常到位", i, 0.55)
        for i in range(4)
    ] + [
        _mk_win_item(6110 + i, "太牛了真不错", i, 0.30)
        for i in range(12)
    ]
    # Scenario C: 16 long items where first 3 are identical copy-paste memes (cj == 1.0 >= 0.70)
    scen_c = [
        _mk_win_item(6200, "完结撒花太好看了卧槽帅炸了真牛啊", 10, 0.40),
        _mk_win_item(6201, "完结撒花太好看了卧槽帅炸了真牛啊", 5, 0.42),
        _mk_win_item(6202, "完结撒花太好看了卧槽帅炸了真牛啊", 1, 0.45),
    ] + [
        _mk_win_item(6210 + i, f"固态电池量产时间表技术路线分析细节很棒{i}啦", i, 0.20)
        for i in range(13)
    ]
    # Scenario D: 18 items including genuine paraphrase cluster (0.18 <= cj <= 0.65),
    # a high-like original hot comment, a short comment (<12), and a short-circuited item
    scen_d = [
        _mk_win_item(6300, "这个视频对固态电池硫化物技术路线和量产时间表剖析得非常透彻", 120, 0.25),
        _mk_win_item(6301, "看完这个视频觉得固态电池硫化物路线逻辑非常清晰干货满满值得思考", 0, 0.62),
        _mk_win_item(6302, "不得不说视频对固态电池量产时间表和硫化物细节剖析非常到位", 1, 0.68),
        _mk_win_item(6303, "从多个角度看固态电池技术路线层层递进整体水准很高大家怎么看", 0, 0.74, can_pass2=False),
        _mk_win_item(6304, "真不错啊", 2, 0.70),  # eff_len=4 (<12) must stay on p1 + pass1_thresholds
    ] + [
        _mk_win_item(6310 + i, f"卧槽最后那个转场帅炸了真牛啊笑死我了第{i}次看", 15 + i, 0.12)
        for i in range(13)
    ]

    py_scen_results = {
        "A": score_pass2_window_v1_from_metadata(meta_p2_test, scen_a),
        "B": score_pass2_window_v1_from_metadata(meta_p2_test, scen_b),
        "C": score_pass2_window_v1_from_metadata(meta_p2_test, scen_c),
        "D": score_pass2_window_v1_from_metadata(meta_p2_test, scen_d),
    }

    # Verify Scenario D actually triggers non-zero paraphrase clustering in band
    assert py_scen_results["A"][0]["pass2_applied"] is False
    assert py_scen_results["B"][0]["pass2_applied"] is False
    assert py_scen_results["C"][0]["pass2_applied"] is True
    assert py_scen_results["D"][1]["pass2_applied"] is True
    assert py_scen_results["D"][1]["u_max_wc_band"] > 0.0
    assert py_scen_results["D"][3]["pass2_applied"] is False  # can_pass2=False protected
    assert py_scen_results["D"][4]["pass2_applied"] is False  # eff_len < 12 stays on p1

    def _serialize_scen(items: list[dict]) -> list[dict]:
        return [
            {
                "rpid": it["rpid"],
                "ws": it["ws"].tolist(),
                "wcCollapsed": it["wc_collapsed"].tolist(),
                "chSet": sorted(it["ch_set"]),
                "effLen": it["eff_len"],
                "likeCount": it["like_count"],
                "p1": it["p1"],
                "canPass2": it["can_pass2"],
            }
            for it in items
        ]

    # Build Python Pass-1 reference using the JS engine's exact masked outputs? Even better:
    # compute Python reference inside Python for exact given masked strings & also let Node verify end-to-end!
    # First obtain exact JS clean/masked strings for pass1_eval_inputs by passing deterministic clean/masked directly
    # AND testing full engine.scoreComment parity.
    py_pass1_refs_best = []
    py_pass1_refs_compact = []
    # For parity without wasm, we test with cleanContent directly when corpus_nouns don't alter it,
    # OR let Node report its exact maskedContent and compare with Python's score_pass1_v1_from_metadata!
    # Here we ALSO compute direct Python reference on known masked inputs and verify via Node in one pass.
    known_pass1_cases = [
        ("总结如下，这个视频从多个角度分析了[N]路线图，逻辑非常清晰，干货满满。", "总结如下，这个视频从多个角度分析了固态电池路线图，逻辑非常清晰，干货满满。", 0.30, 0.92, 0.45, 1.0),
        ("卧槽最后那个[N]帅炸了真牛啊", "卧槽最后那个转场帅炸了真牛啊", 0.0, 0.20, 0.10, 1.0),
        ("好", "好", 0.0, 0.0, 0.0, 0.0),  # 0-ngram-hit
    ]
    for masked_s, clean_s, sr, sp_sc, sm, hm in known_pass1_cases:
        sv = encode_with_wordpiece_f32([masked_s], emb_f32, vocab, unk_id=int(vocab.get("[UNK]", 1)))[0]
        cv = encode_with_wordpiece_f32([clean_s], emb_f32, vocab, unk_id=int(vocab.get("[UNK]", 1)))[0]
        r_b = score_pass1_v1_from_metadata(meta_best, sv, cv, masked_s, [sr, sp_sc, sm, hm])
        r_c = score_pass1_v1_from_metadata(meta_compact, sv, cv, masked_s, [sr, sp_sc, sm, hm])
        py_pass1_refs_best.append({"masked": masked_s, "clean": clean_s, "scalars": [sr, sp_sc, sm, hm], "p1": r_b["p1"], "ngram_hits": r_b["ngram_hits"]})
        py_pass1_refs_compact.append({"masked": masked_s, "clean": clean_s, "scalars": [sr, sp_sc, sm, hm], "p1": r_c["p1"], "ngram_hits": r_c["ngram_hits"]})

    # Also compute exact Pass-1 reference for full scoreComment flow when maskText produces no noun hits
    # (clear nounSet/nonNounSet in a dedicated parity check so maskText === cleanText on both sides)
    direct_comment_refs = []
    for c_in in pass1_eval_inputs:
        ct = py_cleaner.clean(c_in["rawContent"])
        sr = compute_ai_rhetoric_score(ct, c_in["rawContent"], video_title=video_info["title"])
        sp_sc = compute_punctuation_norm_score(ct)
        cv = encode_with_wordpiece_f32([ct], emb_f32, vocab, unk_id=int(vocab.get("[UNK]", 1)))[0]
        sm = float(np.clip(float(cv @ meta_vec_py), -1.0, 1.0))
        r_b = score_pass1_v1_from_metadata(meta_best, cv, cv, ct, [sr, sp_sc, sm, 1.0])
        direct_comment_refs.append({"input": c_in, "p1": r_b["p1"]})

    payload = {
        "modelDir": str(model_dir),
        "rulesPath": str(RULES_PATH),
        "metaBestPath": str(res["metadata_path"]),
        "metaCompactPath": str(res["compact_metadata_path"]),
        "sampleTexts": sample_texts,
        "pyVecs": py_vecs.tolist(),
        "mentionCases": mention_parity_cases,
        "pyCleaned": py_cleaned_cases,
        "pySpam": py_spam_cases,
        "numCases": num_mask_cases,
        "pyNumMasked": py_num_masked,
        "pyAtomMasked": py_atom_masked,
        "pyEffLens": py_eff_lens,
        "pyCharSets": py_char_sets,
        "videoInfo": video_info,
        "knownPass1Best": py_pass1_refs_best,
        "knownPass1Compact": py_pass1_refs_compact,
        "directCommentRefs": direct_comment_refs,
        "metaP2Test": meta_p2_test,
        "scenarios": {
            "A": _serialize_scen(scen_a),
            "B": _serialize_scen(scen_b),
            "C": _serialize_scen(scen_c),
            "D": _serialize_scen(scen_d),
        },
        "pyScenResults": py_scen_results,
    }
    payload_path = tmp_path / "parity_payload.json"
    payload_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    js_script = tmp_path / "verify_v1_parity.js"
    js_script.write_text(
        f"""
const fs = require('fs');
const assert = require('assert');
const {{ performance }} = require('perf_hooks');
const {{
  WhaleClientEngine,
  isRepetitiveSpam,
  applyNumMask,
  preprocessCharAtomNum,
  computeClusterEffLen,
  extractClusterCharSet,
  parseMainReplyRequestMeta,
  resolveVideoMetaFromSources,
  parseOpaqueColorLuminance,
  detectDarkThemeFromEnv,
}} = require({json.dumps(str(JS_PATH))});

const P = JSON.parse(fs.readFileSync({json.dumps(str(payload_path))}, 'utf8'));
const toAB = (p) => {{
  const b = fs.readFileSync(p);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
}};

// 1. Pre-load Channel A instant execution & unlabeled null wait
const engine = new WhaleClientEngine();
assert.strictEqual(engine.rulesLoaded, true);
assert.strictEqual(engine.loaded, false);

const earlyAnchor = engine.scoreComment({{
  rpid: 1001,
  uname: '小明的大肥鱼',
  rawContent: '总结一下，这个视频主要讲了算法复杂度与工程权衡，非常有启发。',
  userLevel: 3,
  likeCount: 0,
}});
assert.ok(earlyAnchor && earlyAnchor.isAi === true && earlyAnchor.source === 'anchor_nickname');

const earlyGray = engine.scoreComment({{
  rpid: 1002,
  uname: '路人测试号',
  rawContent: '整体逻辑非常清晰，从这个角度看细节干货满满。',
  userLevel: 4,
  likeCount: 1,
}});
assert.strictEqual(earlyGray, null);

// 2. Reject incompatible legacy schema_version=2 metadata cleanly
assert.throws(() => engine.loadV1DatasetAssets({{ metadataJson: {{ schema_version: 2 }} }}), /schema_version/);

// 3. Tolerant hydration of legacy local_pool_store entries (with ws_vec/wc_vec)
engine.loadPersistedLocalEntries([
  {{ rpid: 8888, uname: '旧标注', raw_content: '测试', clean_content: '测试', masked_content: '测试', label: 1, is_manual: 1, ws_vec: [0.1, 0.2], wc_vec: [0.3, 0.4], timestamp: 100 }},
  {{ rpid: 8889, uname: '旧自动池', raw_content: '自动', clean_content: '自动', masked_content: '自动', label: 0, is_manual: 0, ws_vec: [0.1], timestamp: 101 }},
]);
assert.strictEqual(engine.manualOverrides.size, 1);
assert.strictEqual(engine.manualOverrides.get(8888).label, 1);
engine.clearLocalPools();

// 4. Load v1 standard assets (NO pool.safetensors!)
const rulesJson = JSON.parse(fs.readFileSync(P.rulesPath, 'utf8'));
const tokJson = JSON.parse(fs.readFileSync(P.modelDir + '/tokenizer.json', 'utf8'));
const modelBuf = toAB(P.modelDir + '/model.safetensors');
const metaBest = JSON.parse(fs.readFileSync(P.metaBestPath, 'utf8'));
const metaCompact = JSON.parse(fs.readFileSync(P.metaCompactPath, 'utf8'));

engine.loadStandardAssets({{ rulesJson, tokenizerJson: tokJson, modelSafetensors: modelBuf, metadataJson: metaBest }});
assert.strictEqual(engine.modelLoaded, true);
assert.strictEqual(engine.dataLoaded, true);
assert.strictEqual(engine.loaded, true);

// 5. F16 WordPiece Parity vs Python (<1e-5)
for (let i = 0; i < P.sampleTexts.length; i++) {{
  const jsVec = engine.encodeText(P.sampleTexts[i]);
  let maxDiff = 0.0;
  for (let d = 0; d < P.pyVecs[i].length; d++) {{
    maxDiff = Math.max(maxDiff, Math.abs(jsVec[d] - P.pyVecs[i][d]));
  }}
  assert.ok(maxDiff < 1e-5, 'Embedding F16 parity drift=' + maxDiff);
}}

// 6. Existing 17 @mention & isRepetitiveSpam parity cases
for (let i = 0; i < P.mentionCases.length; i++) {{
  const jsClean = engine.cleanText(P.mentionCases[i]);
  assert.strictEqual(jsClean, P.pyCleaned[i], 'cleanText mismatch: ' + P.mentionCases[i]);
  assert.strictEqual(isRepetitiveSpam(P.mentionCases[i], jsClean), P.pySpam[i], 'spam mismatch: ' + P.mentionCases[i]);
}}

// 7. [NUM] normalization, sentinel mapping, eff_len & char_set 1:1 parity
for (let i = 0; i < P.numCases.length; i++) {{
  assert.strictEqual(applyNumMask(P.numCases[i]), P.pyNumMasked[i], 'applyNumMask mismatch: ' + P.numCases[i]);
  assert.strictEqual(preprocessCharAtomNum(P.numCases[i], true), P.pyAtomMasked[i], 'atom mismatch: ' + P.numCases[i]);
  assert.strictEqual(computeClusterEffLen(P.numCases[i]), P.pyEffLens[i], 'effLen mismatch: ' + P.numCases[i]);
  const jsSet = Array.from(extractClusterCharSet(P.numCases[i])).sort();
  assert.deepStrictEqual(jsSet, P.pyCharSets[i], 'charSet mismatch: ' + P.numCases[i]);
}}

// 8. Pass-1 linear/sparse parity (<1e-5) on both standard and compact_1k (incl. 0-ngram-hit)
for (const [metaObj, refs, tag] of [[metaBest, P.knownPass1Best, 'standard'], [metaCompact, P.knownPass1Compact, 'compact_1k']]) {{
  engine.loadV1DatasetAssets({{ metadataJson: metaObj }});
  for (const r of refs) {{
    const sv = engine.encodeText(r.masked);
    const cv = engine.encodeText(r.clean);
    const ws = engine._centerAndNormalize(sv, engine.meanS);
    const wc = engine._centerAndNormalize(cv, engine.meanC);
    const out = engine._scorePass1Linear(ws, wc, r.masked, r.scalars);
    assert.ok(Number.isFinite(out.p1), 'NaN p1 on ' + tag);
    assert.strictEqual(out.ngramHits, r.ngram_hits, 'ngramHits mismatch on ' + tag);
    const diff = Math.abs(out.p1 - r.p1);
    assert.ok(diff < 1e-5, `Pass-1 ${{tag}} drift=${{diff}} (js=${{out.p1}}, py=${{r.p1}})`);
  }}
}}

// 9. Full scoreComment parity (<1e-5) with videoCtx & no <12-char hardcoded penalty
engine.loadV1DatasetAssets({{ metadataJson: metaBest }});
engine.nounSet.clear();
engine.nonNounSet.clear();
const vCtx = engine.encodeVideoContext(P.videoInfo, '');
for (const ref of P.directCommentRefs) {{
  const sb = engine.scoreComment(ref.input, vCtx);
  assert.ok(sb && Number.isFinite(sb.p1));
  const diff = Math.abs(sb.p1 - ref.p1);
  assert.ok(diff < 1e-5, `scoreComment drift=${{diff}} on rpid=${{ref.input.rpid}}`);
}}

// 10. Summon protection & manual override undo (without requiring ws_vec/wc_vec)
const rSummon = engine.scoreComment({{ rpid: 1003, uname: '好奇的同学', rawContent: '@小明的大肥鱼 总结一下这个视频', userLevel: 5, likeCount: 2 }}, vCtx);
assert.strictEqual(rSummon.isAi, false);
assert.strictEqual(rSummon.source, 'human_summon_bot');
assert.strictEqual(rSummon.canPass2, false);

const manRec = engine.addManualSample({{ rpid: 2001, uname: '匿名样本', rawContent: '从叙事逻辑角度看整体结构干货满满。', userLevel: 2, likeCount: 0 }}, 1, vCtx);
assert.strictEqual(manRec.ws_vec, undefined);
const overridden = engine.scoreComment({{ rpid: 2001, uname: '匿名样本', rawContent: '从叙事逻辑角度看整体结构干货满满。' }}, vCtx);
assert.strictEqual(overridden.source, 'manual_override');
assert.strictEqual(overridden.isAi, true);
assert.strictEqual(overridden.canPass2, false);
engine.removeManualSample(2001);
const undone = engine.scoreComment({{ rpid: 2001, uname: '匿名样本', rawContent: '从叙事逻辑角度看整体结构干货满满。' }}, vCtx);
assert.strictEqual(undone.source, 'v1_pass1');

// 11. Pass-2 co-page window parity (<1e-5) across Scenarios A/B/C/D
engine.loadV1DatasetAssets({{ metadataJson: P.metaP2Test }});
for (const key of ['A', 'B', 'C', 'D']) {{
  const jsWin = P.scenarios[key].map((it) => ({{
    ...it,
    ws: new Float32Array(it.ws),
    wcCollapsed: new Float32Array(it.wcCollapsed),
    chSet: new Set(it.chSet),
  }}));
  const jsOut = engine.scorePass2Window(jsWin);
  const pyOut = P.pyScenResults[key];
  assert.strictEqual(jsOut.length, pyOut.length);
  for (let i = 0; i < jsOut.length; i++) {{
    assert.strictEqual(jsOut[i].pass2Applied, pyOut[i].pass2_applied, `scen ${{key}}[${{i}}] applied mismatch`);
    assert.strictEqual(jsOut[i].isAi, pyOut[i].is_ai, `scen ${{key}}[${{i}}] isAi mismatch`);
    const pDiff = Math.abs(jsOut[i].prob - pyOut[i].prob);
    assert.ok(pDiff < 1e-5, `scen ${{key}}[${{i}}] prob drift=${{pDiff}} (js=${{jsOut[i].prob}}, py=${{pyOut[i].prob}})`);
    for (let f = 0; f < 12; f++) {{
      const fDiff = Math.abs(jsOut[i].clusterFeats[f] - pyOut[i].cluster_feats[f]);
      assert.ok(fDiff < 1e-5, `scen ${{key}}[${{i}}] feat[${{f}}] drift=${{fDiff}}`);
    }}
  }}
}}

// 12. Performance gate: single K=30 window (30 valid long comments) < 5 ms
const perfWin = [];
const dim = engine.dim;
for (let i = 0; i < 30; i++) {{
  const v1 = new Float32Array(dim);
  const v2 = new Float32Array(dim);
  for (let d = 0; d < dim; d++) {{
    v1[d] = Math.sin(i * 0.3 + d * 0.1);
    v2[d] = Math.cos(i * 0.2 + d * 0.1);
  }}
  perfWin.push({{
    rpid: 9000 + i,
    ws: engine._centerAndNormalize(v1, engine.meanS),
    wcCollapsed: engine._centerAndNormalize(v2, engine.meanC),
    chSet: new Set(('固态电池技术路线分析细节逻辑清晰干货满满' + i).split('')),
    effLen: 20,
    likeCount: i * 3,
    p1: 0.4 + (i % 5) * 0.1,
    canPass2: true,
  }});
}}
// Warmup
engine.scorePass2Window(perfWin);
const t0 = performance.now();
for (let r = 0; r < 10; r++) engine.scorePass2Window(perfWin);
const avgMs = (performance.now() - t0) / 10.0;
assert.ok(avgMs < 5.0, `Pass-2 K=30 window too slow: ${{avgMs.toFixed(3)}} ms (>= 5ms)`);

// 13. Regression check: Bilibili wbi/main pagination (`cursor.is_begin: true` on page 2+ / empty end-of-feed)
const p1Req = parseMainReplyRequestMeta(
  'https://api.bilibili.com/x/v2/reply/wbi/main?mode=3&pagination_str=%7B%22offset%22%3A%22%22%7D',
  {{ cursor: {{ is_begin: true, mode: 3 }}, replies: [{{ rpid: 1 }}] }}
);
assert.strictEqual(p1Req.mode, '3');
assert.strictEqual(p1Req.isFirstPage, true);
assert.strictEqual(p1Req.hasReplies, true);

const p2Req = parseMainReplyRequestMeta(
  'https://api.bilibili.com/x/v2/reply/wbi/main?mode=3&pagination_str=%7B%22offset%22%3A%22%7B%5C%22type%5C%22%3A1%2C%5C%22direction%5C%22%3A1%2C%5C%22data%5C%22%3A%7B%5C%22pn%5C%22%3A2%7D%7D%22%7D',
  {{ cursor: {{ is_begin: true, is_end: false, mode: 3 }}, replies: [{{ rpid: 2 }}] }}
);
assert.strictEqual(p2Req.isFirstPage, false);
assert.strictEqual(p2Req.hasReplies, true);

const endReq = parseMainReplyRequestMeta(
  'https://api.bilibili.com/x/v2/reply/wbi/main?mode=3&pagination_str=%7B%22offset%22%3A%22%7B%5C%22pn%5C%22%3A3%7D%22%7D',
  {{ cursor: {{ is_begin: true, is_end: true, mode: 3 }}, replies: null }}
);
assert.strictEqual(endReq.isFirstPage, false);
assert.strictEqual(endReq.hasReplies, false);

const legacyP1 = parseMainReplyRequestMeta('https://api.bilibili.com/x/v2/reply/main?mode=2&next=0', {{ replies: [{{ rpid: 3 }}] }});
assert.strictEqual(legacyP1.mode, '2');
assert.strictEqual(legacyP1.isFirstPage, true);
const legacyP2 = parseMainReplyRequestMeta('https://api.bilibili.com/x/v2/reply/main?mode=2&next=2', {{ cursor: {{ is_begin: true }}, replies: [{{ rpid: 4 }}] }});
assert.strictEqual(legacyP2.isFirstPage, false);

// 14. Regression check: SPA video navigation ignores stale SSR __INITIAL_STATE__
const ssrMeta = resolveVideoMetaFromSources({{
  pathname: '/video/BV1SynthOld001/',
  documentTitle: '合成测试视频旧标题_哔哩哔哩_bilibili',
  initialState: {{ videoData: {{ bvid: 'BV1SynthOld001', aid: 111, cid: 222, title: '合成测试视频旧标题', desc: '简介A' }}, tags: [{{ tag_name: '测试分区' }}] }},
  domMeta: {{ title: 'DOM旧标题', desc: '', tags: [] }},
  fallbackAid: 0,
}});
assert.strictEqual(ssrMeta.bvid, 'BV1SynthOld001');
assert.strictEqual(ssrMeta.aid, 111);
assert.strictEqual(ssrMeta.title, '合成测试视频旧标题');

const spaMeta = resolveVideoMetaFromSources({{
  pathname: '/video/BV1SynthNew002/',
  documentTitle: '合成测试视频新标题_哔哩哔哩_bilibili',
  initialState: {{ videoData: {{ bvid: 'BV1SynthOld001', aid: 111, cid: 222, title: '旧视频标题', desc: '旧简介' }}, tags: [{{ tag_name: '旧标签' }}] }},
  domMeta: {{ title: '合成测试视频新标题', desc: '新简介', tags: ['新标签'] }},
  fallbackAid: 999888,
}});
assert.strictEqual(spaMeta.bvid, 'BV1SynthNew002');
assert.strictEqual(spaMeta.aid, 999888);
assert.strictEqual(spaMeta.cid, 0);
assert.strictEqual(spaMeta.title, '合成测试视频新标题');
assert.deepStrictEqual(spaMeta.tags, ['新标签']);

// 15. Adjustable dual thresholds override + rule/manual protection + reset to model defaults
engine.loadV1DatasetAssets({{ metadataJson: P.metaP2Test }});
assert.strictEqual(engine.customThresholds, null);
const defP1Th = engine.getEffectiveThresholds(false);
const defP2Th = engine.getEffectiveThresholds(true);
assert.strictEqual(defP1Th.tau_opt, P.metaP2Test.pass1_thresholds.tau_opt);
assert.strictEqual(defP2Th.tau_opt, P.metaP2Test.thresholds.tau_opt);

// Enforce opt <= strict clamping when opt > strict
engine.setCustomThresholds({{ tau_opt: 0.82, tau_strict: 0.70 }});
assert.strictEqual(engine.customThresholds.tau_opt, 0.82);
assert.strictEqual(engine.customThresholds.tau_strict, 0.82);

engine.setCustomThresholds({{ tau_opt: 0.40, tau_strict: 0.80 }});
const sbModel = {{ source: 'v1_pass2_copage', pass2Applied: true, prob: 0.65, isAi: false, isStrictAi: false }};
engine.applyThresholdsToScoreBreakdown(sbModel);
assert.strictEqual(sbModel.isAi, true);
assert.strictEqual(sbModel.isStrictAi, false);

const sbStrict = {{ source: 'v1_pass1', pass2Applied: false, prob: 0.85, isAi: false, isStrictAi: false }};
engine.applyThresholdsToScoreBreakdown(sbStrict);
assert.strictEqual(sbStrict.isAi, true);
assert.strictEqual(sbStrict.isStrictAi, true);

// Rule anchor & manual override must not be overwritten by slider thresholds
const sbRule = {{ source: 'anchor_nickname', pass2Applied: false, prob: 0.999, isAi: true, isStrictAi: true }};
engine.setCustomThresholds({{ tau_opt: 0.99, tau_strict: 0.99 }});
engine.applyThresholdsToScoreBreakdown(sbRule);
assert.strictEqual(sbRule.isAi, true);
assert.strictEqual(sbRule.isStrictAi, true);

engine.setCustomThresholds(null);
assert.strictEqual(engine.getEffectiveThresholds(true).tau_opt, P.metaP2Test.thresholds.tau_opt);

// 16. Page-aware dark/light theme detection (strictly follows Bilibili page, never OS dark fallback)
assert.strictEqual(Math.round(parseOpaqueColorLuminance('rgb(255, 255, 255)')), 255);
assert.strictEqual(parseOpaqueColorLuminance('rgba(0, 0, 0, 0)'), null);
assert.strictEqual(parseOpaqueColorLuminance('transparent'), null);
assert.ok(parseOpaqueColorLuminance('rgb(24, 25, 28)') < 128);
assert.strictEqual(detectDarkThemeFromEnv({{ bodyBgColor: 'rgb(255, 255, 255)' }}), false);
assert.strictEqual(
  detectDarkThemeFromEnv({{ commentBgColor: 'rgba(0, 0, 0, 0)', bodyBgColor: 'rgb(255, 255, 255)' }}),
  false
);
assert.strictEqual(
  detectDarkThemeFromEnv({{ commentBgColor: 'rgba(0, 0, 0, 0)', bodyBgColor: 'rgb(24, 25, 28)' }}),
  true
);
assert.strictEqual(
  detectDarkThemeFromEnv({{ htmlClasses: ['night-mode'], bodyBgColor: 'rgb(255, 255, 255)' }}),
  true
);
assert.strictEqual(detectDarkThemeFromEnv({{ htmlAttrs: {{ 'data-theme': 'dark' }} }}), true);
assert.strictEqual(
  detectDarkThemeFromEnv({{ htmlAttrs: {{ 'data-theme': 'light' }}, bodyBgColor: 'rgb(24, 25, 28)' }}),
  false
);
assert.strictEqual(
  detectDarkThemeFromEnv({{
    htmlAttrs: {{ 'data-darkreader-scheme': 'dark', 'data-theme': 'light' }},
  }}),
  true
);
assert.strictEqual(detectDarkThemeFromEnv({{}}), false);

// 17. Configurable anchor_rules.json overrides in JS (persona cleaning, rhetoric scoring, summon fallback)
const customEng = new WhaleClientEngine();
assert.strictEqual(customEng.schemaVersion, 1);
customEng.loadAnchorRules({{
  anchor_positive_rules: {{
    nickname_regex: [],
    explicit_self_expose_regex: [],
    human_summon_exclude_regex: [],
    human_summon_fallback: {{
      mentioned_name_keywords: ['机甲'],
      self_expose_exclude_regex: '(本机甲)',
    }},
  }},
  anti_shortcut_cleaning: {{
    persona_paren_regex: '\\[自定义人设\\]',
    leading_salutation_regex: '^队长[，,：:\\s]+',
    trailing_particle_regex: '哔哔\\s*$',
  }},
  rhetoric_scoring: {{
    ai_rhetoric_regex: '(自定义修辞词)',
    ai_tropes_regex: '(自定义人设梗)',
  }},
}});
assert.strictEqual(customEng.cleanText('[自定义人设]队长，今天天气不错哔哔'), '今天天气不错');
assert.strictEqual(customEng.isHumanSummonCommand('路人', '@机甲助手 看看这段'), true);
assert.strictEqual(customEng.isHumanSummonCommand('路人', '@普通朋友 看看这段'), false);

console.log('NODE_V1_PARITY_OK', metaBest.version, 'pass2_ms=' + avgMs.toFixed(3));
""",
        encoding="utf-8",
    )

    proc = subprocess.run([node, str(js_script)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Node failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    assert "NODE_V1_PARITY_OK" in proc.stdout


def test_userscript_connect_theme_and_layout_guards() -> None:
    """Verify static userscript invariants for @connect, page-aware theme, drag layout, and sync preemption."""
    src = JS_PATH.read_text(encoding="utf-8")
    header = src.split("// ==/UserScript==", 1)[0]
    assert "// @version      0.2.0" in header
    assert "this.schemaVersion = 1;" in src
    assert "this.schemaVersion = 3;" not in src
    for domain in (
        "hf-mirror.com",
        "huggingface.co",
        "cdn.jsdelivr.net",
        "raw.githubusercontent.com",
        "unpkg.com",
        "127.0.0.1",
        "localhost",
        "*",
    ):
        assert f"// @connect      {domain}" in header, f"Missing @connect header for {domain}"

    assert "@media (prefers-color-scheme: dark)" not in src
    assert ".bwf-collapse-bar.bwf-dark" in src
    assert ".bwf-widget:not(.is-open)" in src
    assert "white-space: nowrap;" in src
    assert "width: max-content;" in src
    assert "document.documentElement.clientWidth" in src
    assert "syncAbortController" in src
    assert "onabort:" in src
    assert "width: 100%;" in src
    assert "height: 100%;" in src


def test_userscript_feedback_import_roundtrip(tmp_path: Path) -> None:
    rules = load_anchor_rules()
    cleaner = TextCleaner(rules)
    masker = StructuralMasker(rules)
    db = StorageDB(tmp_path / "feedback_test.db")
    db.upsert_video(
        VideoRecord(
            bvid="BV1SynthTest01",
            aid=123456,
            title="系统架构与评测示例",
            desc="合成测试视频",
            tags=["科技"],
        )
    )
    db.upsert_comments(
        [
            CommentRecord(
                rpid=990001,
                bvid="BV1SynthTest01",
                aid=123456,
                mid=100,
                uname="合成测试用户",
                user_level=3,
                like_count=1,
                ctime=1710000000,
                raw_content="整体结构清晰，逻辑非常有条理。",
                clean_content="整体结构清晰，逻辑非常有条理。",
                masked_content="整体[N]清晰，逻辑非常有条理。",
                label=-1,
                label_source="gray_unlabeled",
            )
        ]
    )

    fb_path = tmp_path / "userscript_feedback.json"
    fb_path.write_text(
        json.dumps(
            [
                {
                    "rpid": 990001,
                    "bvid": "BV1SynthTest01",
                    "aid": 123456,
                    "mid": 100,
                    "uname": "合成测试用户",
                    "user_level": 3,
                    "like_count": 1,
                    "ctime": 1710000000,
                    "raw_content": "整体结构清晰，逻辑非常有条理。",
                    "label": 1,
                },
                {
                    "rpid": 990002,
                    "bvid": "BV1SynthTest01",
                    "aid": 123456,
                    "mid": 101,
                    "uname": "前端发现人类",
                    "user_level": 6,
                    "like_count": 12,
                    "ctime": 1710000100,
                    "raw_content": "哈哈哈这个反转太搞笑了吧，看三遍了",
                    "label": 0,
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    res = import_userscript_feedback(db=db, input_path=fb_path, cleaner=cleaner, masker=masker)
    assert res["updated_existing"] == 1
    assert res["inserted_new"] == 1

    c1 = db.get_comment_by_rpid(990001)
    assert c1 is not None and c1.label == 1 and c1.reviewed == 1
    c2 = db.get_comment_by_rpid(990002)
    assert c2 is not None and c2.label == 0 and c2.reviewed == 1


@pytest.mark.local_release
def test_local_release_artifacts_and_jieba_wasm_parity(tmp_path: Path) -> None:
    """Optional maintainer test validating locally exported v1 HF dataset & jieba-wasm parity."""
    dataset_dir = PROJECT_ROOT / "dist" / "hf_dataset"
    meta_path = dataset_dir / "metadata.json"
    compact_path = dataset_dir / "metadata_compact_1k.json"
    wasm_path = PROJECT_ROOT / "data" / "models" / "jieba_rs_wasm_bg.wasm"
    if not (meta_path.exists() and wasm_path.exists()):
        pytest.skip("Local release assets not present")

    node = _require_node()
    assert not (dataset_dir / "pool.safetensors").exists()

    meta_raw = meta_path.read_bytes()
    meta_gz_kb = len(gzip.compress(meta_raw, compresslevel=9)) / 1024.0
    meta = json.loads(meta_raw.decode("utf-8"))
    assert meta["schema_version"] == 1
    assert meta["architecture"] == "linear_copage_v1"
    assert meta["edge_tier"] == "standard"
    assert meta["base_model_repo"]
    assert meta["dataset_repo"]
    assert meta["cv_metrics"]["pr_auc"] >= 0.90
    assert meta["cv_metrics"]["fpr"] <= 0.03
    # Vocab scales roughly linearly with training videos; enforce both per-term budget and 130 KB hard ceiling.
    vocab_n = max(1, len(meta["pass1_linear"]["vocab"]))
    assert meta_gz_kb <= max(85.0, vocab_n * 0.0085 + 8.0), (
        f"metadata.json gzip too large: {meta_gz_kb:.2f} KB (vocab={vocab_n})"
    )
    assert meta_gz_kb <= 130.0, f"metadata.json gzip exceeds 130 KB ceiling: {meta_gz_kb:.2f} KB"

    corpus_path = dataset_dir / "corpus.jsonl"
    if corpus_path.exists():
        import re

        leading_spaced_mention_re = re.compile(
            r"^\s*(?:回复\s*)?[@＠]+\s+[\w\u0300-\u036f\u3099-\u309c\-\u2013\u00b7\u30fb]+"
        )
        for line in corpus_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            assert not leading_spaced_mention_re.search(row["clean_content"]), row["clean_content"][:80]
            assert not leading_spaced_mention_re.search(row["masked_content"]), row["masked_content"][:80]

    if compact_path.exists():
        compact_raw = compact_path.read_bytes()
        compact_gz_kb = len(gzip.compress(compact_raw, compresslevel=9)) / 1024.0
        compact_meta = json.loads(compact_raw.decode("utf-8"))
        assert compact_meta["schema_version"] == 1
        assert compact_meta["architecture"] == "linear_copage_v1"
        assert compact_meta["edge_tier"] == "compact_1k"
        assert len(compact_meta["pass1_linear"]["vocab"]) <= 1000
        # Pure model payload <= 15 KB; allow +1 KB for HF repo/cv_metrics envelope
        compact_model_only = {
            k: compact_meta[k]
            for k in (
                "schema_version",
                "edge_tier",
                "dim",
                "mean_s",
                "mean_c",
                "pass1_linear",
                "pass2_copage",
                "pass1_thresholds",
                "thresholds",
            )
        }
        model_gz_kb = (
            len(
                gzip.compress(
                    json.dumps(compact_model_only, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
                    compresslevel=9,
                )
            )
            / 1024.0
        )
        assert model_gz_kb <= 15.0, f"compact_1k pure model gzip too large: {model_gz_kb:.2f} KB"
        assert compact_gz_kb <= 16.0, f"metadata_compact_1k.json gzip too large: {compact_gz_kb:.2f} KB"

    wasm_check = tmp_path / "check_wasm.js"
    wasm_check.write_text(
        f"""
const fs = require('fs');
const assert = require('assert');
const {{ WhaleClientEngine }} = require({json.dumps(str(JS_PATH))});
const engine = new WhaleClientEngine();
const wBuf = fs.readFileSync({json.dumps(str(wasm_path))});
assert.strictEqual(engine.initJiebaWasm(wBuf.buffer.slice(wBuf.byteOffset, wBuf.byteOffset + wBuf.byteLength)), true);
const m = engine.maskText('我刚看完整期关于深度学习与Transformer的视频，逻辑清晰');
assert.ok(m.includes('[N]'), m);
console.log('LOCAL_WASM_OK', m);
""",
        encoding="utf-8",
    )
    proc = subprocess.run([node, str(wasm_check)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_hf_model_and_dataset_cards(tmp_path: Path) -> None:
    """Verify bilingual HF Model Card & Dataset Card generation and corpus conditional listing."""
    from scripts.build_userscript_bundle import _write_hf_dataset_card
    from scripts.distill_model import write_hf_model_card

    model_dir, _, _ = _build_synthetic_f16_model(tmp_path / "ritrieve-zh-v1-m2v", dim=32)
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "model2vec",
                "tokenizer_name": "richinfoai/ritrieve_zh_v1",
                "apply_pca": 32,
                "sif_coefficient": 1e-4,
                "hidden_dim": 32,
                "pooling": "mean",
                "embedding_dtype": "float16",
            }
        ),
        encoding="utf-8",
    )
    model_card = write_hf_model_card(model_dir, repo_id="bili-whale-filter/ritrieve-zh-v1-m2v")
    mc_text = model_card.read_text(encoding="utf-8")
    assert "base_model: richinfoai/ritrieve_zh_v1" in mc_text
    assert "[`richinfoai/ritrieve_zh_v1`](https://huggingface.co/richinfoai/ritrieve_zh_v1)" in mc_text
    assert 'StaticModel.from_pretrained("bili-whale-filter/ritrieve-zh-v1-m2v")' in mc_text
    assert "模型简介" in mc_text and "模型规格" in mc_text

    meta_stub = {
        "schema_version": 1,
        "version": "v0.2.0",
        "generated_at": "2026-11-29T00:00:00+00:00",
        "base_model_repo": "bili-whale-filter/ritrieve-zh-v1-m2v",
        "dataset_repo": "bili-whale-filter/bili-whale-filter-data",
        "architecture": "linear_copage_v1",
        "edge_tier": "standard",
        "dim": 256,
        "n_pos": 100,
        "n_neg": 200,
        "n_videos": 10,
        "verified_only": True,
        "sample_weight_mode": "sqrt_inv",
        "pass1_thresholds": {"tau_low": 0.35, "tau_opt": 0.65, "tau_strict": 0.87},
        "thresholds": {"tau_low": 0.35, "tau_opt": 0.75, "tau_strict": 0.96},
        "cv_metrics": {
            "vocab_size": 1000,
            "pr_auc": 0.97,
            "pass1_oof": {"roc_auc": 0.96, "pr_auc": 0.96, "rec_fpr2": 0.81},
            "pass2_oof_like": {"rec_fpr2": 0.83},
            "pass2_oof_ctime": {"rec_fpr2": 0.84},
        },
    }

    card_no_corpus = tmp_path / "README_no_corpus.md"
    _write_hf_dataset_card(card_no_corpus, meta_stub, None, 100.0, None, corpus_rows=0)
    nc_text = card_no_corpus.read_text(encoding="utf-8")
    assert "corpus.jsonl" not in nc_text
    assert "bili-whale-filter/ritrieve-zh-v1-m2v" in nc_text

    card_with_corpus = tmp_path / "README_with_corpus.md"
    _write_hf_dataset_card(card_with_corpus, meta_stub, None, 100.0, None, corpus_rows=300)
    wc_text = card_with_corpus.read_text(encoding="utf-8")
    assert "`corpus.jsonl`" in wc_text and "300" in wc_text
    assert "隐私脱敏与使用边界声明" in wc_text
