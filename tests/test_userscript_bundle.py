"""CI-safe tests for standard Safetensors/JSONL export, Node.js engine, and desensitization."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from safetensors import safe_open
from safetensors.numpy import save_file

from scripts.build_userscript_bundle import build_userscript_bundle
from src.config import load_anchor_rules
from src.embedding.wordpiece import encode_with_wordpiece_f32
from src.preprocessing.cleaner import TextCleaner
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
        "。", "，", "！", "？", "：", "、", "@",
    ]
    # Deduplicate keeping deterministic index assignment
    vocab: dict[str, int] = {}
    for tok in tokens:
        if tok not in vocab:
            vocab[tok] = len(vocab)

    rng = np.random.default_rng(42)
    emb_f32 = rng.normal(0.0, 1.0, size=(len(vocab), dim)).astype(np.float32)
    # Give structural-rhetoric vs casual-human tokens gentle directional bias for deterministic separation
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


@pytest.mark.parametrize("pool_mode", ["full_int8", "proto_f32"])
def test_standard_asset_export_and_desensitization(tmp_path: Path, pool_mode: str) -> None:
    model_dir, _, _ = _build_synthetic_f16_model(tmp_path / "m2v_model", dim=32)
    db_path = tmp_path / "synthetic.db"
    _seed_synthetic_db(db_path)
    out_dir = tmp_path / f"out_{pool_mode}"

    res = build_userscript_bundle(
        output_dir=out_dir,
        model_dir=model_dir,
        db_path=db_path,
        pool_mode=pool_mode,
        export_corpus=True,
    )

    dataset_dir = Path(res["dataset_dir"])
    pool_path = Path(res["pool_safetensors_path"])
    meta_path = Path(res["metadata_path"])
    corpus_path = Path(res["corpus_jsonl_path"])

    assert pool_path.exists()
    assert meta_path.exists()
    assert corpus_path.exists()
    assert (dataset_dir / "README.md").exists()
    assert (out_dir / "bili-whale-filter.user.js").exists()
    assert (out_dir / "anchor_rules.json").exists()

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["schema_version"] == 2
    assert meta["pool_mode"] == pool_mode
    assert meta["dim"] == 32
    assert "pos_rpids" not in meta and "neg_rpids" not in meta
    assert len(meta["stage1_lr"]["features"]) == len(meta["stage1_lr"]["weights"])

    with safe_open(pool_path, framework="numpy") as sf:
        keys = set(sf.keys())
        assert "mean_s" in keys and "mean_c" in keys
        assert sf.get_tensor("mean_s").dtype == np.float32
        if pool_mode == "full_int8":
            assert {"pos_struct", "neg_struct", "pos_content", "neg_content"}.issubset(keys)
            assert sf.get_tensor("pos_struct").dtype == np.int8
        else:
            assert {"proto_s_pos", "proto_s_neg", "proto_c_pos", "proto_c_neg"}.issubset(keys)
            assert sf.get_tensor("proto_s_pos").dtype == np.float32

    corpus_lines = [
        json.loads(line)
        for line in corpus_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(corpus_lines) == meta["n_pos"] + meta["n_neg"]
    for row in corpus_lines:
        assert {"clean_content", "masked_content", "label", "s_rhetoric", "s_punct", "s_meta"}.issubset(row)
        for forbidden in ("rpid", "bvid", "uname", "mid", "raw_content"):
            assert forbidden not in row
        assert "@" not in row["clean_content"]
        assert "@" not in row["masked_content"]


def _require_node() -> str:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js runtime not available")
    return node


@pytest.mark.parametrize("pool_mode", ["full_int8", "proto_f32"])
def test_userscript_node_standard_assets_and_parity(tmp_path: Path, pool_mode: str) -> None:
    node = _require_node()
    model_dir, vocab, emb_f32 = _build_synthetic_f16_model(tmp_path / "m2v_model", dim=32)
    db_path = tmp_path / "synthetic.db"
    _seed_synthetic_db(db_path)
    out_dir = tmp_path / f"dist_{pool_mode}"

    res = build_userscript_bundle(
        output_dir=out_dir,
        model_dir=model_dir,
        db_path=db_path,
        pool_mode=pool_mode,
        export_corpus=False,
    )

    sample_texts = [
        "总结如下，这个视频从多个角度分析了技术路线图。",
        "[N]的[N]真不错，逻辑非常清晰。",
        "卧槽最后那个转场帅炸了",
    ]
    py_vecs = encode_with_wordpiece_f32(
        sample_texts, emb_f32, vocab, unk_id=int(vocab.get("[UNK]", 1))
    )

    js_script = tmp_path / f"verify_{pool_mode}.js"
    js_script.write_text(
        f"""
const fs = require('fs');
const assert = require('assert');
const {{ WhaleClientEngine, parseSafetensors }} = require({json.dumps(str(JS_PATH))});

const toAB = (p) => {{
  const b = fs.readFileSync(p);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
}};

// 1. Instant Channel A runs BEFORE model weights or dataset load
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
assert.ok(earlyAnchor);
assert.strictEqual(earlyAnchor.isAi, true);
assert.strictEqual(earlyAnchor.source, 'anchor_nickname');

// Unlabeled comment waits quietly until weights arrive
const earlyGray = engine.scoreComment({{
  rpid: 1002,
  uname: '路人测试号',
  rawContent: '整体逻辑非常清晰，从这个角度看细节干货满满。',
  userLevel: 4,
  likeCount: 1,
}});
assert.strictEqual(earlyGray, null);

// 2. Load 4 standard assets incrementally
const rulesJson = JSON.parse(fs.readFileSync({json.dumps(str(RULES_PATH))}, 'utf8'));
const tokJson = JSON.parse(fs.readFileSync({json.dumps(str(model_dir / "tokenizer.json"))}, 'utf8'));
const modelBuf = toAB({json.dumps(str(model_dir / "model.safetensors"))});
const metaJson = JSON.parse(fs.readFileSync({json.dumps(res["metadata_path"])}, 'utf8'));
const poolBuf = toAB({json.dumps(res["pool_safetensors_path"])});

const parsedPool = parseSafetensors(poolBuf);
assert.ok(parsedPool.mean_s && parsedPool.mean_c);

engine.loadStandardAssets({{
  rulesJson,
  tokenizerJson: tokJson,
  modelSafetensors: modelBuf,
  metadataJson: metaJson,
  poolSafetensors: poolBuf,
}});
assert.strictEqual(engine.modelLoaded, true);
assert.strictEqual(engine.dataLoaded, true);
assert.strictEqual(engine.loaded, true);

// 3. F16 WordPiece Parity vs Python
const sampleTexts = {json.dumps(sample_texts, ensure_ascii=False)};
const pyVecs = {json.dumps(py_vecs.tolist())};
for (let i = 0; i < sampleTexts.length; i++) {{
  const jsVec = engine.encodeText(sampleTexts[i]);
  let maxDiff = 0.0;
  for (let d = 0; d < pyVecs[i].length; d++) {{
    maxDiff = Math.max(maxDiff, Math.abs(jsVec[d] - pyVecs[i][d]));
  }}
  assert.ok(maxDiff < 1e-5, 'Embedding F16 parity drift=' + maxDiff);
}}

// 4. Full Channel A + B scoring, summon protection & manual override undo
const rSummon = engine.scoreComment({{
  rpid: 1003,
  uname: '好奇的同学',
  rawContent: '@小明的大肥鱼 总结一下这个视频',
  userLevel: 5,
  likeCount: 2,
}});
assert.strictEqual(rSummon.isAi, false);
assert.strictEqual(rSummon.source, 'human_summon_bot');

const rHuman = engine.scoreComment({{
  rpid: 1004,
  uname: '普通观众甲',
  rawContent: '卧槽最后那个转场帅炸了',
  userLevel: 6,
  likeCount: 8,
}});
assert.ok(rHuman && typeof rHuman.prob === 'number');

const rGrayAfter = engine.scoreComment({{
  rpid: 1002,
  uname: '路人测试号',
  rawContent: '整体逻辑非常清晰，从这个角度看细节干货满满。',
  userLevel: 4,
  likeCount: 1,
}});
assert.ok(rGrayAfter && rGrayAfter.source === 'hybrid_stage1');

engine.addManualSample({{
  rpid: 2001,
  uname: '匿名样本',
  rawContent: '从叙事逻辑角度看整体结构干货满满。',
  userLevel: 2,
  likeCount: 0,
}}, 1);
const overridden = engine.scoreComment({{ rpid: 2001, uname: '匿名样本', rawContent: '从叙事逻辑角度看整体结构干货满满。' }});
assert.strictEqual(overridden.source, 'manual_override');
assert.strictEqual(overridden.isAi, true);
engine.removeManualSample(2001);
const undone = engine.scoreComment({{ rpid: 2001, uname: '匿名样本', rawContent: '从叙事逻辑角度看整体结构干货满满。' }});
assert.strictEqual(undone.source, 'hybrid_stage1');

const exportRows = engine.exportManualRecords();
assert.ok(Array.isArray(exportRows));
console.log('NODE_STANDARD_OK', metaJson.pool_mode, metaJson.version);
""",
        encoding="utf-8",
    )

    proc = subprocess.run([node, str(js_script)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Node failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    assert "NODE_STANDARD_OK" in proc.stdout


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
            tags="科技",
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
    """Optional maintainer test validating locally exported HF dataset & jieba-wasm parity."""
    pool_path = PROJECT_ROOT / "dist" / "hf_dataset" / "pool.safetensors"
    meta_path = PROJECT_ROOT / "dist" / "hf_dataset" / "metadata.json"
    wasm_path = PROJECT_ROOT / "data" / "models" / "jieba_rs_wasm_bg.wasm"
    if not (pool_path.exists() and meta_path.exists() and wasm_path.exists()):
        pytest.skip("Local release assets not present")

    node = _require_node()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["cv_metrics"]["roc_auc"] >= 0.90
    assert meta["cv_metrics"]["fpr"] <= 0.03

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
