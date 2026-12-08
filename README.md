# Bilibili Whale Filter (`bili-whale-filter`)

用于识别和折叠 B 站（Bilibili）评论区中的 AI 总结评论，既包括昵称或正文中带有“大肥鱼 / 小鲸鱼”等人设关键词的明牌账号，也包括使用普通昵称的隐藏 AI 账号。安装浏览器油猴脚本即可直接使用；仓库同时提供本地采集、人工复核、交叉验证与模型构建工具。

---

## 浏览器油猴脚本使用

脚本会自动下载并缓存规则、分词模块、词向量权重和分类模型（数据源为 GitHub / `jsDelivr` 与 Hugging Face / `hf-mirror.com`）.

1. 安装 [Tampermonkey](https://www.tampermonkey.net/)（或 Violentmonkey）后， [点击安装脚本](https://raw.githubusercontent.com/bili-whale-filter/bili-whale-filter/main/userscript/bili-whale-filter.user.js)。
2. 下载资源需要在油猴中提供权限，在弹窗请求时点击 **「允许」** 即可；若未弹窗，可在油猴设置中手动添加 `https://cdn.jsdelivr.net/gh/` 与 `https://hf-mirror.com/` 的访问权限。
3. 打开任意 B 站视频或动态页，点击悬浮的 **「过滤设置」** 按钮：
   - 顶部展示详细信息。
   - 在 **「判定阈值」** 中可拖动 **「可能 AI 阈值」** 与 **「大概率 AI 阈值」** 滑块，调节判定的严格程度。
   - 可切换 **「显示方式」**（分级处理 / 仅打标 / 全部折叠）、**「模型档位」**（标准版 / 轻量版）以及 **「同页相似评论聚合复判」** 开关。
   - 在 **「数据与标注」** 中可检查更新或导出标注；展开 **「数据源配置、本地导入与组件状态」** 可自定义源、导入本地文件或清除缓存。
4. 开启 **「调试模式」** 后，可查看每条评论的得分明细，并使用 **「标为 AI / 标为真人」** 按钮手动纠错，可通过 **「导出 JSON / 导出 CSV」** 导出标注结果。

---

## 工作原理

- **三步本地判别流程**：
  - **规则拦截**：依据 [`config/anchor_rules.json`](config/anchor_rules.json) 中的昵称、组合特征与自曝词条，即时识别明牌 AI 账号；同时跳过真人 `@大肥鱼` 等召唤指令以及纯重复刷屏，避免误判。
  - **单条文本初筛**：先清洗表面人设词，并用 `jieba` 分词将视频主题相关的实体词替换为占位符，避免模型只记话题词；再结合 `Model2Vec` 静态词向量、字符 TF-IDF 特征、修辞与标点风格，以及评论与视频标题的相关度，在评论加载时即刻完成本地打分。
  - **同页相似评论聚合复判**：当同一评论区加载到足够数量的长评论时，脚本会按当前浏览顺序（兼容“按热度”与“按时间”排序切换）分批比对同页评论的语义与字面重合度，识别多个账号围绕相近内容做同义改写、抱团发言的行为，同时过滤纯复制玩梗并保护高赞原评，结合初筛结果完成二次复判。评论数较少的页面、短评与楼中楼则直接保留初筛得分。
- **纯 CPU 静态词向量 + 可选大模型后端**：
  - 默认使用纯 CPU 静态词向量模型 `Model2Vec`（`ritrieve-zh-v1-m2v`），Python CLI 与油猴脚本共用同一套 `model.safetensors` 和 `tokenizer.json`，无需 GPU 或 PyTorch。
  - 本地离线评测也支持安装 `.[teacher]` 扩展后切换至任意 Hugging Face / SentenceTransformer 模型；[`scripts/distill_model.py`](scripts/distill_model.py) 用于将大模型蒸馏为静态词向量。
- **轻量化开放文件与 IndexedDB 缓存**：
  - 浏览器端通过 `IndexedDB` 长期缓存规则（`anchor_rules.json`，同时控制人设剥离、召唤排除与修辞特征正则）、分词模块（`jieba_rs_wasm_bg.wasm`）、词向量权重（`bili-whale-filter/ritrieve-zh-v1-m2v`）和纯 JSON 分类模型（`bili-whale-filter/bili-whale-filter-data` 中的标准版 `metadata.json` 或轻量版 `metadata_compact_1k.json`，Gzip 压缩后分别约 `100~110 KB` 与 `15 KB`，随训练词表规模动态变化），每 12 小时静默检查一次远端更新。
- **适用边界说明**：
  - 当前内置规则与修辞/词表特征主要针对 B 站常见的“总结体、课代表、议论文风”及同页改写抱团型 AI 评论；对于极短的口语化 AI 灌水评论，召回率会明显低于长总结评论，必要时可在面板中调低阈值或手动标注扩充样本。

---

## 本地采集、复核与构建（Python CLI）

### 1. 安装依赖

```bash
# 默认核心安装（纯 CPU Model2Vec + CLI + 数据集导出）
pip install -e .

# 开发与测试依赖（pytest + ruff）
pip install -e ".[dev]"

# 可选扩展组：
pip install -e ".[teacher]"   # PyTorch + Transformers / SentenceTransformer 后端
pip install -e ".[distill]"   # 从大模型蒸馏静态词向量
pip install -e ".[web]"       # FastAPI 本地网页复核台
pip install -e ".[all]"       # 安装全部可选组件
```

### 2. 配置个人凭证

运行 CLI 命令前，需先复制配置模板创建 `config/settings.yaml` 并填入 B 站 Cookie。

### 3. 常用命令

```bash
# 从热门/排行榜或指定 BV 号预检并抓取视频评论
python -m src.cli crawl --max-videos 20 --bvid BV1xxxxxxxxx

# 扫描并清理重复评论、刷屏与 @机器人误判，并重新清洗文本
python -m src.cli dedup

# 终端逐条复核或启动本地网页复核台（需安装 .[web]）
python -m src.cli review
python -m src.cli web-review --port 7860

# 使用默认 m2v 后端构建本地向量池并运行留一法交叉验证
python -m src.cli build-pool
python -m src.cli evaluate

# 检测指定视频评论
python -m src.cli inspect --bvid BV1xxxxxxxxx

# 训练分类模型、导出纯 JSON 数据集并同步油猴脚本
python -m src.cli export-assets --version v0.2.0 --hf-repo your-org/bili-whale-filter-data --push-hf
```

- 若已安装 `.[teacher]` 并在 `config/settings.yaml` 中设置 `embedding.teacher_model_name_or_path`，可在 `build-pool`、`evaluate`、`inspect` 等命令中加 `--backend teacher` 切换后端（向量缓存会按后端隔离保存）：

```bash
python -m src.cli build-pool --backend teacher
python -m src.cli evaluate --backend teacher
```

- `export-assets`（别名 `build-userscript`）默认仅使用已人工复核锁定的标注样本进行训练，并对高频视频自动降权平衡；同时导出标准版 `metadata.json`、轻量版 `metadata_compact_1k.json` 以及脱敏语料 `corpus.jsonl`，可按需添加 `--no-compact-1k`、`--no-corpus` 或 `--include-unreviewed`。
- 导入油猴脚本导出的手动标注 JSON/CSV 并锁定入库：

```bash
python -m src.cli import-userscript-feedback --input bili_whale_feedback_YYYY-MM-DD.json
```

- 重新蒸馏静态词向量模型并可选推送至 Hugging Face：

```bash
python scripts/distill_model.py --device auto --output-dir data/models/ritrieve-zh-v1-m2v --push-hf your-org/ritrieve-zh-v1-m2v
```

---

## 测试与检查

单元测试基于合成数据与临时小模型运行。若需验证 Node.js 端推理一致性，需安装 Node.js >= 18：

```bash
cp config/settings.example.yaml config/settings.yaml
pytest -m "not local_release"
ruff check src scripts tests
node --check userscript/bili-whale-filter.user.js
```

## 参考与致谢

- [`Alterssss/dsh-bili-whale`](https://github.com/Alterssss/dsh-bili-whale)：DeepSeek Harness 自动刷 B 站插件（读取视频字幕、弹幕与热评并按偏好挑选视频发 `@主人` 评论）。了解其工作流后，明确了预检采样流程以及将视频元信息、字幕与评论相关度作为判别特征的设计方向。
- [`liyupi/dafeiyu-cleaner`](https://github.com/liyupi/dafeiyu-cleaner)：针对“大肥鱼”AI 评论的浏览器扩展（本地规则匹配结合可选 DeepSeek API 精判，并支持隐藏 `@大肥鱼` 类召唤评论）。参考其规则识别与召唤评论处理思路整理了本地规则与排除逻辑，并用轻量静态词向量与本地分类模型识别未带明显人设词的评论，无需逐条请求远程大模型 API。
- [`ddddng/BiliFilter`](https://github.com/ddddng/BiliFilter)：基于本地 LLM 的 B 站弹幕过滤油猴脚本。借鉴其“油猴脚本配合本地推理、不依赖远程 API”的思路迁移至评论区场景，并改用轻量化静态词向量与分类模型以降低浏览器运行开销。

## License

[MIT License](LICENSE)
