# Bilibili Whale Filter (`bili-whale-filter`)

用于识别和折叠 B 站（Bilibili）评论区中的 AI 总结评论（既包括昵称或正文中带有“大肥鱼 / 小鲸鱼”等人设关键词的账号，也包括使用普通昵称的隐藏 AI 账号）。浏览器安装油猴脚本即可直接使用；仓库同时附带本地抓取、人工复核、交叉验证与数据包构建工具。

---

## 浏览器油猴脚本使用

无需配置 Python 环境，脚本会在浏览器中自动拉取并缓存规则、分词模块（`jieba-wasm`）、基础词向量模型和特征库（数据源为 GitHub / `jsDelivr` 与 Hugging Face / `hf-mirror.com`）。

1. 安装 [Tampermonkey](https://www.tampermonkey.net/)（或 Violentmonkey）后，安装 [`userscript/bili-whale-filter.user.js`](userscript/bili-whale-filter.user.js)。
2. 打开任意 B 站视频或动态页，点击右下角 **「过滤设置」** 悬浮按钮打开控制面板：
   - 在 **「本地资源缓存」** 中可查看规则、分词模块、词向量模型和特征库的加载状态，点击 **「检查更新」** 或 **「清除缓存」**。
   - 展开 **「数据源配置与本地导入」** 可填写自定义仓库/URL，或导入本地构建出的 `.json` / `.safetensors` / `.wasm` 文件进行调试。
   - 可在面板中切换 **「本地样本池更新」** 策略与 **「评论显示方式」**（分级处理 / 全部只打标不折叠 / 疑似也全部折叠）。
3. 勾选 **「调试模式」** 后，可查看每条评论的得分明细并使用 **「标为 AI / 标为真人」** 按钮手动纠错，再通过 **「导出 JSON / 导出 CSV」** 导出标注结果回流到本地数据库。

---

## 工作原理

- **规则与向量两步识别**：
  - **规则匹配（通道 A）**：基于 [`config/anchor_rules.json`](config/anchor_rules.json) 的昵称、组合与自曝规则即时拦截明牌 AI 账号，同时排除人类 `@大肥鱼` 等召唤指令和重复刷屏。
  - **双视图向量判别（通道 B）**：先清洗表面人设词并用 `jieba` 词性 + 白名单将实体词替换为 `[N]` 掩码，结合句式结构（`e_struct`）与原文语义（`e_content`）两个视角对比正负样本库，并结合视频标题、简介及按需懒加载的视频字幕完成评分。
- **纯 CPU 默认模型 + 可选大模型**：
  - 默认采用纯 CPU 静态词向量模型 `Model2Vec`（`ritrieve-zh-v1-m2v`），Python CLI 与油猴脚本共用同一套 `model.safetensors` 和 `tokenizer.json`，无需 GPU 或 PyTorch。
  - 本地训练与评测也支持安装 `.[teacher]` 扩展后切换至任意 Hugging Face / SentenceTransformer 模型；[`scripts/distill_ritrieve.py`](scripts/distill_ritrieve.py) 用于将 Teacher 模型蒸馏为静态词向量。
- **标准文件格式与 IndexedDB 缓存**：
  - 浏览器端通过 `IndexedDB` 长期缓存 `anchor_rules.json`、`jieba_rs_wasm_bg.wasm`、模型权重（`bili-whale-filter/ritrieve-zh-v1-m2v`）和特征库（`bili-whale-filter/bili-whale-filter-data` 中的 `metadata.json` 与 `pool.safetensors`），12 小时检查一次远端更新。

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
pip install -e ".[distill]"   # 从 Teacher 模型蒸馏静态词向量
pip install -e ".[web]"       # FastAPI 本地网页复核台
pip install -e ".[all]"       # 安装全部可选组件
```

### 2. 配置个人凭证

运行 CLI 命令前，需先复制配置模板创建 `config/settings.yaml` 并填入 B 站 Cookie

### 3. 常用命令

```bash
# 从热门/排行榜或指定 BV 号预检并抓取视频评论
python -m src.cli crawl --max-videos 20 --bvid BV1xxxxxxxxx

# 扫描并清理重复评论、刷屏与 @机器人误判，并重新清洗文本
python -m src.cli dedup

# 终端逐条复核或启动本地网页复核台 (需安装 .[web])
python -m src.cli review
python -m src.cli web-review --port 7860

# 使用默认 m2v 后端构建向量池并运行留一法交叉验证
python -m src.cli build-pool
python -m src.cli evaluate

# 检测指定视频评论
python -m src.cli inspect --bvid BV1xxxxxxxxx

# 校准分类器并导出 Hugging Face 数据集与同步油猴脚本
python -m src.cli export-assets --pool-mode full_int8 --hf-repo your-org/bili-whale-filter-data --push-hf
```

- 若已安装 `.[teacher]` 并在 `config/settings.yaml` 中设置 `embedding.teacher_model_name_or_path`，可在 `build-pool`、`evaluate`、`inspect` 等命令中加 `--backend teacher` 切换后端（向量缓存会按后端隔离保存）：

```bash
python -m src.cli build-pool --backend teacher
python -m src.cli evaluate --backend teacher
```

- `--pool-mode full_int8`（默认）：导出均值中心化并量化为 `int8` 的全量双视图正负样本池。
- `--pool-mode proto_f32`：导出 32 簇 K-Means `float32` 原型矩阵，适合更小体积部署；可加 `--no-corpus` 跳过导出脱敏语料 `corpus.jsonl`。
- 导入油猴脚本导出的手动标注 JSON/CSV 并锁定入库：

```bash
python -m src.cli import-userscript-feedback --input bili_whale_feedback_YYYY-MM-DD.json
```

- 重新蒸馏静态词向量模型并可选推送至 Hugging Face：

```bash
python scripts/distill_ritrieve.py --device auto --output-dir data/models/ritrieve-zh-v1-m2v --push-hf your-org/ritrieve-zh-v1-m2v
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

- [`Alterssss/dsh-bili-whale`](https://github.com/Alterssss/dsh-bili-whale)：DeepSeek Harness 自动刷 B 站插件（读取视频字幕、弹幕与热评并按偏好挑选视频发 `@你` 评论）。了解其工作流后，明确了预检采样流程以及将视频元信息、字幕与评论相关度作为判别特征的设计方向。
- [`liyupi/dafeiyu-cleaner`](https://github.com/liyupi/dafeiyu-cleaner)：针对“大肥鱼”AI 评论的浏览器扩展（本地规则匹配结合可选 DeepSeek API 精判，并支持隐藏 `@大肥鱼` 类召唤评论）。参考其规则识别与召唤评论处理思路整理了本地规则与排除逻辑，并用静态词向量匹配识别未带明显人设词的评论，无需逐条请求远程大模型 API。
- [`ddddng/BiliFilter`](https://github.com/ddddng/BiliFilter)：基于本地 LLM 的 B 站弹幕过滤油猴脚本。借鉴其“油猴脚本配合本地推理、不依赖远程 API”的思路迁移至评论区场景，并改用轻量静态词向量与本地样本库匹配以降低浏览器运行开销。

## License

[MIT License](LICENSE)
