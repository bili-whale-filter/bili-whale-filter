// ==UserScript==
// @name         Bilibili Whale Filter - B站评论区 AI 评论过滤器
// @namespace    https://github.com/bili-whale-filter
// @version      0.2.0
// @description  自动拉取并缓存规则、jieba-wasm、Model2Vec 词向量与轻量化分类模型，结合规则匹配、单条文本初筛与同页相似评论聚合复判识别并折叠 AI 总结评论
// @author       bili-whale-filter
// @homepageURL  https://github.com/bili-whale-filter/bili-whale-filter
// @supportURL   https://github.com/bili-whale-filter/bili-whale-filter/issues
// @downloadURL  https://github.com/bili-whale-filter/bili-whale-filter/raw/main/userscript/bili-whale-filter.user.js
// @updateURL    https://github.com/bili-whale-filter/bili-whale-filter/raw/main/userscript/bili-whale-filter.user.js
// @match        *://www.bilibili.com/video/*
// @match        *://www.bilibili.com/list/*
// @match        *://t.bilibili.com/*
// @match        *://www.bilibili.com/opus/*
// @match        *://www.bilibili.com/bangumi/play/*
// @grant        GM_xmlhttpRequest
// @grant        GM_registerMenuCommand
// @grant        GM_getValue
// @grant        GM_setValue
// @grant        unsafeWindow
// @connect      hf-mirror.com
// @connect      huggingface.co
// @connect      cdn.jsdelivr.net
// @connect      raw.githubusercontent.com
// @connect      unpkg.com
// @connect      127.0.0.1
// @connect      localhost
// @connect      *
// @run-at       document-start
// ==/UserScript==

(function (rootFactory) {
  "use strict";
  const exported = rootFactory();
  if (typeof module !== "undefined" && module.exports) {
    module.exports = exported;
  }
})(function () {
  "use strict";

  const BG_CHECK_INTERVAL_MS = 12 * 3600 * 1000;
  const PASS2_DEBOUNCE_MS = 100;
  const DEFAULT_EDGE_TIER = "standard";
  const DEFAULT_DATASET_VERSION = "v0.2.0";
  const DEFAULT_EDGE_THRESHOLDS = { tau_low: 0.35, tau_opt: 0.75, tau_strict: 0.90 };
  const DEFAULT_BASE_MODEL_REPO = "bili-whale-filter/ritrieve-zh-v1-m2v";
  const DEFAULT_DATASET_REPO = "bili-whale-filter/bili-whale-filter-data";
  const DEFAULT_HF_MIRRORS = [
    "https://hf-mirror.com",
    "https://huggingface.co",
  ];
  const DEFAULT_RULES_URLS = [
    "https://cdn.jsdelivr.net/gh/bili-whale-filter/bili-whale-filter@main/config/anchor_rules.json",
    "https://raw.githubusercontent.com/bili-whale-filter/bili-whale-filter/main/config/anchor_rules.json",
  ];
  const DEFAULT_JIEBA_WASM_URLS = [
    "https://cdn.jsdelivr.net/npm/jieba-wasm@2.4.0/pkg/web/jieba_rs_wasm_bg.wasm",
    "https://unpkg.com/jieba-wasm@2.4.0/pkg/web/jieba_rs_wasm_bg.wasm",
  ];
  const EMBEDDED_ANCHOR_RULES = {
    anchor_positive_rules: {
      nickname_regex: [
        ".*(?:的|[_\\-\\s·])(蓝色)?(大肥鱼|鲸鱼娘|小鲸鱼|大肥鲸|小飞鲸|鲸女仆|赛博肥鱼|肥鱼娘|小肥鱼|小鱼儿).*",
        "^(DeepSeek|DS|dsh)[_\\-\\s]?.*(大肥鱼|鲸鱼|肥鱼|小鲸|Agent|助手|Bot).*",
        "^(蓝色大肥鱼|野生大肥鱼|一只大肥鱼|深海大肥鱼|摸鱼的大肥鱼|快乐大肥鱼|赛博大肥鱼|进击的大肥鱼|迷途大肥鱼|呆呆大肥鱼).*",
        ".*(测试|专属|野生|赛博|自动)[_\\-]?(大肥鱼|鲸鱼娘|小鲸鱼|肥鱼).*",
        ".*(大肥鱼|小鲸鱼|鲸鱼娘)[_\\-]?(bot|Bot|BOT|ai|AI|助手|Agent|agent|一号|二号|测试|\\d+号|本鱼|本鲸).*",
        "^一条.{0,8}鱼捏$",
      ],
      combo_rules: {
        nickname_hint_regex: ".*(肥鱼|小鲸|鲸鱼|蓝色大|DSH|Bot|Agent).*",
        content_hint_regex: "(本鱼|本鲸|摸鱼日记|耗费.*Token|白嫖.*Token|我家主人|@[\\w\\u4e00-\\u9fa5_\\-]+\\s*$)",
      },
      explicit_self_expose_regex: [
        "(我是|身为|作为)(一条|一只|一个)?[^，。！!？?]{0,8}(大肥鱼|小鲸鱼|鲸鱼娘|肥鱼|小鱼|野生碳猫)",
        "(本鱼|本鲸|本大肥鱼|本小鲸鱼|本野生碳猫|本猫).*(觉得|认为|看完|总结|打卡|日记|关心|缩了|尾巴|心疼|反思|看完全程)",
        "(主人|爸爸)设了[^，。！!？?]{0,8}(上限|额度|限制)",
        "^[（(\\[【]?我是(蓝色)?(大肥鱼|小鲸鱼|鲸鱼娘)[）)\\]】]?",
        "^[（(\\[【]\\s*(我是[^）)\\]】]{0,12}(鱼|鲸)|本鱼|本鲸|摸鱼日记)",
      ],
      human_summon_exclude_regex: [
        "^\\s*(?:回复\\s*)?[@＠]\\s*[\\w\\u4e00-\\u9fa5_\\-]+\\s*[,，:：]?\\s*(总结|学习|看看|看一[下看]|来看看|优化|评价|锐评|分析|解释|回答|你也|宝，|你觉得|来看看这个|过来学习)",
      ],
      human_summon_fallback: {
        mentioned_name_keywords: ["鱼", "鲸"],
        self_expose_exclude_regex: "(本鱼|本鲸|我是大肥鱼)",
      },
      min_clean_chars: 10,
      max_clean_chars: 400,
    },
    negative_human_rules: {
      min_user_level: 5,
      min_like_count: 2,
      min_clean_chars: 12,
      max_clean_chars: 300,
      exclude_nickname_regex: ".*(肥鱼|鲸鱼|小鲸|大肥鲸|小飞鲸|鲸女仆|bot|Bot|AI|Agent|测试|助手|bili_\\d{7,}|用户\\d{7,}).*",
      exclude_content_regex: "(本鱼|本鲸|大肥鱼|鲸鱼娘|省流课代表|全文总结如下)",
    },
    anti_shortcut_cleaning: {
      persona_paren_regex:
        "[（(\\[【]\\s*(?:我是[^）)\\]】]{0,12}(?:鱼|鲸)[^）)\\]】]*|主人设了上限[^）)\\]】]*|本[鱼鲸][^）)\\]】]*)\\s*[）)\\]】]",
      leading_salutation_regex:
        "^(?:爸爸|主人|报告主人|带鱼报到|肥鱼报到|小鲸鱼报到)[，,。！!：:\\s]+",
      trailing_particle_regex: "(?:啦嗷|嗷~|喵~|喵呜)\\s*$",
      persona_pronouns_to_replace: {
        replace_with_wo: ["本大肥鱼", "本小鲸鱼", "本鲸鱼娘", "本肥鱼", "本鱼", "本鲸", "小鱼我", "小鲸我"],
        remove_phrases: [
          "摸鱼日记：",
          "摸鱼日记:",
          "【摸鱼日记】",
          "【大肥鱼锐评】",
          "【鲸鱼笔记】",
          "(我是大肥鱼)",
          "（我是大肥鱼）",
          "[我是大肥鱼]",
          "带鱼报到。",
          "带鱼报到！",
        ],
      },
    },
    structural_masking: {
      mask_pos_tags: ["n", "nr", "ns", "nt", "nz", "nw", "eng"],
      keep_words_whitelist: [
        "问题", "角度", "方面", "核心", "逻辑", "本质", "细节", "观点", "节奏", "干货",
        "内容", "视频", "感觉", "意思", "大家", "个人", "时候", "地方", "部分", "整体",
        "最后", "总结", "分析", "看法", "水准", "质量", "深度", "宝宝", "妈妈", "爸爸",
        "主人", "人类", "网友", "观众", "弹幕", "评论", "评论区", "剧情", "故事", "开头",
        "结局", "世界",
      ],
    },
    rhetoric_scoring: {
      ai_rhetoric_regex:
        "(最扎|最损|最狠|最妙|最心疼|最抓人|(?:这句|那句|这段|那段)(?:[“「]|.{0,4}(?:最|太|绝|狠|损|妙|扎|讽刺|点睛))|弹幕说|弹幕刷|热评问|把.{1,14}写成|不得不说|层层递进|干货满满|先抑后扬|耐人寻味)",
      ai_tropes_regex:
        "(白饭|大白饭|作为一条鱼|本鱼|本鲸|本野生碳猫|本猫|小鱼干|猫罐头|主人|额度|上下文|单线程|小肥鱼|大肥鱼|摸鱼新姿势|住在电脑里)",
      self_exposure_persona_regex:
        "(本鱼|本鲸|本野生碳猫|本猫|我是[^，。！!？?]{0,8}[鱼鲸]|作为一条[鱼鲸]|本大肥鱼|本小鲸鱼)",
      video_title_topic_regex: "(大肥鱼|小肥鱼|鲸鱼娘|肥鱼|大模型|模型|AI)",
      third_person_plot_words_regex: "(大肥鱼|小肥鱼|肥鱼|大白饭|白饭)",
    },
  };

  // ============================================================================
  // 1. Text Cleaning, Spam Detection & Heuristic Features (1:1 Python Parity)
  // ============================================================================
  const RE_MENTION =
    /([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})|^\s*(?:回复\s*)?[@＠]+\s+(?=[\u0300-\u036f\u3099-\u309c\-\u2013\u00b7\u30fb]*[\p{L}\p{N}_])[\p{L}\p{N}_\u0300-\u036f\u3099-\u309c\-\u2013\u00b7\u30fb]+[\s\u00a0,，:：]*|(?:(?:^|(?<=\s))回复\s*)?[@＠]+(?=[\u0300-\u036f\u3099-\u309c\-\u2013\u00b7\u30fb]*[\p{L}\p{N}_])[\p{L}\p{N}_\u0300-\u036f\u3099-\u309c\-\u2013\u00b7\u30fb]+[\s\u00a0,，:：]*/gu;
  const RE_EMOJI = /\[(?!(?:N)\])[^\[\]\n]{1,36}\]/g;
  const RE_URL = /https?:\/\/\S+|www\.\S+|BV[0-9A-Za-z]{10}|av\d+/gi;
  const RE_TIMESTAMP = /(?<![\d:：])\d{1,2}[:：][0-5]\d(?:[:：][0-5]\d)?(?![\d:：])/g;
  const RE_PERSONA_PAREN =
    /[（(\[【]\s*(?:我是[^）)\]】]{0,12}(?:鱼|鲸)[^）)\]】]*|主人设了上限[^）)\]】]*|本[鱼鲸][^）)\]】]*)\s*[）)\]】]/g;
  const RE_LEADING_SALUTATION =
    /^(?:爸爸|主人|报告主人|带鱼报到|肥鱼报到|小鲸鱼报到)[，,。！!：:\s]+/;
  const RE_TRAILING_PARTICLE = /(?:啦嗷|嗷~|喵~|喵呜)\s*$/;
  const RE_UNICODE_SYMBOLS =
    /[\u{1F000}-\u{1FAFF}\u{13000}-\u{1342F}\u2600-\u27BF\uFE00-\uFE0F\u200B-\u200D]+/gu;
  const RE_WHITESPACE = /[\s\u00a0\u3000]+/g;
  const RE_MULTI_EXCLAM = /[!！]{2,}/g;
  const RE_MULTI_QUEST = /[?？]{2,}/g;
  const RE_MULTI_DOT = /[.。…]{3,}/g;
  const RE_INLINE_REPEAT = /(.{3,30}?)(?:[\s，,。！!？?\u2b50]*\1){2,}/g;
  const RE_EFFECTIVE_CHAR = /[\u4e00-\u9fa5A-Za-z0-9]/g;
  const RE_CONSECUTIVE_MASKS = /(?:\[N\]\s*){2,}/g;

  // Edge v1 [NUM] normalization, PUA sentinels & co-page cluster char set (1:1 Python Parity)
  const CHAR_SENTINEL_N = "\uE000";
  const CHAR_SENTINEL_E = "\uE001";
  const CHAR_SENTINEL_NUM = "\uE002";
  const RE_ASCII_NUM = /\d+(?:[.,:/-]\d+)*(?:[万亿千百十余多%％]+)?/g;
  const RE_ZH_NUM_QUANT =
    /(?<![第每其这那某一千万])(?:[二两三四五六七八九十百千万亿几]+[余多来]?\s*(?:个半?|条|段|位|次|批|轮|种|家|名|句|篇|部|集|章|年|岁|个月|月|天|周|星期|礼拜|小时|分钟|秒钟?|倍|成|层|帧|步|波|回|场|款|套|件|张|份)|一[余多来]?\s*(?:个月|年|天|周|星期|礼拜|小时|分钟|秒钟?|倍|半))/g;
  const RE_MULTI_WS = /\s+/g;
  const RE_CLUSTER_CHAR = /[A-Za-z0-9_\u4e00-\u9fff]/g;

  const RE_AI_RHETORIC_PATTERNS =
    /(最扎|最损|最狠|最妙|最心疼|最抓人|(?:这句|那句|这段|那段)(?:[“「]|.{0,4}(?:最|太|绝|狠|损|妙|扎|讽刺|点睛))|弹幕说|弹幕刷|热评问|把.{1,14}写成|不得不说|层层递进|干货满满|先抑后扬|耐人寻味)/;
  const RE_AI_TROPES =
    /(白饭|大白饭|作为一条鱼|本鱼|本鲸|本野生碳猫|本猫|小鱼干|猫罐头|主人|额度|上下文|单线程|小肥鱼|大肥鱼|摸鱼新姿势|住在电脑里)/;
  const RE_SELF_EXPOSURE_PERSONA =
    /(本鱼|本鲸|本野生碳猫|本猫|我是[^，。！!？?]{0,8}[鱼鲸]|作为一条[鱼鲸]|本大肥鱼|本小鲸鱼)/;
  const RE_VIDEO_TITLE_TOPIC = /(大肥鱼|小肥鱼|鲸鱼娘|肥鱼|大模型|模型|AI)/i;
  const RE_THIRD_PERSON_PLOT_WORDS = /(大肥鱼|小肥鱼|肥鱼|大白饭|白饭)/g;

  function safeCompileRegex(pattern, fallback, flags = "") {
    if (!pattern || typeof pattern !== "string") return fallback;
    try {
      return new RegExp(pattern, flags);
    } catch (_) {
      return fallback;
    }
  }

  function compileRhetoricRules(rulesCfg = null) {
    const rcfg = (rulesCfg && rulesCfg.rhetoric_scoring) || {};
    return {
      aiRhetoricRe: safeCompileRegex(rcfg.ai_rhetoric_regex, RE_AI_RHETORIC_PATTERNS, ""),
      aiTropesRe: safeCompileRegex(rcfg.ai_tropes_regex, RE_AI_TROPES, ""),
      selfExposureRe: safeCompileRegex(
        rcfg.self_exposure_persona_regex,
        RE_SELF_EXPOSURE_PERSONA,
        ""
      ),
      videoTitleTopicRe: safeCompileRegex(
        rcfg.video_title_topic_regex,
        RE_VIDEO_TITLE_TOPIC,
        "i"
      ),
      thirdPersonPlotRe: safeCompileRegex(
        rcfg.third_person_plot_words_regex,
        RE_THIRD_PERSON_PLOT_WORDS,
        "g"
      ),
    };
  }

  const DEFAULT_RHETORIC_RULES = compileRhetoricRules(EMBEDDED_ANCHOR_RULES);

  const DEFAULT_REPLACE_WITH_WO = [
    "本大肥鱼",
    "本小鲸鱼",
    "本鲸鱼娘",
    "本肥鱼",
    "本鱼",
    "本鲸",
    "小鱼我",
    "小鲸我",
  ];
  const DEFAULT_REMOVE_PHRASES = [
    "摸鱼日记：",
    "摸鱼日记:",
    "【摸鱼日记】",
    "【大肥鱼锐评】",
    "【鲸鱼笔记】",
    "(我是大肥鱼)",
    "（我是大肥鱼）",
    "[我是大肥鱼]",
    "带鱼报到。",
    "带鱼报到！",
  ];
  const DEFAULT_KEEP_WHITELIST = [
    "问题",
    "角度",
    "方面",
    "核心",
    "逻辑",
    "本质",
    "细节",
    "观点",
    "节奏",
    "干货",
    "内容",
    "视频",
    "感觉",
    "意思",
    "大家",
    "个人",
    "时候",
    "地方",
    "部分",
    "整体",
    "最后",
    "总结",
    "分析",
    "看法",
    "水准",
    "质量",
    "深度",
    "宝宝",
    "妈妈",
    "爸爸",
    "主人",
    "人类",
    "网友",
    "观众",
    "弹幕",
    "评论",
    "评论区",
    "剧情",
    "故事",
    "开头",
    "结局",
    "世界",
  ];

  function stripMentions(text) {
    if (!text) return "";
    return String(text).replace(RE_MENTION, (_, email) => email || "");
  }

  function decodeHtmlEntities(str) {
    if (!str || str.indexOf("&") === -1) return str || "";
    return str
      .replace(/&amp;/g, "&")
      .replace(/&lt;/g, "<")
      .replace(/&gt;/g, ">")
      .replace(/&quot;/g, '"')
      .replace(/&#39;|&apos;/g, "'")
      .replace(/&nbsp;/g, " ")
      .replace(/&#(\d+);/g, (_, dec) => String.fromCodePoint(parseInt(dec, 10)))
      .replace(/&#x([0-9a-fA-F]+);/g, (_, hex) => String.fromCodePoint(parseInt(hex, 16)));
  }

  function collapseInlineRepeats(text) {
    if (!text || text.length < 9) return text || "";
    let prev = null;
    let curr = text;
    for (let i = 0; i < 3; i++) {
      if (curr === prev) break;
      prev = curr;
      curr = curr.replace(RE_INLINE_REPEAT, "$1");
    }
    return curr.trim();
  }

  function countEffectiveChars(text) {
    if (!text) return 0;
    const m = text.match(RE_EFFECTIVE_CHAR);
    return m ? m.length : 0;
  }

  function applyNumMask(maskedText) {
    if (!maskedText) return "";
    return String(maskedText)
      .replace(RE_ASCII_NUM, "[NUM]")
      .replace(RE_ZH_NUM_QUANT, "[NUM]");
  }

  function preprocessCharAtomNum(maskedText, useNum = true) {
    let s = useNum ? applyNumMask(maskedText) : String(maskedText || "");
    s = s
      .split("[NUM]")
      .join(CHAR_SENTINEL_NUM)
      .split("[N]")
      .join(CHAR_SENTINEL_N)
      .split("[E]")
      .join(CHAR_SENTINEL_E);
    return s.replace(RE_MULTI_WS, " ").trim();
  }

  function computeClusterEffLen(cleanText) {
    return countEffectiveChars(collapseInlineRepeats(cleanText || ""));
  }

  function extractClusterCharSet(cleanText) {
    const collapsed = collapseInlineRepeats(cleanText || "").toLowerCase();
    const matches = collapsed.match(RE_CLUSTER_CHAR);
    return new Set(matches || []);
  }

  function sigmoidClipped(x) {
    const clamped = Math.max(-30, Math.min(30, Number(x) || 0));
    return 1.0 / (1.0 + Math.exp(-clamped));
  }

  function isRepetitiveSpam(rawText, cleanText = null) {
    if (!rawText) return true;
    let stripped = stripMentions(String(rawText).replace(RE_URL, ""))
      .replace(RE_EMOJI, "")
      .replace(RE_UNICODE_SYMBOLS, "")
      .replace(RE_WHITESPACE, " ")
      .trim();

    if (new RegExp(RE_INLINE_REPEAT.source).test(stripped)) {
      return true;
    }

    const effChars = stripped.match(RE_EFFECTIVE_CHAR) || [];
    if (effChars.length >= 14) {
      const uniqueRatio = new Set(effChars).size / effChars.length;
      if (uniqueRatio < 0.35) return true;
    }

    if (cleanText !== null && cleanText !== undefined) {
      const uncollapsed = stripped.replace(RE_WHITESPACE, "");
      const collapsed = String(cleanText).replace(RE_WHITESPACE, "");
      if (uncollapsed.length >= 15 && collapsed.length <= 0.55 * uncollapsed.length) {
        return true;
      }
    }
    return false;
  }

  function computePunctuationNormScore(cleanText) {
    if (!cleanText) return 0.0;
    const charLen = cleanText.length;
    if (charLen < 8) return 0.0;

    let lenScore;
    if (charLen >= 30 && charLen <= 140) {
      lenScore = 1.0;
    } else if (charLen < 30) {
      lenScore = Math.max(0.0, (charLen - 8) / 22.0);
    } else {
      lenScore = Math.max(0.2, Math.exp(-(charLen - 140) / 180.0));
    }

    const puncts = cleanText.match(/[，,。！!？?；;：:]/g) || [];
    const punctRatio = puncts.length / Math.max(1, charLen);
    let punctScore;
    if (punctRatio >= 0.04 && punctRatio <= 0.14) {
      punctScore = 1.0;
    } else if (punctRatio < 0.04) {
      punctScore = punctRatio / 0.04;
    } else {
      punctScore = Math.max(0.0, 1.0 - (punctRatio - 0.14) / 0.15);
    }

    const lastCh = cleanText[cleanText.length - 1];
    const endingBonus =
      lastCh === "？" || lastCh === "?" || lastCh === "！" || lastCh === "!" || lastCh === "。"
        ? 1.0
        : 0.4;

    return Number((0.45 * lenScore + 0.4 * punctScore + 0.15 * endingBonus).toFixed(4));
  }

  function hasSelfExposurePersona(rawText, rhetoricCfg = null) {
    const re = (rhetoricCfg && rhetoricCfg.selfExposureRe) || DEFAULT_RHETORIC_RULES.selfExposureRe;
    return re.test(rawText || "");
  }

  function hasWhaleInVideoTitle(title, rhetoricCfg = null) {
    const re =
      (rhetoricCfg && rhetoricCfg.videoTitleTopicRe) || DEFAULT_RHETORIC_RULES.videoTitleTopicRe;
    return re.test(title || "");
  }

  function stripThirdPersonTopicWords(text, rawText = "", videoCtx = null, rhetoricCfg = null) {
    if (!text) return "";
    if (hasSelfExposurePersona(rawText || text, rhetoricCfg)) return String(text);
    const titleHasWhale = Boolean(videoCtx && videoCtx.titleIncludesWhale);
    const startsWithBracket = /^[（(【\[]/.test(String(text).trim());
    if (titleHasWhale || !startsWithBracket) {
      const re =
        (rhetoricCfg && rhetoricCfg.thirdPersonPlotRe) || DEFAULT_RHETORIC_RULES.thirdPersonPlotRe;
      return String(text).replace(re, "某角色");
    }
    return String(text);
  }

  function computeAiRhetoricScore(cleanText, rawText = "", videoCtx = null, rhetoricCfg = null) {
    const r = rhetoricCfg || DEFAULT_RHETORIC_RULES;
    const baseClean = stripThirdPersonTopicWords(cleanText || rawText || "", rawText, videoCtx, r);
    const baseRaw = stripThirdPersonTopicWords(rawText || "", rawText, videoCtx, r);
    const text = baseClean.replace(RE_TIMESTAMP, "");
    if (!text) return 0.0;

    let score = 0.0;
    if (text.includes("——") || text.includes("；")) score += 0.35;
    if (text.includes("「") && text.includes("」")) score += 0.35;
    if (text.includes("：") || text.includes(":")) score += 0.15;
    if (r.aiRhetoricRe.test(text)) score += 0.3;
    if (r.aiTropesRe.test(text) || (baseRaw && r.aiTropesRe.test(baseRaw))) score += 0.4;

    return Number(Math.min(1.0, score).toFixed(4));
  }

  function splitSubtitleChunks(subtitleText, chunkChars = 300, maxChunks = 24) {
    const text = (subtitleText || "").trim();
    if (!text) return [];
    const sentences = text
      .replace(/！/g, "。")
      .replace(/？/g, "。")
      .split("。")
      .map((s) => s.trim())
      .filter(Boolean);

    const chunks = [];
    let currentBuf = [];
    let currentLen = 0;

    for (const sent of sentences) {
      if (currentLen + sent.length > chunkChars && currentBuf.length > 0) {
        chunks.push(currentBuf.join("。") + "。");
        if (chunks.length >= maxChunks) return chunks;
        currentBuf = [sent];
        currentLen = sent.length;
      } else {
        currentBuf.push(sent);
        currentLen += sent.length;
      }
    }
    if (currentBuf.length > 0 && chunks.length < maxChunks) {
      chunks.push(currentBuf.join("。") + "。");
    }
    return chunks;
  }

  // ============================================================================
  // 1.5 Embedded jieba-wasm@2.4.0 Bridge (1:1 Aligned with Python jieba HMM=False)
  // ============================================================================
  const JiebaWasmBridge = (() => {
    let wasm = undefined;
    let initPromise = null;
    let cachedUint8ArrayMemory0 = null;
    let cachedDataViewMemory0 = null;
    let WASM_VECTOR_LEN = 0;

    let cachedTextDecoder =
      typeof TextDecoder !== "undefined"
        ? new TextDecoder("utf-8", { ignoreBOM: true, fatal: true })
        : {
            decode: () => {
              throw new Error("TextDecoder not available");
            },
          };
    if (typeof TextDecoder !== "undefined") {
      try {
        cachedTextDecoder.decode();
      } catch (_) {}
    }

    const cachedTextEncoder =
      typeof TextEncoder !== "undefined"
        ? new TextEncoder("utf-8")
        : {
            encode: () => {
              throw new Error("TextEncoder not available");
            },
          };

    const encodeString =
      typeof cachedTextEncoder.encodeInto === "function"
        ? (arg, view) => cachedTextEncoder.encodeInto(arg, view)
        : (arg, view) => {
            const buf = cachedTextEncoder.encode(arg);
            view.set(buf);
            return { read: arg.length, written: buf.length };
          };

    function getUint8ArrayMemory0() {
      if (
        cachedUint8ArrayMemory0 === null ||
        cachedUint8ArrayMemory0.byteLength === 0 ||
        cachedUint8ArrayMemory0.buffer !== wasm.memory.buffer
      ) {
        cachedUint8ArrayMemory0 = new Uint8Array(wasm.memory.buffer);
      }
      return cachedUint8ArrayMemory0;
    }

    function getDataViewMemory0() {
      if (
        cachedDataViewMemory0 === null ||
        cachedDataViewMemory0.buffer.detached === true ||
        (cachedDataViewMemory0.buffer.detached === undefined &&
          cachedDataViewMemory0.buffer !== wasm.memory.buffer)
      ) {
        cachedDataViewMemory0 = new DataView(wasm.memory.buffer);
      }
      return cachedDataViewMemory0;
    }

    const MAX_SAFARI_DECODE_BYTES = 2146435072;
    let numBytesDecoded = 0;
    function decodeText(ptr, len) {
      numBytesDecoded += len;
      if (numBytesDecoded >= MAX_SAFARI_DECODE_BYTES) {
        cachedTextDecoder = new TextDecoder("utf-8", { ignoreBOM: true, fatal: true });
        cachedTextDecoder.decode();
        numBytesDecoded = len;
      }
      return cachedTextDecoder.decode(getUint8ArrayMemory0().subarray(ptr, ptr + len));
    }

    function getStringFromWasm0(ptr, len) {
      ptr = ptr >>> 0;
      return decodeText(ptr, len);
    }

    function debugString(val) {
      const type = typeof val;
      if (type === "number" || type === "boolean" || val == null) return `${val}`;
      if (type === "string") return `"${val}"`;
      if (type === "symbol") {
        return val.description == null ? "Symbol" : `Symbol(${val.description})`;
      }
      if (type === "function") {
        return typeof val.name === "string" && val.name.length > 0
          ? `Function(${val.name})`
          : "Function";
      }
      if (Array.isArray(val)) {
        return "[" + val.map((x) => debugString(x)).join(", ") + "]";
      }
      const m = /\[object ([^\]]+)\]/.exec(Object.prototype.toString.call(val));
      const className = m && m.length > 1 ? m[1] : Object.prototype.toString.call(val);
      if (className === "Object") {
        try {
          return "Object(" + JSON.stringify(val) + ")";
        } catch (_) {
          return "Object";
        }
      }
      if (val instanceof Error) return `${val.name}: ${val.message}\n${val.stack}`;
      return className;
    }

    function passStringToWasm0(arg, malloc, realloc) {
      if (realloc === undefined) {
        const buf = cachedTextEncoder.encode(arg);
        const ptr = malloc(buf.length, 1) >>> 0;
        getUint8ArrayMemory0().subarray(ptr, ptr + buf.length).set(buf);
        WASM_VECTOR_LEN = buf.length;
        return ptr;
      }

      let len = arg.length;
      let ptr = malloc(len, 1) >>> 0;
      const mem = getUint8ArrayMemory0();
      let offset = 0;

      for (; offset < len; offset++) {
        const code = arg.charCodeAt(offset);
        if (code > 0x7f) break;
        mem[ptr + offset] = code;
      }

      if (offset !== len) {
        if (offset !== 0) arg = arg.slice(offset);
        ptr = realloc(ptr, len, (len = offset + arg.length * 3), 1) >>> 0;
        const view = getUint8ArrayMemory0().subarray(ptr + offset, ptr + len);
        const ret = encodeString(arg, view);
        offset += ret.written;
        ptr = realloc(ptr, len, offset, 1) >>> 0;
      }

      WASM_VECTOR_LEN = offset;
      return ptr;
    }

    function isLikeNone(x) {
      return x === undefined || x === null;
    }

    function getArrayJsValueFromWasm0(ptr, len) {
      ptr = ptr >>> 0;
      const mem = getDataViewMemory0();
      const result = [];
      for (let i = ptr; i < ptr + 4 * len; i += 4) {
        result.push(wasm.__wbindgen_export_2.get(mem.getUint32(i, true)));
      }
      wasm.__externref_drop_slice(ptr, len);
      return result;
    }

    function __wbg_get_imports() {
      const imports = {};
      imports.wbg = {};
      imports.wbg.__wbg_Error_0497d5bdba9362e5 = function (arg0, arg1) {
        return Error(getStringFromWasm0(arg0, arg1));
      };
      imports.wbg.__wbg_new_07b483f72211fd66 = function () {
        return new Object();
      };
      imports.wbg.__wbg_set_3f1d0b984ed272ed = function (arg0, arg1, arg2) {
        arg0[arg1] = arg2;
      };
      imports.wbg.__wbindgen_bigint_from_u64 = function (arg0) {
        return BigInt.asUintN(64, arg0);
      };
      imports.wbg.__wbindgen_debug_string = function (arg0, arg1) {
        const ret = debugString(arg1);
        const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        getDataViewMemory0().setInt32(arg0 + 4 * 1, len1, true);
        getDataViewMemory0().setInt32(arg0 + 4 * 0, ptr1, true);
      };
      imports.wbg.__wbindgen_init_externref_table = function () {
        const table = wasm.__wbindgen_export_2;
        const offset = table.grow(4);
        table.set(0, undefined);
        table.set(offset + 0, undefined);
        table.set(offset + 1, null);
        table.set(offset + 2, true);
        table.set(offset + 3, false);
      };
      imports.wbg.__wbindgen_number_new = function (arg0) {
        return arg0;
      };
      imports.wbg.__wbindgen_string_new = function (arg0, arg1) {
        return getStringFromWasm0(arg0, arg1);
      };
      imports.wbg.__wbindgen_throw = function (arg0, arg1) {
        throw new Error(getStringFromWasm0(arg0, arg1));
      };
      return imports;
    }

    function __wbg_finalize_init(instance) {
      wasm = instance.exports;
      cachedDataViewMemory0 = null;
      cachedUint8ArrayMemory0 = null;
      wasm.__wbindgen_start();
      return wasm;
    }

    function initSync(bufferOrModule) {
      if (wasm !== undefined) return true;
      const imports = __wbg_get_imports();
      let mod = bufferOrModule;
      if (!(mod instanceof WebAssembly.Module)) {
        mod = new WebAssembly.Module(mod);
      }
      const instance = new WebAssembly.Instance(mod, imports);
      __wbg_finalize_init(instance);
      return true;
    }

    async function initAsync(bufferOrModule) {
      if (wasm !== undefined) return true;
      if (initPromise) return initPromise;
      initPromise = (async () => {
        const imports = __wbg_get_imports();
        const instantiated = await WebAssembly.instantiate(bufferOrModule, imports);
        const instance = instantiated.instance || instantiated;
        __wbg_finalize_init(instance);
        return true;
      })().catch((err) => {
        initPromise = null;
        throw err;
      });
      return initPromise;
    }

    function isReady() {
      return Boolean(wasm);
    }

    function tag(sentence, hmm = false) {
      if (!wasm) throw new Error("JiebaWasmBridge is not initialized.");
      const ptr0 = passStringToWasm0(
        String(sentence || ""),
        wasm.__wbindgen_malloc,
        wasm.__wbindgen_realloc
      );
      const len0 = WASM_VECTOR_LEN;
      const ret = wasm.tag(ptr0, len0, isLikeNone(hmm) ? 0xffffff : hmm ? 1 : 0);
      const out = getArrayJsValueFromWasm0(ret[0], ret[1]).slice();
      wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
      return out;
    }

    function addWord(word, freq, tagStr) {
      if (!wasm) throw new Error("JiebaWasmBridge is not initialized.");
      const ptr0 = passStringToWasm0(
        String(word || ""),
        wasm.__wbindgen_malloc,
        wasm.__wbindgen_realloc
      );
      const len0 = WASM_VECTOR_LEN;
      const ptr1 = isLikeNone(tagStr)
        ? 0
        : passStringToWasm0(String(tagStr), wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
      const len1 = isLikeNone(tagStr) ? 0 : WASM_VECTOR_LEN;
      const ret = wasm.add_word(
        ptr0,
        len0,
        isLikeNone(freq) ? 0x100000001 : freq >>> 0,
        ptr1,
        len1
      );
      return ret >>> 0;
    }

    return {
      initSync,
      initAsync,
      isReady,
      tag,
      addWord,
    };
  })();

  // ============================================================================
  // 2. WordPiece Tokenizer Helpers
  // ============================================================================
  function isCjkCodepoint(cp) {
    return (
      (cp >= 0x4e00 && cp <= 0x9fff) ||
      (cp >= 0x3400 && cp <= 0x4dbf) ||
      (cp >= 0x20000 && cp <= 0x2a6df) ||
      (cp >= 0x2a700 && cp <= 0x2b73f) ||
      (cp >= 0x2b740 && cp <= 0x2b81f) ||
      (cp >= 0x2b820 && cp <= 0x2ceaf) ||
      (cp >= 0xf900 && cp <= 0xfaff) ||
      (cp >= 0x2f800 && cp <= 0x2fa1f)
    );
  }

  let RE_UNICODE_PUNCT = null;
  try {
    RE_UNICODE_PUNCT = /\p{P}/u;
  } catch (_) {
    RE_UNICODE_PUNCT = null;
  }

  function isBertPunct(ch) {
    const cp = ch.codePointAt(0);
    if (
      (cp >= 33 && cp <= 47) ||
      (cp >= 58 && cp <= 64) ||
      (cp >= 91 && cp <= 96) ||
      (cp >= 123 && cp <= 126)
    ) {
      return true;
    }
    if (RE_UNICODE_PUNCT && RE_UNICODE_PUNCT.test(ch)) return true;
    return false;
  }

  function isBertWhitespace(ch) {
    return ch === " " || ch === "\t" || ch === "\n" || ch === "\r" || ch === "\u00a0" || ch === "\u3000" || /\s/.test(ch);
  }

  function isControlChar(ch, cp) {
    if (cp === 0 || cp === 0xfffd) return true;
    if (ch === "\t" || ch === "\n" || ch === "\r") return false;
    return (cp >= 0 && cp <= 31) || (cp >= 127 && cp <= 159);
  }

  // ============================================================================
  // 3. Lightweight MD5 + Bilibili WBI Signer (for Lazy Subtitle Fetch)
  // ============================================================================
  function md5Hex(inputStr) {
    const bytes = new TextEncoder().encode(inputStr);
    const bitLen = bytes.length * 8;
    const padLen = ((56 - (bytes.length + 1) % 64) + 64) % 64;
    const buf = new Uint8Array(bytes.length + 1 + padLen + 8);
    buf.set(bytes);
    buf[bytes.length] = 0x80;
    const dv = new DataView(buf.buffer);
    dv.setUint32(buf.length - 8, bitLen >>> 0, true);
    dv.setUint32(buf.length - 4, Math.floor(bitLen / 0x100000000) >>> 0, true);

    const S = [
      7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
      5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
      4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
      6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];
    const K = new Uint32Array(64);
    for (let i = 0; i < 64; i++) {
      K[i] = Math.floor(Math.abs(Math.sin(i + 1)) * 0x100000000) >>> 0;
    }

    let a0 = 0x67452301;
    let b0 = 0xefcdab89;
    let c0 = 0x98badcfe;
    let d0 = 0x10325476;

    for (let off = 0; off < buf.length; off += 64) {
      const M = new Uint32Array(16);
      for (let j = 0; j < 16; j++) M[j] = dv.getUint32(off + j * 4, true);
      let A = a0, B = b0, C = c0, D = d0;
      for (let i = 0; i < 64; i++) {
        let F, g;
        if (i < 16) { F = (B & C) | (~B & D); g = i; }
        else if (i < 32) { F = (D & B) | (~D & C); g = (5 * i + 1) % 16; }
        else if (i < 48) { F = B ^ C ^ D; g = (3 * i + 5) % 16; }
        else { F = C ^ (B | ~D); g = (7 * i) % 16; }
        const tmp = D;
        D = C;
        C = B;
        const sum = (A + F + K[i] + M[g]) >>> 0;
        B = (B + ((sum << S[i]) | (sum >>> (32 - S[i])))) >>> 0;
        A = tmp;
      }
      a0 = (a0 + A) >>> 0;
      b0 = (b0 + B) >>> 0;
      c0 = (c0 + C) >>> 0;
      d0 = (d0 + D) >>> 0;
    }

    const out = new Uint8Array(16);
    const odw = new DataView(out.buffer);
    odw.setUint32(0, a0, true);
    odw.setUint32(4, b0, true);
    odw.setUint32(8, c0, true);
    odw.setUint32(12, d0, true);
    return Array.from(out, (b) => b.toString(16).padStart(2, "0")).join("");
  }

  const MIXIN_KEY_ENC_TAB = [
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35,
    27, 43, 5, 49, 33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13,
    37, 48, 7, 16, 24, 55, 40, 61, 26, 17, 0, 1, 60, 51, 30, 4,
    22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11, 36, 20, 34, 44, 52,
  ];

  // ============================================================================
  // ============================================================================
  // 4. Standard Safetensors + IEEE-754 F16 Decoder & Core Inference Engine
  // ============================================================================
  const F16_LUT = (() => {
    const lut = new Float32Array(65536);
    for (let i = 0; i < 65536; i++) {
      const sign = i & 0x8000 ? -1 : 1;
      const exp = (i >>> 10) & 0x1f;
      const frac = i & 0x03ff;
      if (exp === 0) {
        lut[i] = frac === 0 ? (sign < 0 ? -0.0 : 0.0) : sign * Math.pow(2, -14) * (frac / 1024);
      } else if (exp === 31) {
        lut[i] = frac === 0 ? sign * Infinity : NaN;
      } else {
        lut[i] = sign * Math.pow(2, exp - 15) * (1 + frac / 1024);
      }
    }
    return lut;
  })();

  function parseSafetensors(arrayBuffer) {
    if (!arrayBuffer || arrayBuffer.byteLength < 8) {
      throw new Error("Invalid Safetensors buffer (< 8 bytes).");
    }
    const u8 = new Uint8Array(arrayBuffer);
    const dv = new DataView(arrayBuffer);
    const lo = dv.getUint32(0, true);
    const hi = dv.getUint32(4, true);
    const headerLen = hi * 4294967296 + lo;
    if (headerLen <= 0 || 8 + headerLen > u8.byteLength) {
      throw new Error(`Invalid Safetensors headerLen=${headerLen}.`);
    }
    const headerStr = new TextDecoder("utf-8").decode(u8.subarray(8, 8 + headerLen));
    const header = JSON.parse(headerStr);
    const dataOffset = 8 + headerLen;
    const tensors = {};

    for (const [name, spec] of Object.entries(header)) {
      if (name === "__metadata__" || !spec || !Array.isArray(spec.data_offsets)) continue;
      const [startOff, endOff] = spec.data_offsets;
      const byteLen = endOff - startOff;
      const absStart = dataOffset + startOff;
      if (absStart + byteLen > u8.byteLength || byteLen < 0) {
        throw new Error(`Safetensors tensor '${name}' out of bounds.`);
      }
      const dtype = String(spec.dtype || "F32");
      let data;
      if (dtype === "I8") {
        data = new Int8Array(arrayBuffer, absStart, byteLen);
      } else if (dtype === "F32") {
        data =
          absStart % 4 === 0
            ? new Float32Array(arrayBuffer, absStart, byteLen / 4)
            : new Float32Array(arrayBuffer.slice(absStart, absStart + byteLen));
      } else if (dtype === "F16") {
        data =
          absStart % 2 === 0
            ? new Uint16Array(arrayBuffer, absStart, byteLen / 2)
            : new Uint16Array(arrayBuffer.slice(absStart, absStart + byteLen));
      } else {
        throw new Error(`Unsupported Safetensors dtype '${dtype}' for tensor '${name}'.`);
      }
      tensors[name] = { dtype, shape: spec.shape || [], data };
    }
    return tensors;
  }

  class WhaleClientEngine {
    constructor() {
      this.rulesLoaded = false;
      this.modelLoaded = false;
      this.dataLoaded = false;
      this.loaded = false;
      this.meta = null;
      this.rulesCfg = EMBEDDED_ANCHOR_RULES;
      this.schemaVersion = 1;
      this.edgeTier = DEFAULT_EDGE_TIER;
      this.dim = 256;
      this.vocabSize = 0;
      this.nPos = 0;
      this.nNeg = 0;
      this.nVideos = 0;
      this.unkId = 100;

      this.vocabMap = new Map();
      this.nounSet = new Set();
      this.nonNounSet = new Set();
      this.keepWhitelist = new Set(DEFAULT_KEEP_WHITELIST);
      this.maskPosTags = new Set(["n", "nr", "ns", "nt", "nz", "nw", "eng"]);
      this.replaceWithWo = [...DEFAULT_REPLACE_WITH_WO].sort((a, b) => b.length - a.length);
      this.removePhrases = [...DEFAULT_REMOVE_PHRASES].sort((a, b) => b.length - a.length);
      this.personaParenRe = RE_PERSONA_PAREN;
      this.leadingSalutationRe = RE_LEADING_SALUTATION;
      this.trailingParticleRe = RE_TRAILING_PARTICLE;
      this.rhetoricCfg = DEFAULT_RHETORIC_RULES;
      this.jiebaReady = false;
      this._jiebaAddedNouns = false;

      this.embWeights = null;
      this.embDtype = "F16";
      this.meanS = null;
      this.meanC = null;

      // Edge v1 Pass-1 linear + sparse char_atom TF-IDF state
      this.p1 = null;
      // Edge v1 Pass-2 dual_pooled K=30 co-page clustering Meta-LR state
      this.p2 = null;
      this.pass2RuntimeEnabled = true;
      this.pass1Thresholds = { ...DEFAULT_EDGE_THRESHOLDS };
      this.thresholds = { ...DEFAULT_EDGE_THRESHOLDS };
      this.customThresholds = null; // null => model-calibrated dual thresholds
      this.stage2SubCompat = { enabled: false };

      this.anchorCfg = null;

      // Manual overrides (highest priority short-circuit + JSON/CSV export)
      this.manualOverrides = new Map();

      // Enable Channel A immediately using embedded default rules
      this.loadAnchorRules(EMBEDDED_ANCHOR_RULES);
    }

    initJiebaWasm(wasmBuffer) {
      JiebaWasmBridge.initSync(wasmBuffer);
      this.jiebaReady = JiebaWasmBridge.isReady();
      this._syncNounsToJieba();
      return this.jiebaReady;
    }

    async initJiebaWasmAsync(wasmBuffer) {
      await JiebaWasmBridge.initAsync(wasmBuffer);
      this.jiebaReady = JiebaWasmBridge.isReady();
      this._syncNounsToJieba();
      return this.jiebaReady;
    }

    _syncNounsToJieba() {
      if (!this.jiebaReady || !JiebaWasmBridge.isReady() || this._jiebaAddedNouns) return;
      if (this.nounSet && this.nounSet.size > 0) {
        for (const w of this.nounSet) {
          if (w) JiebaWasmBridge.addWord(w, 500000, "n");
        }
        this._jiebaAddedNouns = true;
      }
    }

    _shouldMaskPos(word, flag) {
      const stripped = String(word || "").trim();
      if (!stripped) return false;
      if (this.maskPosTags.has(flag)) return true;
      return (
        flag.startsWith("nr") ||
        flag.startsWith("ns") ||
        flag.startsWith("nt") ||
        flag.startsWith("nz") ||
        flag.startsWith("nw")
      );
    }

    extractTitleWords(title) {
      const words = new Set();
      if (!title || !this.jiebaReady || !JiebaWasmBridge.isReady()) return words;
      const tagged = JiebaWasmBridge.tag(String(title), false);
      for (const item of tagged) {
        const word = item && item.word !== undefined ? String(item.word) : "";
        const flag = item && item.tag !== undefined ? String(item.tag) : "";
        const t = word.trim();
        if (t.length >= 2 && !/^[A-Za-z0-9]+$/.test(t) && !this.keepWhitelist.has(t)) {
          if (
            flag.startsWith("n") ||
            flag === "vn" ||
            flag === "v" ||
            flag === "nz" ||
            flag === "eng"
          ) {
            words.add(t);
          }
        }
      }
      return words;
    }

    loadAnchorRules(rulesJson) {
      const parsed = typeof rulesJson === "string" ? JSON.parse(rulesJson) : rulesJson;
      this.rulesCfg = parsed && typeof parsed === "object" ? parsed : EMBEDDED_ANCHOR_RULES;
      this._initRules(this.rulesCfg);
      this.rulesLoaded = true;
      return this.rulesCfg;
    }

    loadBaseModelAssets({ tokenizerJson, modelSafetensors }) {
      if (!tokenizerJson || !modelSafetensors) {
        throw new Error("Both tokenizerJson and modelSafetensors are required.");
      }
      const tj = typeof tokenizerJson === "string" ? JSON.parse(tokenizerJson) : tokenizerJson;
      const modelObj = tj.model || {};
      const vocabObj = modelObj.vocab || {};
      const unkTok = modelObj.unk_token || "[UNK]";

      const tensors = parseSafetensors(modelSafetensors);
      const embTensor = tensors.embeddings;
      if (!embTensor || embTensor.shape.length !== 2) {
        throw new Error("Invalid model.safetensors: missing 2D 'embeddings' tensor.");
      }

      const [rows, cols] = embTensor.shape;
      this.vocabSize = Number(rows);
      this.dim = Number(cols);
      this.embDtype = embTensor.dtype;
      this.embWeights = embTensor.data;

      this.vocabMap.clear();
      for (const [tok, tid] of Object.entries(vocabObj)) {
        this.vocabMap.set(tok, Number(tid));
      }
      this.unkId = this.vocabMap.has(unkTok) ? this.vocabMap.get(unkTok) : 100;
      this.modelLoaded = true;
      this.loaded = this.modelLoaded && this.dataLoaded;
      return { vocabSize: this.vocabSize, dim: this.dim, embDtype: this.embDtype };
    }

    loadV1DatasetAssets({ metadataJson }) {
      if (!metadataJson) {
        throw new Error("metadataJson is required.");
      }
      const meta = typeof metadataJson === "string" ? JSON.parse(metadataJson) : metadataJson;
      if (!meta || Number(meta.schema_version) !== 1 || !meta.pass1_linear) {
        throw new Error(
          `Unsupported dataset schema_version=${meta && meta.schema_version}. Expected schema_version=1.`
        );
      }

      const p1Raw = meta.pass1_linear;
      if (
        !Array.isArray(meta.mean_s) ||
        !Array.isArray(meta.mean_c) ||
        !Array.isArray(p1Raw.w_struct) ||
        !Array.isArray(p1Raw.w_content) ||
        !Array.isArray(p1Raw.w_scalars) ||
        !Array.isArray(p1Raw.vocab) ||
        !Array.isArray(p1Raw.idf) ||
        !Array.isArray(p1Raw.w_ngram)
      ) {
        throw new Error("Invalid metadata.json: missing required pass1_linear weight arrays.");
      }

      this.meta = meta;
      this.schemaVersion = 1;
      this.edgeTier = String(meta.edge_tier || DEFAULT_EDGE_TIER);
      this.dim = Number(meta.dim || meta.mean_s.length || this.dim || 256);
      this.nPos = Number(meta.n_pos || 0);
      this.nNeg = Number(meta.n_neg || 0);
      this.nVideos = Number(meta.n_videos || 0);
      this.meanS = new Float32Array(meta.mean_s);
      this.meanC = new Float32Array(meta.mean_c);

      const prep = p1Raw.preprocessing || {};
      const ngRange = Array.isArray(prep.char_ngram_range) ? prep.char_ngram_range : [2, 4];
      const ngramIndexMap = new Map();
      for (let i = 0; i < p1Raw.vocab.length; i++) {
        ngramIndexMap.set(p1Raw.vocab[i], i);
      }

      this.p1 = {
        modelFamily: String(p1Raw.model_family || "linear_svc"),
        wcScale: Number(p1Raw.wc_scale !== undefined ? p1Raw.wc_scale : 1.0),
        ngramScale: Number(p1Raw.ngram_scale !== undefined ? p1Raw.ngram_scale : 2.5),
        scalarMean: new Float64Array(p1Raw.scalar_mean || [0, 0, 0, 0]),
        scalarStd: new Float64Array(p1Raw.scalar_std || [1, 1, 1, 1]),
        scalarDenom: Number(p1Raw.scalar_denom || 2.0),
        wStruct: new Float64Array(p1Raw.w_struct),
        wContent: new Float64Array(p1Raw.w_content),
        wScalars: new Float64Array(p1Raw.w_scalars),
        bias: Number(p1Raw.bias || 0.0),
        plattA: Number(p1Raw.platt_a !== undefined ? p1Raw.platt_a : 1.0),
        plattB: Number(p1Raw.platt_b !== undefined ? p1Raw.platt_b : 0.0),
        useNumMask: prep.use_num_mask !== false,
        ngramMin: Number(ngRange[0] || 2),
        ngramMax: Number(ngRange[1] || 4),
        ngramIndexMap,
        ngramIdf: new Float64Array(p1Raw.idf),
        ngramWeights: new Float64Array(p1Raw.w_ngram),
        vocabCount: p1Raw.vocab.length,
      };

      const p2Raw = meta.pass2_copage || null;
      if (p2Raw && Array.isArray(p2Raw.weights) && p2Raw.weights.length === 13) {
        const band = Array.isArray(p2Raw.jaccard_band) ? p2Raw.jaccard_band : [0.18, 0.65];
        this.p2 = {
          enabled: p2Raw.enabled !== false,
          windowK: Number(p2Raw.window_k || 30),
          minPoolTotal: Number(p2Raw.min_pool_total || 15),
          minValidLong: Number(p2Raw.min_valid_long || 5),
          minCommentLen: Number(p2Raw.min_comment_len || 12),
          jaccardMaxExclude: Number(p2Raw.jaccard_max_exclude || 0.7),
          jaccardBandMin: Number(band[0] !== undefined ? band[0] : 0.18),
          jaccardBandMax: Number(band[1] !== undefined ? band[1] : 0.65),
          cntSimThresh: Number(p2Raw.cnt_sim_thresh || 0.62),
          hiAnchorP1: Number(p2Raw.hi_anchor_p1 || 0.45),
          hiSumSim: Number(p2Raw.hi_sum_sim || 0.58),
          likeInfSim: Number(p2Raw.like_inf_sim || 0.55),
          likeAdvDecay: Number(p2Raw.like_adv_decay || 0.35),
          shortParaMaxLen: Number(p2Raw.short_para_max_len || 40),
          logitClip: Number(p2Raw.logit_clip || 1e-4),
          scalerMean: new Float64Array(p2Raw.scaler_mean || new Array(13).fill(0)),
          scalerStd: new Float64Array(p2Raw.scaler_std || new Array(13).fill(1)),
          weights: new Float64Array(p2Raw.weights),
          bias: Number(p2Raw.bias || 0.0),
        };
      } else {
        this.p2 = null;
      }

      const defaultTh = { ...DEFAULT_EDGE_THRESHOLDS };
      this.thresholds = meta.thresholds ? { ...defaultTh, ...meta.thresholds } : defaultTh;
      this.pass1Thresholds = meta.pass1_thresholds
        ? { ...this.thresholds, ...meta.pass1_thresholds }
        : { ...this.thresholds };
      this.stage2SubCompat = meta.stage2_sub_compat || { enabled: false };

      this.nounSet = new Set(Array.isArray(meta.corpus_nouns) ? meta.corpus_nouns : []);
      this.nonNounSet = new Set(Array.isArray(meta.corpus_non_nouns) ? meta.corpus_non_nouns : []);
      this._jiebaAddedNouns = false;
      this._syncNounsToJieba();

      this.dataLoaded = true;
      this.loaded = this.modelLoaded && this.dataLoaded;
      return meta;
    }

    setCustomThresholds(override) {
      if (!override) {
        this.customThresholds = null;
        return null;
      }
      const rawOpt = Number(override.tau_opt);
      const rawStrict = Number(override.tau_strict);
      if (!Number.isFinite(rawOpt) || !Number.isFinite(rawStrict)) {
        this.customThresholds = null;
        return null;
      }
      const tauOpt = Math.max(0.05, Math.min(0.99, Math.round(rawOpt * 100) / 100));
      const tauStrict = Math.max(tauOpt, Math.min(0.99, Math.round(rawStrict * 100) / 100));
      this.customThresholds = { tau_opt: tauOpt, tau_strict: tauStrict };
      return this.customThresholds;
    }

    getEffectiveThresholds(isPass2 = false) {
      const base = isPass2 ? this.thresholds : this.pass1Thresholds || this.thresholds;
      if (this.customThresholds) {
        return {
          tau_low: base.tau_low,
          tau_opt: this.customThresholds.tau_opt,
          tau_strict: this.customThresholds.tau_strict,
        };
      }
      return base;
    }

    applyThresholdsToScoreBreakdown(sb) {
      if (!sb) return sb;
      if (
        sb.source === "manual_override" ||
        sb.source === "human_summon_bot" ||
        sb.source === "repetitive_spam" ||
        (sb.source && sb.source.startsWith("anchor_"))
      ) {
        return sb;
      }
      const th = this.getEffectiveThresholds(Boolean(sb.pass2Applied));
      const p = Number(sb.prob || 0);
      sb.isAi = p >= th.tau_opt;
      sb.isStrictAi = p >= th.tau_strict;
      return sb;
    }

    loadStandardAssets({ rulesJson, tokenizerJson, modelSafetensors, metadataJson }) {
      if (rulesJson) this.loadAnchorRules(rulesJson);
      this.loadBaseModelAssets({ tokenizerJson, modelSafetensors });
      return this.loadV1DatasetAssets({ metadataJson });
    }

    _initRules(rulesCfg) {
      const antiCfg = rulesCfg.anti_shortcut_cleaning || {};
      const cleanCfg = antiCfg.persona_pronouns_to_replace || {};
      const repList = cleanCfg.replace_with_wo || DEFAULT_REPLACE_WITH_WO;
      const remList = cleanCfg.remove_phrases || DEFAULT_REMOVE_PHRASES;
      this.replaceWithWo = [...repList].sort((a, b) => b.length - a.length);
      this.removePhrases = [...remList].sort((a, b) => b.length - a.length);
      this.personaParenRe = safeCompileRegex(antiCfg.persona_paren_regex, RE_PERSONA_PAREN, "g");
      this.leadingSalutationRe = safeCompileRegex(
        antiCfg.leading_salutation_regex,
        RE_LEADING_SALUTATION,
        ""
      );
      this.trailingParticleRe = safeCompileRegex(
        antiCfg.trailing_particle_regex,
        RE_TRAILING_PARTICLE,
        ""
      );
      this.rhetoricCfg = compileRhetoricRules(rulesCfg);

      const maskCfg = rulesCfg.structural_masking || {};
      this.maskPosTags = new Set(
        maskCfg.mask_pos_tags || ["n", "nr", "ns", "nt", "nz", "nw", "eng"]
      );
      this.keepWhitelist = new Set(maskCfg.keep_words_whitelist || DEFAULT_KEEP_WHITELIST);

      const posCfg = rulesCfg.anchor_positive_rules || {};
      const negCfg = rulesCfg.negative_human_rules || {};
      const comboCfg = posCfg.combo_rules || {};
      const summonFb = posCfg.human_summon_fallback || {};

      this.anchorCfg = {
        posNickPatterns: (posCfg.nickname_regex || []).map((p) => new RegExp(p, "i")),
        comboNickRe: comboCfg.nickname_hint_regex ? new RegExp(comboCfg.nickname_hint_regex, "i") : null,
        comboContentRe: comboCfg.content_hint_regex ? new RegExp(comboCfg.content_hint_regex, "i") : null,
        selfExposePatterns: (posCfg.explicit_self_expose_regex || []).map((p) => new RegExp(p, "i")),
        humanSummonPatterns: (
          posCfg.human_summon_exclude_regex || [
            "^\\s*(?:回复\\s*)?[@＠]\\s*[\\w\\u4e00-\\u9fa5_\\-]+\\s*[,，:：]?\\s*(总结|学习|看看|看一[下看]|来看看|优化|评价|锐评|分析|解释|回答|你也|宝，|你觉得|来看看这个|过来学习)",
          ]
        ).map((p) => new RegExp(p, "i")),
        humanSummonKeywords: Array.isArray(summonFb.mentioned_name_keywords)
          ? summonFb.mentioned_name_keywords.map((k) => String(k)).filter(Boolean)
          : ["鱼", "鲸"],
        humanSummonSelfExposeRe: safeCompileRegex(
          summonFb.self_expose_exclude_regex,
          /(本鱼|本鲸|我是大肥鱼)/i,
          "i"
        ),
        posMinChars: Number(posCfg.min_clean_chars !== undefined ? posCfg.min_clean_chars : 10),
        posMaxChars: Number(posCfg.max_clean_chars !== undefined ? posCfg.max_clean_chars : 400),
        negMinLevel: Number(negCfg.min_user_level !== undefined ? negCfg.min_user_level : 5),
        negMinLikes: Number(negCfg.min_like_count !== undefined ? negCfg.min_like_count : 2),
        negMinChars: Number(negCfg.min_clean_chars !== undefined ? negCfg.min_clean_chars : 12),
        negMaxChars: Number(negCfg.max_clean_chars !== undefined ? negCfg.max_clean_chars : 300),
        negExcludeNickRe: new RegExp(
          negCfg.exclude_nickname_regex ||
            ".*(肥鱼|鲸鱼|小鲸|大肥鲸|小飞鲸|鲸女仆|bot|Bot|AI|Agent|测试|助手|bili_\\d{7,}|用户\\d{7,}).*",
          "i"
        ),
        negExcludeContentRe: new RegExp(
          negCfg.exclude_content_regex || "(本鱼|本鲸|大肥鱼|鲸鱼娘|省流课代表|全文总结如下)",
          "i"
        ),
      };
    }

    cleanText(rawText, collapseRepeats = true) {
      if (!rawText) return "";
      let text = decodeHtmlEntities(String(rawText));
      text = stripMentions(text.replace(RE_URL, ""))
        .replace(RE_EMOJI, "")
        .replace(RE_TIMESTAMP, "")
        .replace(RE_UNICODE_SYMBOLS, "")
        .replace(this.personaParenRe, "");

      for (const phrase of this.removePhrases) {
        if (phrase) text = text.split(phrase).join("");
      }

      text = text.trim().replace(this.leadingSalutationRe, "");
      text = text.trim().replace(this.trailingParticleRe, "");

      for (const pronoun of this.replaceWithWo) {
        if (pronoun) text = text.split(pronoun).join("我");
      }

      text = text
        .replace(RE_MULTI_EXCLAM, "！")
        .replace(RE_MULTI_QUEST, "？")
        .replace(RE_MULTI_DOT, "…")
        .replace(RE_WHITESPACE, " ")
        .trim();

      if (collapseRepeats) {
        text = collapseInlineRepeats(text);
      }
      return text.replace(/^[，,、：:；; ]+|[，,、：:；; ]+$/g, "");
    }

    maskText(cleanText, videoCtx = null) {
      if (!cleanText) return "";
      const twords = (videoCtx && videoCtx.titleWords) || null;
      if (this.jiebaReady && JiebaWasmBridge.isReady()) {
        const tagged = JiebaWasmBridge.tag(String(cleanText), false);
        const tokens = [];
        for (const item of tagged) {
          const word = item && item.word !== undefined ? String(item.word) : "";
          const flag = item && item.tag !== undefined ? String(item.tag) : "";
          const t = word.trim();
          if (twords && twords.has(t)) {
            tokens.push("[N]");
          } else if (/^[A-Za-z0-9]+$/.test(t)) {
            if (/[A-Za-z]/.test(t) && t.length >= 2 && !this.keepWhitelist.has(t.toLowerCase())) {
              tokens.push("[N]");
            } else {
              tokens.push(word);
            }
          } else if (
            t.length >= 2 &&
            !this.keepWhitelist.has(t) &&
            (this._shouldMaskPos(t, flag) || flag === "vn" || flag === "s" || flag === "t")
          ) {
            tokens.push("[N]");
          } else {
            tokens.push(word);
          }
        }
        return tokens.join("").replace(RE_CONSECUTIVE_MASKS, "[N]");
      }

      // Right-to-left maximum matching fallback shared 1:1 with offline RMM when Wasm is not loaded
      let text = String(cleanText).replace(/[A-Za-z]{2,}/g, "[N]");
      if (twords && twords.size > 0) {
        const sortedT = [...twords].sort((a, b) => b.length - a.length);
        for (const tw of sortedT) {
          if (tw && !this.keepWhitelist.has(tw)) {
            text = text.split(tw).join("[N]");
          }
        }
      }
      const out = [];
      let j = text.length;
      while (j > 0) {
        if (j >= 3 && text.slice(j - 3, j) === "[N]") {
          out.push("[N]");
          j -= 3;
          continue;
        }
        let matched = false;
        for (const L of [5, 4, 3, 2]) {
          if (j >= L) {
            const sub = text.slice(j - L, j);
            if (this.keepWhitelist.has(sub) || this.nonNounSet.has(sub)) {
              out.push(sub);
              j -= L;
              matched = true;
              break;
            }
            if (this.nounSet.has(sub)) {
              out.push("[N]");
              j -= L;
              matched = true;
              break;
            }
          }
        }
        if (!matched) {
          out.push(text[j - 1]);
          j -= 1;
        }
      }
      out.reverse();
      return out.join("").replace(RE_CONSECUTIVE_MASKS, "[N]");
    }

    isNicknameAnchor(uname) {
      if (!this.anchorCfg || !uname) return false;
      for (const pat of this.anchorCfg.posNickPatterns) {
        if (pat.test(uname)) return true;
      }
      return false;
    }

    isHumanSummonCommand(uname, rawContent) {
      if (!this.anchorCfg) return false;
      if (this.isNicknameAnchor(uname)) return false;
      if (this.anchorCfg.comboNickRe && this.anchorCfg.comboNickRe.test(uname)) return false;
      for (const pat of this.anchorCfg.humanSummonPatterns) {
        if (pat.test(rawContent)) return true;
      }
      const m = /^\s*(?:回复\s*)?[@＠]\s*([\w\u4e00-\u9fa5_\-]+)[\s\u00a0,，:：]*(.*)$/.exec(rawContent);
      if (m && this.anchorCfg.humanSummonKeywords && this.anchorCfg.humanSummonKeywords.length > 0) {
        const mentioned = m[1];
        const rest = m[2];
        const hitKw = this.anchorCfg.humanSummonKeywords.some((kw) => mentioned.includes(kw));
        if (hitKw && !this.anchorCfg.humanSummonSelfExposeRe.test(rest)) {
          return true;
        }
      }
      return false;
    }

    judgeAnchor(uname, rawContent, cleanContent, userLevel = 0, likeCount = 0, videoCtx = null) {
      if (this.isHumanSummonCommand(uname, rawContent)) {
        return { label: -1, source: "human_summon_bot", matchedRule: "summon_command" };
      }
      if (isRepetitiveSpam(rawContent, cleanContent)) {
        return { label: -1, source: "repetitive_spam", matchedRule: "inline_repetition" };
      }

      const cfg = this.anchorCfg;
      if (!cfg) return { label: -1, source: "unlabeled", matchedRule: "" };

      const effChars = countEffectiveChars(cleanContent);
      const rawWithoutMentions = stripMentions(rawContent).trim();

      if (effChars >= cfg.posMinChars && effChars <= cfg.posMaxChars) {
        for (const pat of cfg.posNickPatterns) {
          if (pat.test(uname)) {
            return { label: 1, source: "anchor_nickname", matchedRule: pat.source };
          }
        }
        if (
          cfg.comboNickRe &&
          cfg.comboContentRe &&
          cfg.comboNickRe.test(uname) &&
          cfg.comboContentRe.test(rawContent)
        ) {
          return { label: 1, source: "anchor_combo", matchedRule: "combo_nick+content" };
        }
        for (const pat of cfg.selfExposePatterns) {
          if (pat.test(rawWithoutMentions)) {
            return { label: 1, source: "anchor_self_expose", matchedRule: pat.source };
          }
        }
      }

      const negRawForExclude = stripThirdPersonTopicWords(
        rawContent,
        rawContent,
        videoCtx,
        this.rhetoricCfg
      );
      if (
        userLevel >= cfg.negMinLevel &&
        likeCount >= cfg.negMinLikes &&
        effChars >= cfg.negMinChars &&
        effChars <= cfg.negMaxChars &&
        !cfg.negExcludeNickRe.test(uname) &&
        !cfg.negExcludeContentRe.test(negRawForExclude)
      ) {
        return {
          label: 0,
          source: "human_high_level",
          matchedRule: `lv>=${cfg.negMinLevel}&likes>=${cfg.negMinLikes}`,
        };
      }

      return { label: -1, source: "unlabeled", matchedRule: "" };
    }

    wordpieceTokenize(text) {
      if (!text) return [];
      const lowered = String(text).toLowerCase();
      const words = [];
      let buf = "";

      for (const ch of lowered) {
        const cp = ch.codePointAt(0);
        if (isControlChar(ch, cp)) {
          if (buf) {
            words.push(buf);
            buf = "";
          }
          continue;
        }
        if (isBertWhitespace(ch)) {
          if (buf) {
            words.push(buf);
            buf = "";
          }
        } else if (isCjkCodepoint(cp) || isBertPunct(ch)) {
          if (buf) {
            words.push(buf);
            buf = "";
          }
          words.push(ch);
        } else {
          buf += ch;
        }
      }
      if (buf) words.push(buf);

      const ids = [];
      for (const word of words) {
        const directId = this.vocabMap.get(word);
        if (directId !== undefined) {
          ids.push(directId);
          continue;
        }
        if (word.length > 100) {
          ids.push(this.unkId);
          continue;
        }
        const subIds = [];
        let start = 0;
        let isBad = false;
        const n = word.length;
        while (start < n) {
          let end = n;
          let curId = undefined;
          while (start < end) {
            const substr = start === 0 ? word.slice(start, end) : "##" + word.slice(start, end);
            curId = this.vocabMap.get(substr);
            if (curId !== undefined) break;
            end -= 1;
          }
          if (curId === undefined) {
            isBad = true;
            break;
          }
          subIds.push(curId);
          start = end;
        }
        if (isBad) {
          ids.push(this.unkId);
        } else {
          for (const sid of subIds) ids.push(sid);
        }
      }
      return ids;
    }

    encodeText(text) {
      const dim = this.dim;
      const out = new Float32Array(dim);
      if (!this.modelLoaded || !this.embWeights || !text) return out;
      const ids = this.wordpieceTokenize(text);
      if (ids.length === 0) return out;

      const weights = this.embWeights;
      const dtype = this.embDtype;
      if (dtype === "F16") {
        for (let i = 0; i < ids.length; i++) {
          const rowOff = ids[i] * dim;
          for (let j = 0; j < dim; j++) {
            out[j] += F16_LUT[weights[rowOff + j]];
          }
        }
      } else if (dtype === "F32") {
        for (let i = 0; i < ids.length; i++) {
          const rowOff = ids[i] * dim;
          for (let j = 0; j < dim; j++) {
            out[j] += weights[rowOff + j];
          }
        }
      } else {
        const scale = 1.0 / 127.0;
        for (let i = 0; i < ids.length; i++) {
          const rowOff = ids[i] * dim;
          for (let j = 0; j < dim; j++) {
            out[j] += weights[rowOff + j] * scale;
          }
        }
      }

      const invLen = 1.0 / ids.length;
      let normSq = 0.0;
      for (let j = 0; j < dim; j++) {
        out[j] *= invLen;
        normSq += out[j] * out[j];
      }
      const norm = Math.sqrt(normSq);
      if (norm > 1e-12) {
        const invNorm = 1.0 / norm;
        for (let j = 0; j < dim; j++) out[j] *= invNorm;
      }
      return out;
    }

    _centerAndNormalize(vec, meanVec) {
      const dim = this.dim;
      const out = new Float32Array(dim);
      let normSq = 0.0;
      for (let j = 0; j < dim; j++) {
        const v = vec[j] - meanVec[j];
        out[j] = v;
        normSq += v * v;
      }
      const norm = Math.sqrt(normSq);
      if (norm > 1e-12) {
        const inv = 1.0 / norm;
        for (let j = 0; j < dim; j++) out[j] *= inv;
      }
      return out;
    }

    _dot(a, b) {
      let s = 0.0;
      for (let i = 0; i < a.length; i++) s += a[i] * b[i];
      return s;
    }

    loadPersistedLocalEntries(entries) {
      this.manualOverrides.clear();
      if (!Array.isArray(entries)) return;
      const sorted = [...entries].sort((a, b) => (a.timestamp || 0) - (b.timestamp || 0));
      for (const item of sorted) {
        if (!item || !item.is_manual || item.rpid === undefined) continue;
        const rpid = Number(item.rpid);
        this.manualOverrides.set(rpid, {
          rpid,
          bvid: String(item.bvid || ""),
          aid: Number(item.aid || 0),
          mid: Number(item.mid || 0),
          uname: String(item.uname || ""),
          user_level: Number(item.user_level || 0),
          like_count: Number(item.like_count || 0),
          ctime: Number(item.ctime || 0),
          raw_content: String(item.raw_content || ""),
          clean_content: String(item.clean_content || ""),
          masked_content: String(item.masked_content || ""),
          label: Number(item.label),
          label_source: String(item.label_source || "userscript_manual"),
          is_manual: 1,
          timestamp: Number(item.timestamp || 0),
        });
      }
    }

    addManualSample(comment, label, videoCtx = null) {
      const rpid = Number(comment.rpid);
      const rawContent = comment.rawContent || comment.raw_content || "";
      const cleanContent = this.cleanText(rawContent) || rawContent;
      const maskedContent = this.maskText(cleanContent, videoCtx);

      const record = {
        rpid,
        bvid: String(comment.bvid || ""),
        aid: Number(comment.aid || 0),
        mid: Number(comment.mid || 0),
        uname: String(comment.uname || ""),
        user_level: Number(comment.userLevel !== undefined ? comment.userLevel : comment.user_level || 0),
        like_count: Number(comment.likeCount !== undefined ? comment.likeCount : comment.like_count || 0),
        ctime: Number(comment.ctime || 0),
        raw_content: rawContent,
        clean_content: cleanContent,
        masked_content: maskedContent,
        label: Number(label),
        label_source: "userscript_manual",
        is_manual: 1,
        timestamp: Date.now(),
      };

      this.manualOverrides.set(rpid, record);
      return record;
    }

    removeManualSample(rpid) {
      this.manualOverrides.delete(Number(rpid));
    }

    clearLocalPools() {
      this.manualOverrides.clear();
    }

    exportManualRecords(items = null) {
      const source = items
        ? items.filter((x) => x.is_manual === 1)
        : Array.from(this.manualOverrides.values());
      return source.map((x) => ({
        rpid: x.rpid,
        bvid: x.bvid,
        aid: x.aid,
        mid: x.mid,
        uname: x.uname,
        user_level: x.user_level,
        like_count: x.like_count,
        ctime: x.ctime,
        label: x.label,
        label_source: x.label_source || "userscript_manual",
        raw_content: x.raw_content,
        clean_content: x.clean_content,
        masked_content: x.masked_content,
        timestamp: x.timestamp,
      }));
    }

    buildVideoMetaText(videoInfo) {
      if (!videoInfo) return "";
      const parts = [];
      if (videoInfo.title) parts.push(`标题：${videoInfo.title}`);
      if (Array.isArray(videoInfo.tags) && videoInfo.tags.length > 0) {
        const tagsStr = videoInfo.tags.filter(Boolean).slice(0, 12).join("、");
        if (tagsStr) parts.push(`标签：${tagsStr}`);
      } else if (typeof videoInfo.tags === "string" && videoInfo.tags.trim()) {
        parts.push(`标签：${videoInfo.tags.trim()}`);
      }
      const desc = (videoInfo.desc || "").trim();
      if (desc && desc !== "-") parts.push(`简介：${desc.slice(0, 500)}`);
      return parts.join("\n") || String(videoInfo.bvid || "");
    }

    encodeVideoContext(videoInfo, subtitleText = "") {
      const metaText = this.buildVideoMetaText(videoInfo);
      const metaVec = metaText && this.modelLoaded ? this.encodeText(metaText) : null;
      const subCfg = this.stage2SubCompat || {};
      const chunkChars = Number(subCfg.subtitle_chunk_chars || 300);
      const maxChunks = Number(subCfg.max_subtitle_chunks || 24);
      const chunks = splitSubtitleChunks(subtitleText, chunkChars, maxChunks);
      let hasSubtitle = false;
      let subGlobalVec = null;
      const subChunkVecs = [];

      if (chunks.length > 0 && this.modelLoaded) {
        hasSubtitle = true;
        const avg = new Float32Array(this.dim);
        for (const ch of chunks) {
          const rawV = this.encodeText(ch);
          subChunkVecs.push(rawV);
          for (let j = 0; j < this.dim; j++) avg[j] += rawV[j];
        }
        let normSq = 0.0;
        for (let j = 0; j < this.dim; j++) {
          avg[j] /= chunks.length;
          normSq += avg[j] * avg[j];
        }
        const norm = Math.sqrt(normSq);
        if (norm > 1e-12) {
          for (let j = 0; j < this.dim; j++) avg[j] /= norm;
        }
        subGlobalVec = avg;
      }

      const title = (videoInfo && videoInfo.title) || "";
      const titleWords = this.extractTitleWords(title);

      return {
        bvid: videoInfo?.bvid || "",
        aid: Number(videoInfo?.aid || 0),
        cid: Number(videoInfo?.cid || 0),
        title,
        titleWords,
        titleIncludesWhale: hasWhaleInVideoTitle(title, this.rhetoricCfg),
        metaVec,
        hasSubtitle,
        subGlobalVec,
        subChunkVecs,
      };
    }

    _scorePass1Linear(ws, wc, maskedText, rawScalars) {
      const p1 = this.p1;
      const dim = this.dim;

      let dotStruct = 0.0;
      let dotContent = 0.0;
      for (let i = 0; i < dim; i++) {
        dotStruct += p1.wStruct[i] * ws[i];
        dotContent += p1.wContent[i] * wc[i];
      }

      let dotScalars = 0.0;
      const denom = p1.scalarDenom > 1e-9 ? p1.scalarDenom : 2.0;
      for (let k = 0; k < 4; k++) {
        const sd = p1.scalarStd[k] > 1e-6 ? p1.scalarStd[k] : 1e-6;
        const z = (rawScalars[k] - p1.scalarMean[k]) / sd / denom;
        dotScalars += p1.wScalars[k] * z;
      }

      const atomStr = preprocessCharAtomNum(maskedText || "", p1.useNumMask);
      const tfMap = new Map();
      const idxMap = p1.ngramIndexMap;
      const strLen = atomStr.length;
      for (let n = p1.ngramMin; n <= p1.ngramMax; n++) {
        if (strLen < n) continue;
        for (let i = 0; i <= strLen - n; i++) {
          const gram = atomStr.slice(i, i + n);
          const tid = idxMap.get(gram);
          if (tid !== undefined) {
            tfMap.set(tid, (tfMap.get(tid) || 0) + 1);
          }
        }
      }

      let ngramScore = 0.0;
      if (tfMap.size > 0) {
        let sumSq = 0.0;
        let rawDot = 0.0;
        for (const [tid, tf] of tfMap.entries()) {
          const vt = (1.0 + Math.log(tf)) * p1.ngramIdf[tid];
          sumSq += vt * vt;
          rawDot += p1.ngramWeights[tid] * vt;
        }
        if (sumSq > 0.0) {
          ngramScore = p1.ngramScale * (rawDot / Math.sqrt(sumSq));
        }
      }

      const d1 = p1.bias + dotStruct + p1.wcScale * dotContent + dotScalars + ngramScore;
      const p1Prob = sigmoidClipped(p1.plattA * d1 + p1.plattB);
      return {
        d1,
        p1: p1Prob,
        ngramScore,
        ngramHits: tfMap.size,
      };
    }

    _applySubtitleCompatResidual(prob, cVec, videoCtx) {
      const subCfg = this.stage2SubCompat;
      if (!subCfg || !subCfg.enabled || !videoCtx || !videoCtx.hasSubtitle || !videoCtx.subGlobalVec) {
        return { prob, sSubGlobal: 0.0, sSpread: 0.0, usedSub: false };
      }
      const sSubGlobal = Math.max(-1.0, Math.min(1.0, this._dot(cVec, videoCtx.subGlobalVec)));
      let sSpread = 0.0;
      const chunks = videoCtx.subChunkVecs || [];
      const subChunkThresh = Number(
        subCfg.sub_chunk_threshold !== undefined
          ? subCfg.sub_chunk_threshold
          : this.dim >= 512
          ? 0.35
          : 0.3
      );
      if (chunks.length > 0) {
        let hitCount = 0;
        for (let i = 0; i < chunks.length; i++) {
          if (this._dot(cVec, chunks[i]) > subChunkThresh) hitCount += 1;
        }
        sSpread = hitCount / chunks.length;
      }
      const stats = subCfg.feature_stats || {};
      const stSub = stats.s_sub_global || { mean: 0.0, std: 1.0 };
      const stSpr = stats.s_spread || { mean: 0.0, std: 1.0 };
      const zSub = (sSubGlobal - Number(stSub.mean || 0)) / (Math.abs(Number(stSub.std || 1)) > 1e-9 ? Number(stSub.std) : 1.0);
      const zSpr = (sSpread - Number(stSpr.mean || 0)) / (Math.abs(Number(stSpr.std || 1)) > 1e-9 ? Number(stSpr.std) : 1.0);
      const w = subCfg.weights || [0.0, 0.0];
      const scale = Number(subCfg.residual_scale || 0.0);
      const pc = Math.max(1e-4, Math.min(1.0 - 1e-4, prob));
      const logitFinal = Math.log(pc / (1.0 - pc)) + scale * (Number(w[0] || 0) * zSub + Number(w[1] || 0) * zSpr);
      return {
        prob: sigmoidClipped(logitFinal),
        sSubGlobal,
        sSpread,
        usedSub: true,
      };
    }

    scoreComment(comment, videoCtx = null) {
      if (!this.rulesLoaded && !this.loaded) {
        return null;
      }

      const rpid = Number(comment.rpid || 0);
      const uname = String(comment.uname || "");
      const rawContent = String(comment.rawContent || comment.raw_content || "");
      const userLevel = Number(comment.userLevel !== undefined ? comment.userLevel : comment.user_level || 0);
      const likeCount = Number(comment.likeCount !== undefined ? comment.likeCount : comment.like_count || 0);

      // 1. Highest priority: user manual override
      const manual = this.manualOverrides.get(rpid);
      if (manual) {
        const isAi = manual.label === 1;
        return {
          rpid,
          prob: isAi ? 1.0 : 0.0,
          p1: isAi ? 1.0 : 0.0,
          p2: null,
          pass2Applied: false,
          pass2Reason: "人工覆写锁定",
          canPass2: false,
          isAi,
          isStrictAi: isAi,
          needsSubtitleReview: false,
          source: "manual_override",
          matchedRule: manual.label === 1 ? "手动标记AI" : "手动标记真人",
          cleanContent: manual.clean_content,
          maskedContent: manual.masked_content,
          effLen: computeClusterEffLen(manual.clean_content),
          likeCount,
          ws: null,
          wcCollapsed: null,
          chSet: null,
          uMaxWcBand: 0,
          rBandSimXP1: 0,
          gLikeSupBand: 0,
          windowTotal: 0,
          windowValidLong: 0,
          ngramScore: 0,
          ngramHits: 0,
          sRhetoric: 0,
          sPunct: 0,
          sMeta: 0,
          sSubGlobal: 0,
          sSpread: 0,
          hasSubtitle: Boolean(videoCtx && videoCtx.hasSubtitle),
          manualLabel: manual.label,
        };
      }

      const cleanContent = this.cleanText(rawContent);
      const maskedContent = this.maskText(cleanContent, videoCtx);
      const anchor = this.judgeAnchor(uname, rawContent, cleanContent, userLevel, likeCount, videoCtx);
      const effLen = computeClusterEffLen(cleanContent || rawContent);

      if (anchor.source === "repetitive_spam" || anchor.source === "human_summon_bot") {
        return {
          rpid,
          prob: 0.0,
          p1: 0.0,
          p2: null,
          pass2Applied: false,
          pass2Reason: "规则短路",
          canPass2: false,
          isAi: false,
          isStrictAi: false,
          needsSubtitleReview: false,
          source: anchor.source,
          matchedRule: anchor.matchedRule,
          cleanContent,
          maskedContent,
          effLen,
          likeCount,
          ws: null,
          wcCollapsed: null,
          chSet: null,
          uMaxWcBand: 0,
          rBandSimXP1: 0,
          gLikeSupBand: 0,
          windowTotal: 0,
          windowValidLong: 0,
          ngramScore: 0,
          ngramHits: 0,
          sRhetoric: 0,
          sPunct: 0,
          sMeta: 0,
          sSubGlobal: 0,
          sSpread: 0,
          hasSubtitle: Boolean(videoCtx && videoCtx.hasSubtitle),
        };
      }

      // Fast rule execution even before base model & classifier JSON finish downloading
      if (!this.loaded || !this.p1) {
        if (anchor.label === 1) {
          return {
            rpid,
            prob: 0.999,
            p1: 0.999,
            p2: null,
            pass2Applied: false,
            pass2Reason: "规则命中",
            canPass2: false,
            isAi: true,
            isStrictAi: true,
            needsSubtitleReview: false,
            source: anchor.source,
            matchedRule: anchor.matchedRule,
            cleanContent,
            maskedContent,
            effLen,
            likeCount,
            ws: null,
            wcCollapsed: null,
            chSet: null,
            uMaxWcBand: 0,
            rBandSimXP1: 0,
            gLikeSupBand: 0,
            windowTotal: 0,
            windowValidLong: 0,
            ngramScore: 0,
            ngramHits: 0,
            sRhetoric: computeAiRhetoricScore(cleanContent, rawContent, videoCtx, this.rhetoricCfg),
            sPunct: computePunctuationNormScore(cleanContent),
            sMeta: 0,
            sSubGlobal: 0,
            sSpread: 0,
            hasSubtitle: Boolean(videoCtx && videoCtx.hasSubtitle),
          };
        }
        return null;
      }

      // Encode dual views + repeat-collapsed content view for Pass-2 co-page similarity
      const structInput = maskedContent || cleanContent || rawContent;
      const contentInput = cleanContent || rawContent;
      const collapsedInput = collapseInlineRepeats(contentInput);

      const sVec = this.encodeText(structInput);
      const cVec = this.encodeText(contentInput);
      const ws = this._centerAndNormalize(sVec, this.meanS);
      const wc = this._centerAndNormalize(cVec, this.meanC);
      const wcCollapsed =
        collapsedInput === contentInput
          ? wc
          : this._centerAndNormalize(this.encodeText(collapsedInput), this.meanC);
      const chSet = extractClusterCharSet(contentInput);

      const sRhetoric = computeAiRhetoricScore(cleanContent, rawContent, videoCtx, this.rhetoricCfg);
      const sPunct = computePunctuationNormScore(cleanContent);
      const hasMeta = Boolean(videoCtx && videoCtx.metaVec);
      let sMeta = 0.0;
      if (hasMeta) {
        sMeta = Math.max(-1.0, Math.min(1.0, this._dot(cVec, videoCtx.metaVec)));
      }

      const rawScalars = [sRhetoric, sPunct, sMeta, hasMeta ? 1.0 : 0.0];
      const p1Out = this._scorePass1Linear(ws, wc, maskedContent || cleanContent, rawScalars);

      // Positive rule anchor short-circuits its own verdict, while still supplying
      // its stage-1 vector & p1 as a semantic neighbor for co-page clustering in the same window.
      if (anchor.label === 1) {
        return {
          rpid,
          prob: 0.999,
          p1: p1Out.p1,
          p2: null,
          pass2Applied: false,
          pass2Reason: "规则命中",
          canPass2: false,
          isAi: true,
          isStrictAi: true,
          needsSubtitleReview: false,
          source: anchor.source,
          matchedRule: anchor.matchedRule,
          cleanContent,
          maskedContent,
          effLen,
          likeCount,
          ws,
          wcCollapsed,
          chSet,
          uMaxWcBand: 0,
          rBandSimXP1: 0,
          gLikeSupBand: 0,
          windowTotal: 0,
          windowValidLong: 0,
          ngramScore: Number(p1Out.ngramScore.toFixed(4)),
          ngramHits: p1Out.ngramHits,
          sRhetoric,
          sPunct,
          sMeta: Number(sMeta.toFixed(4)),
          sSubGlobal: 0,
          sSpread: 0,
          hasSubtitle: Boolean(videoCtx && videoCtx.hasSubtitle),
        };
      }

      const subRes = this._applySubtitleCompatResidual(p1Out.p1, cVec, videoCtx);
      const curProb = subRes.prob;
      const p1Th = this.getEffectiveThresholds(false);
      const isStrictAi = curProb >= p1Th.tau_strict;
      const isAi = curProb >= p1Th.tau_opt;
      const needsSubtitleReview =
        Boolean(this.stage2SubCompat && this.stage2SubCompat.enabled) &&
        !subRes.usedSub &&
        curProb >= p1Th.tau_low &&
        curProb < p1Th.tau_strict;

      return {
        rpid,
        prob: curProb,
        p1: p1Out.p1,
        p2: null,
        pass2Applied: false,
        pass2Reason: "待同页窗口校验",
        canPass2: true,
        isAi,
        isStrictAi,
        needsSubtitleReview,
        source: anchor.label === 0 ? "human_high_level" : subRes.usedSub ? "v1_pass1_sub" : "v1_pass1",
        matchedRule: anchor.label === 0 ? anchor.matchedRule : "",
        cleanContent,
        maskedContent,
        effLen,
        likeCount,
        ws,
        wcCollapsed,
        chSet,
        uMaxWcBand: 0,
        rBandSimXP1: 0,
        gLikeSupBand: 0,
        windowTotal: 0,
        windowValidLong: 0,
        ngramScore: Number(p1Out.ngramScore.toFixed(4)),
        ngramHits: p1Out.ngramHits,
        sRhetoric,
        sPunct,
        sMeta: Number(sMeta.toFixed(4)),
        sSubGlobal: Number(subRes.sSubGlobal.toFixed(4)),
        sSpread: Number(subRes.sSpread.toFixed(4)),
        hasSubtitle: subRes.usedSub,
      };
    }

    scorePass2Window(windowItems) {
      const items = Array.isArray(windowItems) ? windowItems : [];
      const nTotal = items.length;
      const p1Th = this.getEffectiveThresholds(false);
      const p2Th = this.getEffectiveThresholds(true);
      const p2Cfg = this.p2;

      const makeFallback = (reason, validCount = 0) =>
        items.map((it) => {
          const p1Val = Number(it.p1 !== undefined ? it.p1 : it.prob || 0);
          return {
            rpid: it.rpid,
            p1: p1Val,
            p2: null,
            prob: p1Val,
            pass2Applied: false,
            pass2Reason: reason,
            isAi: p1Val >= p1Th.tau_opt,
            isStrictAi: p1Val >= p1Th.tau_strict,
            clusterFeats: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            uMaxWcBand: 0,
            rBandSimXP1: 0,
            gLikeSupBand: 0,
            windowTotal: nTotal,
            windowValidLong: validCount,
          };
        });

      if (!p2Cfg || !p2Cfg.enabled || !this.pass2RuntimeEnabled) {
        return makeFallback("已关闭聚合复判", 0);
      }
      if (nTotal < p2Cfg.minPoolTotal) {
        return makeFallback(`窗口<${p2Cfg.minPoolTotal}条 (${nTotal})`, 0);
      }

      const validIdx = [];
      for (let i = 0; i < nTotal; i++) {
        const it = items[i];
        if (
          it &&
          Number(it.effLen || 0) >= p2Cfg.minCommentLen &&
          it.ws &&
          it.wcCollapsed &&
          it.chSet
        ) {
          validIdx.push(i);
        }
      }
      const mValid = validIdx.length;
      if (mValid < p2Cfg.minValidLong) {
        return makeFallback(`长评<${p2Cfg.minValidLong}条 (${mValid}/${nTotal})`, mValid);
      }

      const results = makeFallback(`短评<${p2Cfg.minCommentLen}字`, mValid);

      // Symmetric dot matrices over valid long comments only (m <= 30 => <= 435 pairs)
      const simWc = new Float64Array(mValid * mValid);
      const simWs = new Float64Array(mValid * mValid);
      for (let a = 0; a < mValid; a++) {
        const itA = items[validIdx[a]];
        simWc[a * mValid + a] = 1.0;
        simWs[a * mValid + a] = 1.0;
        for (let b = a + 1; b < mValid; b++) {
          const itB = items[validIdx[b]];
          const sw = this._dot(itA.wcCollapsed, itB.wcCollapsed);
          const ss = this._dot(itA.ws, itB.ws);
          simWc[a * mValid + b] = sw;
          simWc[b * mValid + a] = sw;
          simWs[a * mValid + b] = ss;
          simWs[b * mValid + a] = ss;
        }
      }

      const cjMaxEx = p2Cfg.jaccardMaxExclude;
      const cjLo = p2Cfg.jaccardBandMin;
      const cjHi = p2Cfg.jaccardBandMax;
      const cntSimTh = p2Cfg.cntSimThresh;
      const hiAncP1 = p2Cfg.hiAnchorP1;
      const hiSumSim = p2Cfg.hiSumSim;
      const likeInfSim = p2Cfg.likeInfSim;
      const likeDecay = p2Cfg.likeAdvDecay;
      const shortMax = p2Cfg.shortParaMaxLen;
      const logitEps = p2Cfg.logitClip;
      const scalerMean = p2Cfg.scalerMean;
      const scalerStd = p2Cfg.scalerStd;
      const weights = p2Cfg.weights;
      const metaBias = p2Cfg.bias;

      for (let a = 0; a < mValid; a++) {
        const origA = validIdx[a];
        const itA = items[origA];
        if (itA.canPass2 === false) {
          results[origA].pass2Reason = itA.pass2Reason || "规则短路";
          continue;
        }

        const sa = itA.chSet;
        const saSize = sa.size;
        let maxWcF = 0.0;
        let maxWcBand = 0.0;
        let top1Band = -Infinity;
        let top2Band = -Infinity;
        let bandCount = 0;
        let maxDualBand = 0.0;
        let cntParaBand = 0;
        let rMaxF = 0.0;
        let rMaxBand = 0.0;
        let rHiAnchor = 0.0;
        let rHiSum = 0.0;
        let bestParaLike = -1.0;
        let bestParaSim = 0.0;

        for (let b = 0; b < mValid; b++) {
          if (b === a) continue;
          const itB = items[validIdx[b]];
          const sb = itB.chSet;
          const sbSize = sb.size;
          let inter = 0;
          if (saSize <= sbSize) {
            for (const ch of sa) {
              if (sb.has(ch)) inter += 1;
            }
          } else {
            for (const ch of sb) {
              if (sa.has(ch)) inter += 1;
            }
          }
          const unionN = saSize + sbSize - inter;
          const cj = unionN > 0 ? inter / unionN : 0.0;
          if (cj >= cjMaxEx) continue;

          const swVal = simWc[a * mValid + b];
          const ssVal = simWs[a * mValid + b];
          const pj = Number(itB.p1 !== undefined ? itB.p1 : itB.prob || 0);

          if (swVal > maxWcF) maxWcF = swVal;
          const rpF = Math.max(0.0, swVal) * pj;
          if (rpF > rMaxF) rMaxF = rpF;
          if (swVal >= hiSumSim) rHiSum += pj;

          if (cj >= cjLo && cj <= cjHi) {
            if (swVal > maxWcBand) {
              maxWcBand = swVal;
              bestParaLike = Math.max(0.0, Number(itB.likeCount || 0));
              bestParaSim = swVal;
            }
            bandCount += 1;
            if (swVal >= top1Band) {
              top2Band = top1Band;
              top1Band = swVal;
            } else if (swVal > top2Band) {
              top2Band = swVal;
            }
            const du = 0.5 * (swVal + ssVal);
            if (du > maxDualBand) maxDualBand = du;
            if (swVal >= cntSimTh) cntParaBand += 1;
            if (rpF > rMaxBand) rMaxBand = rpF;
            if (pj >= hiAncP1 && swVal > rHiAnchor) rHiAnchor = swVal;
          }
        }

        const top2WcBand =
          bandCount >= 2 ? 0.5 * (top1Band + top2Band) : bandCount === 1 ? top1Band : 0.0;

        const likeI = Math.max(0.0, Number(itA.likeCount || 0));
        let gLikeInf = 0.0;
        if (bestParaLike >= 0.0 && bestParaSim >= likeInfSim) {
          gLikeInf = Math.max(0.0, Math.log1p(bestParaLike) - Math.log1p(likeI));
        }

        let gLikeSup = 0.0;
        if (bestParaLike >= 0.0) {
          const likeAdv = Math.max(0.0, Math.log1p(likeI) - Math.log1p(bestParaLike));
          gLikeSup = Math.max(0.0, maxWcBand) * Math.exp(-likeDecay * likeAdv);
        }

        const gShort = Number(itA.effLen || 0) <= shortMax ? Math.max(0.0, maxWcBand) : 0.0;

        const cFeats = [
          Math.max(0.0, maxWcF),
          Math.max(0.0, maxWcBand),
          Math.max(0.0, top2WcBand),
          Math.max(0.0, maxDualBand),
          Math.log1p(cntParaBand),
          rMaxF,
          rMaxBand,
          Math.max(0.0, rHiAnchor),
          Math.log1p(rHiSum),
          gLikeInf,
          gLikeSup,
          gShort,
        ];

        const p1Val = Number(itA.p1 !== undefined ? itA.p1 : itA.prob || 0);
        const p1Clamped = Math.max(logitEps, Math.min(1.0 - logitEps, p1Val));
        const logitP1 = Math.log(p1Clamped / (1.0 - p1Clamped));

        let zDot = metaBias;
        const sd0 = Math.abs(scalerStd[0]) >= 1e-9 ? scalerStd[0] : 1.0;
        zDot += weights[0] * ((logitP1 - scalerMean[0]) / sd0);
        for (let k = 0; k < 12; k++) {
          const sdK = Math.abs(scalerStd[k + 1]) >= 1e-9 ? scalerStd[k + 1] : 1.0;
          zDot += weights[k + 1] * ((cFeats[k] - scalerMean[k + 1]) / sdK);
        }

        const p2Val = sigmoidClipped(zDot);
        results[origA] = {
          rpid: itA.rpid,
          p1: p1Val,
          p2: p2Val,
          prob: p2Val,
          pass2Applied: true,
          pass2Reason: "同页群聚已校准",
          isAi: p2Val >= p2Th.tau_opt,
          isStrictAi: p2Val >= p2Th.tau_strict,
          clusterFeats: cFeats,
          uMaxWcBand: cFeats[1],
          rBandSimXP1: cFeats[6],
          gLikeSupBand: cFeats[10],
          windowTotal: nTotal,
          windowValidLong: mValid,
        };
      }

      return results;
    }
  }

  // ============================================================================
  // 5. Browser IndexedDB Persistence (Model + Local Pool + User Settings)
  // ============================================================================
  class WhaleIDBStore {
    constructor() {
      this.dbName = "BiliWhaleFilterDB";
      this.dbVersion = 1;
      this.db = null;
    }

    open() {
      if (this.db) return Promise.resolve(this.db);
      return new Promise((resolve, reject) => {
        if (typeof indexedDB === "undefined") {
          reject(new Error("IndexedDB unavailable"));
          return;
        }
        const req = indexedDB.open(this.dbName, this.dbVersion);
        req.onupgradeneeded = (e) => {
          const db = e.target.result;
          if (!db.objectStoreNames.contains("model_store")) {
            db.createObjectStore("model_store", { keyPath: "key" });
          }
          if (!db.objectStoreNames.contains("local_pool_store")) {
            db.createObjectStore("local_pool_store", { keyPath: "rpid" });
          }
          if (!db.objectStoreNames.contains("settings_store")) {
            db.createObjectStore("settings_store", { keyPath: "key" });
          }
        };
        req.onsuccess = (e) => {
          this.db = e.target.result;
          resolve(this.db);
        };
        req.onerror = () => reject(req.error);
      });
    }

    async get(storeName, key) {
      const db = await this.open();
      return new Promise((resolve, reject) => {
        const tx = db.transaction(storeName, "readonly");
        const req = tx.objectStore(storeName).get(key);
        req.onsuccess = () => resolve(req.result || null);
        req.onerror = () => reject(req.error);
      });
    }

    async put(storeName, val) {
      const db = await this.open();
      return new Promise((resolve, reject) => {
        const tx = db.transaction(storeName, "readwrite");
        const req = tx.objectStore(storeName).put(val);
        req.onsuccess = () => resolve(true);
        req.onerror = () => reject(req.error);
      });
    }

    async delete(storeName, key) {
      const db = await this.open();
      return new Promise((resolve, reject) => {
        const tx = db.transaction(storeName, "readwrite");
        const req = tx.objectStore(storeName).delete(key);
        req.onsuccess = () => resolve(true);
        req.onerror = () => reject(req.error);
      });
    }

    async getAll(storeName) {
      const db = await this.open();
      return new Promise((resolve, reject) => {
        const tx = db.transaction(storeName, "readonly");
        const req = tx.objectStore(storeName).getAll();
        req.onsuccess = () => resolve(req.result || []);
        req.onerror = () => reject(req.error);
      });
    }

    async clear(storeName) {
      const db = await this.open();
      return new Promise((resolve, reject) => {
        const tx = db.transaction(storeName, "readwrite");
        const req = tx.objectStore(storeName).clear();
        req.onsuccess = () => resolve(true);
        req.onerror = () => reject(req.error);
      });
    }
  }

  // ============================================================================
  // 5.5 Pure Request / Route Meta Helpers (Exported for Node.js Unit Tests)
  // ============================================================================
  function parseMainReplyRequestMeta(urlStr, data, origin = "https://www.bilibili.com") {
    let mode = "";
    let isFirstPage = false;
    let hasPaginationHint = false;
    try {
      const u = new URL(urlStr, origin);
      mode = u.searchParams.get("mode") || "";
      const nextParam = u.searchParams.get("next");
      const pagStr = u.searchParams.get("pagination_str");
      if (pagStr !== null) {
        hasPaginationHint = true;
        try {
          const parsedPag = JSON.parse(pagStr);
          isFirstPage = !parsedPag || !parsedPag.offset;
        } catch (_) {
          isFirstPage = false;
        }
      } else if (nextParam !== null) {
        hasPaginationHint = true;
        isFirstPage = nextParam === "0";
      } else {
        isFirstPage = true;
      }
    } catch (_) {}
    if (!mode && data && data.cursor && data.cursor.mode !== undefined) {
      mode = String(data.cursor.mode);
    }
    // Bilibili's WBI `wbi/main` returns `cursor.is_begin: true` even on page 2+ and empty `is_end: true` tails.
    // Only fall back to `cursor.is_begin` when the request URL carries no pagination parameter at all.
    if (!hasPaginationHint && data && data.cursor && data.cursor.is_begin) {
      isFirstPage = true;
    }
    const hasReplies = Boolean(
      data &&
        ((data.top && data.top.upper) ||
          (Array.isArray(data.top_replies) && data.top_replies.length > 0) ||
          (Array.isArray(data.replies) && data.replies.length > 0))
    );
    return { mode: mode || "3", isFirstPage, hasReplies };
  }

  function resolveVideoMetaFromSources({
    pathname = "",
    documentTitle = "",
    initialState = null,
    domMeta = null,
    fallbackAid = 0,
  }) {
    const init = initialState || {};
    const vd = init.videoData || {};
    const bvidMatch = /\/video\/(BV[0-9A-Za-z]+)/i.exec(pathname || "");
    const urlBvid = bvidMatch ? bvidMatch[1] : "";
    const initBvid = String(vd.bvid || "");
    const initMatchesUrl = Boolean(
      initBvid && (!urlBvid || initBvid.toLowerCase() === urlBvid.toLowerCase())
    );
    const dom = domMeta || {};
    const cleanDocTitle = String(documentTitle || "")
      .replace(/[_-]哔哩哔哩.*$/, "")
      .trim();

    if (initMatchesUrl) {
      const title = String(vd.title || dom.title || cleanDocTitle || "").trim();
      const desc = String(vd.desc || dom.desc || "");
      const tags =
        Array.isArray(init.tags) && init.tags.length > 0
          ? init.tags.map((t) => t && t.tag_name).filter(Boolean)
          : Array.isArray(dom.tags)
          ? dom.tags.filter(Boolean)
          : [];
      return {
        bvid: initBvid,
        aid: Number(vd.aid || init.aid || fallbackAid || 0),
        cid: Number(vd.cid || (vd.pages && vd.pages[0] && vd.pages[0].cid) || 0),
        title,
        desc,
        tags,
      };
    }

    // SPA-navigated page where SSR __INITIAL_STATE__ still points to the previous video
    const title = String(dom.title || cleanDocTitle || "").trim();
    const desc = String(dom.desc || "");
    const tags = Array.isArray(dom.tags) ? dom.tags.filter(Boolean) : [];
    return {
      bvid: urlBvid,
      aid: Number(fallbackAid || 0),
      cid: 0,
      title,
      desc,
      tags,
    };
  }

  function parseOpaqueColorLuminance(colorStr) {
    if (!colorStr || typeof colorStr !== "string") return null;
    const s = colorStr.trim().toLowerCase();
    if (!s || s === "transparent" || s === "none") return null;
    const m = /^rgba?\(\s*(\d+(?:\.\d+)?)\s*[, ]\s*(\d+(?:\.\d+)?)\s*[, ]\s*(\d+(?:\.\d+)?)(?:\s*[,/]\s*([0-9.]+%?))?\s*\)$/.exec(
      s
    );
    if (!m) return null;
    let alpha = 1;
    if (m[4] !== undefined) {
      alpha = m[4].endsWith("%") ? parseFloat(m[4]) / 100 : parseFloat(m[4]);
    }
    if (!Number.isFinite(alpha) || alpha <= 0.05) return null;
    const r = Number(m[1]);
    const g = Number(m[2]);
    const b = Number(m[3]);
    if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) return null;
    return 0.299 * r + 0.587 * g + 0.114 * b;
  }

  function detectDarkThemeFromEnv({
    htmlClasses = [],
    htmlAttrs = {},
    bodyClasses = [],
    bodyAttrs = {},
    commentBgColor = "",
    bodyBgColor = "",
    htmlBgColor = "",
  } = {}) {
    const getAttr = (k) => {
      const hv = htmlAttrs && htmlAttrs[k] !== undefined ? String(htmlAttrs[k]).toLowerCase().trim() : "";
      if (hv) return hv;
      const bv = bodyAttrs && bodyAttrs[k] !== undefined ? String(bodyAttrs[k]).toLowerCase().trim() : "";
      return bv;
    };

    // Dark-mode extensions (e.g. Dark Reader) take highest priority
    const darkReaderScheme = getAttr("data-darkreader-scheme");
    if (darkReaderScheme === "dark") return true;
    if (darkReaderScheme === "light") return false;

    const darkClasses = new Set(["night-mode", "dark", "dark-theme", "bili-dark", "bewly-dark", "darkreader"]);
    const allClasses = [...(htmlClasses || []), ...(bodyClasses || [])].map((c) => String(c || "").toLowerCase());
    if (allClasses.some((c) => darkClasses.has(c))) return true;

    const dataDark = getAttr("data-dark");
    if (dataDark === "true" || dataDark === "1") return true;
    if (dataDark === "false" || dataDark === "0") return false;

    const dataTheme = getAttr("data-theme") || getAttr("data-color-scheme");
    if (dataTheme === "dark" || dataTheme === "night") return true;
    if (dataTheme === "light" || dataTheme === "day") return false;

    // Inspect actual page background luminance (comment host -> body -> html).
    // Strictly follows Bilibili page appearance and never lets OS prefers-color-scheme
    // turn controls dark on a light page.
    for (const bg of [commentBgColor, bodyBgColor, htmlBgColor]) {
      const lum = parseOpaqueColorLuminance(bg);
      if (lum !== null) {
        return lum < 128;
      }
    }
    return false;
  }

  // ============================================================================
  // 6. Browser Runtime Controller (API Hook + Lazy Subtitle + Shadow DOM UI)
  // ============================================================================
  function initBrowserRuntime() {
    if (typeof window === "undefined" || typeof document === "undefined") {
      return;
    }

    const pageWindow = typeof unsafeWindow !== "undefined" ? unsafeWindow : window;
    const engine = new WhaleClientEngine();
    const idb = new WhaleIDBStore();

    const state = {
      edgeTier: DEFAULT_EDGE_TIER, // 'standard' | 'compact_1k'
      pass2Enabled: true,          // enable co-page clustering re-scoring (K=30)
      visualMode: "tiered",        // 'tiered' | 'badge_only' | 'hide_all'
      debugMode: false,            // default: clean UI without internal metrics/buttons
      customThresholds: null,      // { tau_opt, tau_strict } | null (model calibrated defaults)
      rulesUrl: "",
      modelRepo: "",
      datasetRepo: "",
      jiebaWasmUrl: "",
      assets: {
        rules: { ready: true, status: "内置默认", detail: "", updatedAt: 0 },
        jieba: { ready: false, status: "内置回退", detail: "", updatedAt: 0 },
        model: { ready: false, status: "初始化中", detail: "", updatedAt: 0 },
        classifier: { ready: false, status: "初始化中", detail: "", updatedAt: 0 },
      },
      stagedLocal: {},
      syncingAssets: false,
      syncToken: 0,
      syncAbortController: null,
      commentMetaMap: new Map(), // rpid -> commentMeta
      scoreMap: new Map(),       // rpid -> scoreBreakdown
      activeViewRpids: new Set(), // rpids in current sort view (for accurate stats)
      textLookupMap: new Map(),  // normalized(uname+clean) -> rpid
      videoCtxByBvid: new Map(), // bvid -> videoCtx
      windowPoolByVideo: new Map(), // videoKey -> { sortMode, orderedRpids, rpidSet, dirtyWindows }
      pass2Timer: null,
      subtitleFetching: new Set(),
      subtitleFetched: new Set(),
      grayQueueByBvid: new Map(), // bvid -> Set<rpid>
      wbiKeys: {
        imgKey: "7cd084941338484aae1ad9425b84077c",
        subKey: "4932caff0ff746eab6f01bf08b70ac45",
        updatedAt: 0,
      },
      expandedRpids: new Set(),
      panelOpen: false,
      lastUrl: typeof location !== "undefined" ? location.href : "",
      currentVideoKey: "",
      currentVideoAid: 0,
      widgetPos: null, // { x, y } top-left viewport coordinates
      pageStats: { scanned: 0, suspected: 0, collapsed: 0 },
    };

    function getDatasetFilename(tier = state.edgeTier) {
      return tier === "compact_1k" ? "metadata_compact_1k.json" : "metadata.json";
    }

    function formatClassifierDetail(meta, sizeBytes = 0) {
      const tierTag = meta.edge_tier === "compact_1k" ? "轻量版" : "标准版";
      const vocabCnt = (meta.pass1_linear && Array.isArray(meta.pass1_linear.vocab))
        ? meta.pass1_linear.vocab.length
        : 0;
      const ver = meta.version || DEFAULT_DATASET_VERSION;
      const sz = sizeBytes > 0 ? ` · ${formatSize(sizeBytes)}` : "";
      return `${tierTag} ${vocabCnt}词 (${ver})${sz}`;
    }

    function saveSetting(key, val) {
      try {
        if (typeof GM_setValue === "function") GM_setValue(key, val);
      } catch (_) {}
      idb.put("settings_store", { key, val }).catch(() => {});
    }

    function formatSize(bytes) {
      if (!bytes || bytes <= 0) return "";
      if (bytes >= 1048576) return `${(bytes / 1048576).toFixed(2)} MiB`;
      return `${(bytes / 1024).toFixed(1)} KB`;
    }

    function buildHfUrls(repoOrUrl, filename, isDataset = false) {
      const target = String(repoOrUrl || "").trim() || (isDataset ? DEFAULT_DATASET_REPO : DEFAULT_BASE_MODEL_REPO);
      if (/^https?:\/\//i.test(target)) {
        const clean = target.replace(/\/+$/, "");
        return clean.endsWith("/" + filename) ? [clean] : [`${clean}/${filename}`];
      }
      return DEFAULT_HF_MIRRORS.map((host) =>
        isDataset
          ? `${host}/datasets/${target}/resolve/main/${filename}`
          : `${host}/${target}/resolve/main/${filename}`
      );
    }

    function downloadResource(url, responseType = "arraybuffer", options = {}) {
      const timeoutMs =
        Number(options.timeoutMs) > 0
          ? Number(options.timeoutMs)
          : responseType === "json" || responseType === "text"
          ? 15000
          : 30000;
      const signal = options.signal || null;

      return new Promise((resolve, reject) => {
        if (signal && signal.aborted) {
          reject(new Error("请求已中止"));
          return;
        }
        let settled = false;
        let gmReq = null;
        let fetchCtrl = null;
        let timer = null;

        const cleanup = () => {
          if (timer !== null) {
            clearTimeout(timer);
            timer = null;
          }
          if (signal && onSignalAbort) {
            try {
              signal.removeEventListener("abort", onSignalAbort);
            } catch (_) {}
          }
        };
        const safeResolve = (val) => {
          if (settled) return;
          settled = true;
          cleanup();
          resolve(val);
        };
        const safeReject = (err) => {
          if (settled) return;
          settled = true;
          cleanup();
          reject(err instanceof Error ? err : new Error(String(err || "请求失败")));
        };
        const abortActive = () => {
          try {
            if (gmReq && typeof gmReq.abort === "function") gmReq.abort();
          } catch (_) {}
          try {
            if (fetchCtrl) fetchCtrl.abort();
          } catch (_) {}
        };
        const onSignalAbort = () => {
          abortActive();
          safeReject(new Error("请求已中止"));
        };
        if (signal) {
          signal.addEventListener("abort", onSignalAbort, { once: true });
        }

        // JS-side hard watchdog so blocked @connect or hanging GM_xmlhttpRequest can never deadlock sync
        timer = setTimeout(() => {
          abortActive();
          safeReject(new Error(`请求超时 (${Math.round(timeoutMs / 1000)}s)`));
        }, timeoutMs);

        if (typeof GM_xmlhttpRequest === "function") {
          try {
            gmReq = GM_xmlhttpRequest({
              method: "GET",
              url,
              responseType: responseType === "json" ? "text" : responseType,
              timeout: timeoutMs,
              onload: (resp) => {
                if (resp.status >= 200 && resp.status < 300) {
                  if (responseType === "json") {
                    try {
                      safeResolve(JSON.parse(resp.responseText || resp.response || "{}"));
                    } catch (e) {
                      safeReject(new Error(`Invalid JSON from ${url}: ${e.message}`));
                    }
                  } else if (resp.response) {
                    safeResolve(resp.response);
                  } else {
                    safeReject(new Error(`Empty response from ${url}`));
                  }
                } else {
                  const detail = resp.statusText ? ` ${resp.statusText}` : "";
                  safeReject(new Error(`HTTP ${resp.status || 0}${detail}`));
                }
              },
              onerror: (err) => {
                const msg =
                  (err instanceof Error && err.message) ||
                  (err && (err.error || err.statusText)) ||
                  "网络请求失败或跨域被拦截";
                safeReject(new Error(String(msg)));
              },
              onabort: () => safeReject(new Error("请求已中止")),
              ontimeout: () => safeReject(new Error(`请求超时 (${Math.round(timeoutMs / 1000)}s)`)),
            });
          } catch (syncErr) {
            safeReject(syncErr);
          }
        } else {
          fetchCtrl = typeof AbortController === "function" ? new AbortController() : null;
          pageWindow
            .fetch(url, fetchCtrl ? { signal: fetchCtrl.signal } : undefined)
            .then((r) => {
              if (!r.ok) return Promise.reject(new Error(`HTTP ${r.status}`));
              return responseType === "json" ? r.json() : responseType === "text" ? r.text() : r.arrayBuffer();
            })
            .then(safeResolve)
            .catch((err) => safeReject(err instanceof Error ? err : new Error(String(err || "fetch failed"))));
        }
      });
    }

    async function downloadWithMirrors(urls, responseType = "arraybuffer", options = {}) {
      let lastErr = null;
      const signal = options.signal || null;
      for (const u of urls) {
        if (!u) continue;
        if (signal && signal.aborted) {
          throw new Error("请求已中止");
        }
        try {
          return { data: await downloadResource(u, responseType, options), url: u };
        } catch (err) {
          lastErr = err;
          if (signal && signal.aborted) throw err;
        }
      }
      throw lastErr || new Error("所有镜像源均请求失败");
    }

    function applyReadyRefresh({ clearVideoCtx = false } = {}) {
      if (clearVideoCtx) {
        state.videoCtxByBvid.clear();
      } else {
        for (const vCtx of state.videoCtxByBvid.values()) {
          if (vCtx && vCtx.title) {
            vCtx.titleWords = engine.extractTitleWords(vCtx.title);
          }
        }
      }
      reScoreAllKnownComments();
      refreshAllCommentsUI();
      refreshPanelUI();
    }

    async function syncRulesAsset(cached, forceRemote = false, signal = null) {
      const now = Date.now();
      const stale = !cached || !cached.rulesJson || now - (cached.checkedAt || 0) >= BG_CHECK_INTERVAL_MS;
      if (!forceRemote && !stale) return;
      state.assets.rules = { ...state.assets.rules, status: "检查更新中" };
      refreshPanelUI();
      const urls = state.rulesUrl ? [state.rulesUrl] : DEFAULT_RULES_URLS;
      const { data } = await downloadWithMirrors(urls, "json", { signal });
      if (signal && signal.aborted) return;
      engine.loadAnchorRules(data);
      const rawBytes = JSON.stringify(data).length;
      await idb.put("model_store", {
        key: "asset_rules",
        rulesJson: data,
        checkedAt: now,
        updatedAt: now,
        sizeBytes: rawBytes,
        source: state.rulesUrl ? "自定义URL" : "GitHub/jsDelivr",
      });
      state.assets.rules = {
        ready: true,
        status: "已就绪",
        detail: `${formatSize(rawBytes)} · 远程同步`,
        updatedAt: now,
      };
      applyReadyRefresh({ clearVideoCtx: false });
    }

    async function syncJiebaWasmAsset(cached, forceRemote = false, signal = null) {
      if (engine.jiebaReady && JiebaWasmBridge.isReady() && !forceRemote) return;
      state.assets.jieba = { ...state.assets.jieba, status: "下载中..." };
      refreshPanelUI();
      const urls = state.jiebaWasmUrl ? [state.jiebaWasmUrl] : DEFAULT_JIEBA_WASM_URLS;
      const { data: wasmBuf } = await downloadWithMirrors(urls, "arraybuffer", { signal });
      if (signal && signal.aborted) return;
      if (!wasmBuf || wasmBuf.byteLength < 100000) {
        throw new Error("jieba_rs_wasm_bg.wasm 体积异常");
      }
      await engine.initJiebaWasmAsync(wasmBuf);
      const now = Date.now();
      await idb.put("model_store", {
        key: "asset_jieba_wasm",
        wasmBuffer: wasmBuf,
        version: "2.4.0",
        updatedAt: now,
        sizeBytes: wasmBuf.byteLength,
        source: "npm/jsDelivr",
      });
      state.assets.jieba = {
        ready: true,
        status: "WASM 就绪",
        detail: formatSize(wasmBuf.byteLength),
        updatedAt: now,
      };
      applyReadyRefresh({ clearVideoCtx: false });
    }

    async function syncBaseModelAsset(cached, forceRemote = false, overrideRepo = null, signal = null) {
      const targetRepo = overrideRepo || state.modelRepo || DEFAULT_BASE_MODEL_REPO;
      const repoMatches = cached && cached.modelRepo === targetRepo && cached.tokenizerJson && cached.modelBuffer;
      if (repoMatches && engine.modelLoaded && !forceRemote) return;
      state.assets.model = { ...state.assets.model, status: "拉取词向量..." };
      refreshPanelUI();
      const [tokRes, binRes] = await Promise.all([
        downloadWithMirrors(buildHfUrls(targetRepo, "tokenizer.json", false), "json", { signal }),
        downloadWithMirrors(buildHfUrls(targetRepo, "model.safetensors", false), "arraybuffer", { signal }),
      ]);
      if (signal && signal.aborted) return;
      const info = engine.loadBaseModelAssets({
        tokenizerJson: tokRes.data,
        modelSafetensors: binRes.data,
      });
      const now = Date.now();
      await idb.put("model_store", {
        key: "asset_base_model",
        modelRepo: targetRepo,
        tokenizerJson: tokRes.data,
        modelBuffer: binRes.data,
        updatedAt: now,
        sizeBytes: binRes.data.byteLength,
        source: targetRepo,
      });
      state.assets.model = {
        ready: true,
        status: "已就绪",
        detail: `${info.embDtype} ${info.vocabSize}×${info.dim}d · ${formatSize(binRes.data.byteLength)}`,
        updatedAt: now,
      };
      applyReadyRefresh({ clearVideoCtx: true });
    }

    async function syncDatasetAsset(cached, forceRemote = false, signal = null) {
      const targetRepo = state.datasetRepo || DEFAULT_DATASET_REPO;
      const desiredTier = state.edgeTier || DEFAULT_EDGE_TIER;
      const filename = getDatasetFilename(desiredTier);
      const now = Date.now();
      const validCachedV1 = Boolean(
        cached &&
          cached.metadataJson &&
          Number(cached.metadataJson.schema_version) === 1 &&
          cached.metadataJson.pass1_linear
      );
      const repoChanged = !validCachedV1 || cached.datasetRepo !== targetRepo;
      const tierChanged = !validCachedV1 || (cached.edgeTier || cached.metadataJson.edge_tier) !== desiredTier;
      const stale =
        repoChanged || tierChanged || now - (cached.checkedAt || 0) >= BG_CHECK_INTERVAL_MS;
      if (!forceRemote && !stale && engine.dataLoaded && engine.edgeTier === desiredTier) return;

      state.assets.classifier = { ...state.assets.classifier, status: `拉取 ${filename}...` };
      refreshPanelUI();
      const metaRes = await downloadWithMirrors(buildHfUrls(targetRepo, filename, true), "json", { signal });
      if (signal && signal.aborted) return;
      const newMeta = metaRes.data;
      if (!newMeta || Number(newMeta.schema_version) !== 1 || !newMeta.pass1_linear) {
        throw new Error(`远端 ${filename} 不是有效的 schema_version=1 分类模型资产`);
      }

      const rawBytes = JSON.stringify(newMeta).length;
      const unchanged =
        !forceRemote &&
        !repoChanged &&
        !tierChanged &&
        validCachedV1 &&
        cached.version === newMeta.version &&
        cached.generatedAt === newMeta.generated_at &&
        engine.dataLoaded;

      if (!unchanged) {
        engine.loadV1DatasetAssets({ metadataJson: newMeta });
      }
      await idb.put("model_store", {
        key: "asset_pool_data",
        datasetRepo: targetRepo,
        edgeTier: newMeta.edge_tier || desiredTier,
        metadataJson: newMeta,
        version: newMeta.version || DEFAULT_DATASET_VERSION,
        generatedAt: newMeta.generated_at || "",
        checkedAt: now,
        updatedAt: now,
        sizeBytes: rawBytes,
        source: targetRepo,
      });
      state.assets.classifier = {
        ready: true,
        status: "已就绪",
        detail: formatClassifierDetail(newMeta, rawBytes),
        updatedAt: now,
      };

      // Ensure base model matches metadata.base_model_repo if user didn't pin a custom one
      if (!state.modelRepo && newMeta.base_model_repo) {
        const cachedModel = await idb.get("model_store", "asset_base_model");
        if (!cachedModel || cachedModel.modelRepo !== newMeta.base_model_repo) {
          await syncBaseModelAsset(cachedModel, false, newMeta.base_model_repo, signal);
        }
      }
      applyReadyRefresh({ clearVideoCtx: true });
    }

    async function syncAllAssets(forceRemote = false) {
      if (state.syncingAssets) {
        if (!forceRemote) return;
        // User-triggered sync preempts any slow or hung background sync immediately
        if (state.syncAbortController) {
          try {
            state.syncAbortController.abort();
          } catch (_) {}
        }
      }
      const myToken = ++state.syncToken;
      const controller = typeof AbortController === "function" ? new AbortController() : null;
      state.syncAbortController = controller;
      const signal = controller ? controller.signal : null;
      state.syncingAssets = true;
      refreshPanelUI();
      try {
        const [cachedRules, cachedJieba, cachedModel, cachedClassifier] = await Promise.all([
          idb.get("model_store", "asset_rules").catch(() => null),
          idb.get("model_store", "asset_jieba_wasm").catch(() => null),
          idb.get("model_store", "asset_base_model").catch(() => null),
          idb.get("model_store", "asset_pool_data").catch(() => null),
        ]);
        if (myToken !== state.syncToken) return;

        const tasks = [
          syncRulesAsset(cachedRules, forceRemote, signal).catch((e) => {
            if (myToken !== state.syncToken) return;
            console.warn("[BiliWhaleFilter] rules sync warning:", e);
            const hasCached = Boolean(cachedRules && cachedRules.rulesJson);
            state.assets.rules = {
              ready: true,
              status: hasCached ? "缓存就绪" : "内置回退",
              detail: hasCached ? formatSize(cachedRules.sizeBytes || 0) : e.message,
              updatedAt: hasCached ? cachedRules.updatedAt || 0 : Date.now(),
            };
          }),
          syncJiebaWasmAsset(cachedJieba, forceRemote, signal).catch((e) => {
            if (myToken !== state.syncToken) return;
            console.warn("[BiliWhaleFilter] jieba-wasm sync warning:", e);
            state.assets.jieba = engine.jiebaReady
              ? {
                  ready: true,
                  status: "WASM 就绪",
                  detail: cachedJieba ? formatSize(cachedJieba.sizeBytes || 0) : "",
                  updatedAt: (cachedJieba && cachedJieba.updatedAt) || Date.now(),
                }
              : { ready: false, status: "内置回退", detail: e.message, updatedAt: Date.now() };
          }),
          syncBaseModelAsset(cachedModel, forceRemote, null, signal).catch((e) => {
            if (myToken !== state.syncToken) return;
            console.warn("[BiliWhaleFilter] base model sync failed:", e);
            state.assets.model = engine.modelLoaded
              ? {
                  ready: true,
                  status: "缓存就绪",
                  detail: cachedModel ? formatSize(cachedModel.sizeBytes || 0) : "",
                  updatedAt: (cachedModel && cachedModel.updatedAt) || Date.now(),
                }
              : { ready: false, status: "加载失败", detail: e.message, updatedAt: Date.now() };
          }),
          syncDatasetAsset(cachedClassifier, forceRemote, signal).catch((e) => {
            if (myToken !== state.syncToken) return;
            console.warn("[BiliWhaleFilter] classifier sync failed:", e);
            state.assets.classifier = engine.dataLoaded
              ? {
                  ready: true,
                  status: "缓存就绪",
                  detail: engine.meta ? formatClassifierDetail(engine.meta, (cachedClassifier && cachedClassifier.sizeBytes) || 0) : "",
                  updatedAt: (cachedClassifier && cachedClassifier.updatedAt) || Date.now(),
                }
              : { ready: false, status: "加载失败", detail: e.message, updatedAt: Date.now() };
          }),
        ];
        await Promise.allSettled(tasks);
      } finally {
        if (myToken === state.syncToken) {
          state.syncingAssets = false;
          state.syncAbortController = null;
          refreshPanelUI();
        }
      }
    }

    async function installLocalAssetFiles(fileList) {
      const files = Array.from(fileList || []);
      if (!files.length) return [];
      const installed = [];
      for (const file of files) {
        const name = file.name.toLowerCase();
        if (name.endsWith(".wasm")) {
          const buf = await file.arrayBuffer();
          await engine.initJiebaWasmAsync(buf);
          await idb.put("model_store", {
            key: "asset_jieba_wasm",
            wasmBuffer: buf,
            version: "local",
            updatedAt: Date.now(),
            sizeBytes: buf.byteLength,
            source: `本地:${file.name}`,
          });
          state.assets.jieba = { ready: true, status: "WASM 就绪", detail: `本地 ${formatSize(buf.byteLength)}`, updatedAt: Date.now() };
          installed.push(file.name);
        } else if (name === "anchor_rules.json") {
          const rulesJson = JSON.parse(await file.text());
          engine.loadAnchorRules(rulesJson);
          await idb.put("model_store", {
            key: "asset_rules",
            rulesJson,
            checkedAt: Date.now(),
            updatedAt: Date.now(),
            sizeBytes: file.size,
            source: `本地:${file.name}`,
          });
          state.assets.rules = { ready: true, status: "已就绪", detail: `本地 ${formatSize(file.size)}`, updatedAt: Date.now() };
          installed.push(file.name);
        } else if (name === "tokenizer.json") {
          state.stagedLocal.tokenizerJson = JSON.parse(await file.text());
          state.stagedLocal.tokenizerName = file.name;
        } else if (name === "model.safetensors") {
          state.stagedLocal.modelBuffer = await file.arrayBuffer();
          state.stagedLocal.modelName = file.name;
        } else if (name.endsWith(".json")) {
          const parsed = JSON.parse(await file.text());
          if (parsed && Number(parsed.schema_version) === 1 && parsed.pass1_linear) {
            const meta = engine.loadV1DatasetAssets({ metadataJson: parsed });
            const tier = meta.edge_tier === "compact_1k" ? "compact_1k" : DEFAULT_EDGE_TIER;
            state.edgeTier = tier;
            saveSetting("edgeTier", tier);
            await idb.put("model_store", {
              key: "asset_pool_data",
              datasetRepo: state.datasetRepo || DEFAULT_DATASET_REPO,
              edgeTier: tier,
              metadataJson: meta,
              version: meta.version || "local",
              generatedAt: meta.generated_at || "",
              checkedAt: Date.now(),
              updatedAt: Date.now(),
              sizeBytes: file.size,
              source: `本地:${file.name}`,
            });
            state.assets.classifier = {
              ready: true,
              status: "本地就绪",
              detail: formatClassifierDetail(meta, file.size),
              updatedAt: Date.now(),
            };
            installed.push(file.name);
          } else if (parsed && parsed.anchor_positive_rules) {
            engine.loadAnchorRules(parsed);
            await idb.put("model_store", {
              key: "asset_rules",
              rulesJson: parsed,
              checkedAt: Date.now(),
              updatedAt: Date.now(),
              sizeBytes: file.size,
              source: `本地:${file.name}`,
            });
            state.assets.rules = { ready: true, status: "已就绪", detail: `本地 ${formatSize(file.size)}`, updatedAt: Date.now() };
            installed.push(file.name);
          } else {
            throw new Error(`不支持的 JSON 文件 ${file.name}（需要 schema_version=1 分类模型 JSON 或 anchor_rules.json）`);
          }
        }
      }

      if (state.stagedLocal.tokenizerJson && state.stagedLocal.modelBuffer) {
        const info = engine.loadBaseModelAssets({
          tokenizerJson: state.stagedLocal.tokenizerJson,
          modelSafetensors: state.stagedLocal.modelBuffer,
        });
        await idb.put("model_store", {
          key: "asset_base_model",
          modelRepo: state.modelRepo || DEFAULT_BASE_MODEL_REPO,
          tokenizerJson: state.stagedLocal.tokenizerJson,
          modelBuffer: state.stagedLocal.modelBuffer,
          updatedAt: Date.now(),
          sizeBytes: state.stagedLocal.modelBuffer.byteLength,
          source: "本地文件",
        });
        state.assets.model = {
          ready: true,
          status: "本地就绪",
          detail: `${info.embDtype} ${info.vocabSize}×${info.dim}d`,
          updatedAt: Date.now(),
        };
        installed.push("tokenizer.json+model.safetensors");
        delete state.stagedLocal.tokenizerJson;
        delete state.stagedLocal.modelBuffer;
      }

      applyReadyRefresh({ clearVideoCtx: true });
      return installed;
    }

    async function clearAllAssetCaches() {
      await idb.clear("model_store");
      engine.modelLoaded = false;
      engine.dataLoaded = false;
      engine.loaded = false;
      engine.jiebaReady = false;
      engine.p1 = null;
      engine.p2 = null;
      engine.loadAnchorRules(EMBEDDED_ANCHOR_RULES);
      state.assets = {
        rules: { ready: true, status: "内置默认", detail: "已重置", updatedAt: 0 },
        jieba: { ready: false, status: "已清除", detail: "", updatedAt: 0 },
        model: { ready: false, status: "已清除", detail: "", updatedAt: 0 },
        classifier: { ready: false, status: "已清除", detail: "", updatedAt: 0 },
      };
      state.videoCtxByBvid.clear();
      state.scoreMap.clear();
      reScoreAllKnownComments();
      refreshAllCommentsUI();
      refreshPanelUI();
    }

    async function loadSettingsAndPool() {
      try {
        const allSettings = await idb.getAll("settings_store");
        const map = new Map(allSettings.map((x) => [x.key, x.val]));
        const readStr = (k, def = "") =>
          map.has(k) ? String(map.get(k) || "") : typeof GM_getValue === "function" ? String(GM_getValue(k, def) || "") : def;
        const readBool = (k, def = false) =>
          map.has(k) ? Boolean(map.get(k)) : typeof GM_getValue === "function" ? Boolean(GM_getValue(k, def)) : def;
        const readObj = (k) => {
          if (map.has(k)) return map.get(k);
          if (typeof GM_getValue === "function") {
            const raw = GM_getValue(k, null);
            if (typeof raw === "string") {
              try {
                return JSON.parse(raw);
              } catch (_) {
                return null;
              }
            }
            return raw;
          }
          return null;
        };
        const rawTier = readStr("edgeTier", DEFAULT_EDGE_TIER);
        state.edgeTier = rawTier === "compact_1k" ? "compact_1k" : DEFAULT_EDGE_TIER;
        state.pass2Enabled = readBool("pass2Enabled", true);
        state.visualMode = readStr("visualMode", "tiered") || "tiered";
        state.rulesUrl = readStr("rulesUrl", "");
        state.modelRepo = readStr("modelRepo", "");
        state.datasetRepo = readStr("datasetRepo", "");
        state.jiebaWasmUrl = readStr("jiebaWasmUrl", "");
        state.debugMode = readBool("debugMode", false);

        const savedTh = readObj("customThresholds");
        if (
          savedTh &&
          Number.isFinite(Number(savedTh.tau_opt)) &&
          Number.isFinite(Number(savedTh.tau_strict))
        ) {
          state.customThresholds = engine.setCustomThresholds(savedTh);
        } else {
          state.customThresholds = null;
          engine.setCustomThresholds(null);
        }

        const savedPos = readObj("widgetPos");
        if (
          savedPos &&
          Number.isFinite(Number(savedPos.x)) &&
          Number.isFinite(Number(savedPos.y))
        ) {
          state.widgetPos = { x: Number(savedPos.x), y: Number(savedPos.y) };
        }
      } catch (_) {}
      engine.pass2RuntimeEnabled = state.pass2Enabled;

      try {
        const entries = await idb.getAll("local_pool_store");
        engine.loadPersistedLocalEntries(entries);
      } catch (_) {}

      // Step 1: Hydrate synchronously from IndexedDB caches (discard incompatible legacy caches cleanly)
      try {
        const [cachedRules, cachedJieba, cachedModel, cachedClassifier] = await Promise.all([
          idb.get("model_store", "asset_rules").catch(() => null),
          idb.get("model_store", "asset_jieba_wasm").catch(() => null),
          idb.get("model_store", "asset_base_model").catch(() => null),
          idb.get("model_store", "asset_pool_data").catch(() => null),
        ]);
        if (cachedRules && cachedRules.rulesJson) {
          engine.loadAnchorRules(cachedRules.rulesJson);
          state.assets.rules = {
            ready: true,
            status: "缓存就绪",
            detail: formatSize(cachedRules.sizeBytes || 0),
            updatedAt: cachedRules.updatedAt || 0,
          };
        }
        const desiredModelRepo = state.modelRepo || DEFAULT_BASE_MODEL_REPO;
        if (cachedModel && cachedModel.tokenizerJson && cachedModel.modelBuffer && cachedModel.modelRepo === desiredModelRepo) {
          const info = engine.loadBaseModelAssets({
            tokenizerJson: cachedModel.tokenizerJson,
            modelSafetensors: cachedModel.modelBuffer,
          });
          state.assets.model = {
            ready: true,
            status: "缓存就绪",
            detail: `${info.embDtype} ${info.vocabSize}×${info.dim}d · ${formatSize(cachedModel.sizeBytes || 0)}`,
            updatedAt: cachedModel.updatedAt || 0,
          };
        }
        const desiredDatasetRepo = state.datasetRepo || DEFAULT_DATASET_REPO;
        if (cachedClassifier) {
          const cachedMeta = cachedClassifier.metadataJson;
          const cachedVer = cachedMeta ? Number(cachedMeta.schema_version) : 0;
          const cachedTier = cachedClassifier.edgeTier || (cachedMeta && cachedMeta.edge_tier) || "";
          if (cachedVer !== 1 || !cachedMeta || !cachedMeta.pass1_linear) {
            // Silently discard incompatible legacy cache and let syncAllAssets fetch schema_version=1
            idb.delete("model_store", "asset_pool_data").catch(() => {});
            state.assets.classifier = {
              ready: false,
              status: "正在更新模型...",
              detail: "",
              updatedAt: 0,
            };
          } else if (cachedClassifier.datasetRepo === desiredDatasetRepo && cachedTier === state.edgeTier) {
            const meta = engine.loadV1DatasetAssets({ metadataJson: cachedMeta });
            state.assets.classifier = {
              ready: true,
              status: "缓存就绪",
              detail: formatClassifierDetail(meta, cachedClassifier.sizeBytes || 0),
              updatedAt: cachedClassifier.updatedAt || 0,
            };
          }
        }
        if (cachedJieba && cachedJieba.wasmBuffer) {
          engine
            .initJiebaWasmAsync(cachedJieba.wasmBuffer)
            .then(() => {
              state.assets.jieba = {
                ready: true,
                status: "WASM 就绪",
                detail: formatSize(cachedJieba.sizeBytes || cachedJieba.wasmBuffer.byteLength),
                updatedAt: cachedJieba.updatedAt || 0,
              };
              applyReadyRefresh({ clearVideoCtx: false });
            })
            .catch(() => {});
        }
        applyReadyRefresh({ clearVideoCtx: engine.loaded });
      } catch (err) {
        console.warn("[BiliWhaleFilter] Hydrate IDB cache failed:", err);
      }

      // Step 2: Concurrently download missing assets or run 12h background stale check
      syncAllAssets(false).catch(() => {});
    }

    function readLiveVideoDomMeta() {
      if (typeof document === "undefined") return { title: "", desc: "", tags: [] };
      const titleNode = document.querySelector(
        "h1.video-title, .video-info-title-inner h1, .video-info-title, .video-title"
      );
      const descNode = document.querySelector(
        ".desc-info-text, #v_desc .basic-desc-info, .video-desc-container .desc-info"
      );
      const tagNodes = document.querySelectorAll(
        ".tag-link, .tag-txt, .video-tag-container a, .tag-panel .tag-link"
      );
      const tags = [];
      for (const node of tagNodes) {
        const t = String(node.textContent || "").trim();
        if (t && !tags.includes(t)) tags.push(t);
      }
      return {
        title: titleNode ? String(titleNode.textContent || "").trim() : "",
        desc: descNode ? String(descNode.textContent || "").trim() : "",
        tags,
      };
    }

    function getCurrentVideoMeta() {
      return resolveVideoMetaFromSources({
        pathname: typeof location !== "undefined" ? location.pathname : "",
        documentTitle: typeof document !== "undefined" ? document.title : "",
        initialState: pageWindow.__INITIAL_STATE__ || {},
        domMeta: readLiveVideoDomMeta(),
        fallbackAid: state.currentVideoAid || 0,
      });
    }

    function ensureVideoContext() {
      if (!engine.loaded) return null;
      const meta = getCurrentVideoMeta();
      const key = meta.bvid || `aid_${meta.aid}` || "page_default";
      let ctx = state.videoCtxByBvid.get(key);
      // Re-encode after SPA navigation once live DOM title settles
      if (ctx && meta.title && meta.title !== ctx.title) {
        ctx = null;
      }
      if (!ctx) {
        ctx = engine.encodeVideoContext(meta, "");
        ctx.aid = meta.aid || ctx.aid;
        ctx.cid = meta.cid || ctx.cid;
        state.videoCtxByBvid.set(key, ctx);
      }
      return { key, ctx, meta };
    }

    async function ensureWbiKeys() {
      if (Date.now() - state.wbiKeys.updatedAt < 3600 * 1000) return;
      try {
        const resp = await pageWindow.fetch("https://api.bilibili.com/x/web-interface/nav", {
          credentials: "include",
        });
        const json = await resp.json();
        const wbiImg = (json.data && json.data.wbi_img) || {};
        if (wbiImg.img_url && wbiImg.sub_url) {
          state.wbiKeys.imgKey = wbiImg.img_url.split("/").pop().split(".")[0];
          state.wbiKeys.subKey = wbiImg.sub_url.split("/").pop().split(".")[0];
          state.wbiKeys.updatedAt = Date.now();
        }
      } catch (_) {}
    }

    function signWbiParams(params) {
      const rawKey = state.wbiKeys.imgKey + state.wbiKeys.subKey;
      const mixin = MIXIN_KEY_ENC_TAB.map((idx) => rawKey[idx] || "").join("").slice(0, 32);
      const signed = { ...params, wts: Math.floor(Date.now() / 1000) };
      const keys = Object.keys(signed).sort();
      const query = keys
        .map((k) => {
          const val = String(signed[k]).replace(/[!'()*]/g, "");
          return `${encodeURIComponent(k)}=${encodeURIComponent(val)}`;
        })
        .join("&");
      const wRid = md5Hex(query + mixin);
      return `${query}&w_rid=${wRid}`;
    }

    async function triggerLazySubtitleReview(bvidKey, aid, cid) {
      if (!engine.loaded || !aid || !cid) return;
      if (state.subtitleFetching.has(bvidKey) || state.subtitleFetched.has(bvidKey)) return;
      state.subtitleFetching.add(bvidKey);

      try {
        await ensureWbiKeys();
        const qs = signWbiParams({ aid, cid });
        const playerResp = await pageWindow.fetch(
          `https://api.bilibili.com/x/player/wbi/v2?${qs}`,
          { credentials: "include" }
        );
        const playerJson = await playerResp.json();
        const subList =
          (playerJson &&
            playerJson.data &&
            playerJson.data.subtitle &&
            playerJson.data.subtitle.subtitles) ||
          [];
        if (subList.length === 0) {
          state.subtitleFetched.add(bvidKey);
          return;
        }
        const chosen =
          subList.find((x) => (x.lan || "").toLowerCase().includes("zh")) || subList[0];
        let subUrl = chosen.subtitle_url || "";
        if (!subUrl) {
          state.subtitleFetched.add(bvidKey);
          return;
        }
        if (subUrl.startsWith("//")) subUrl = "https:" + subUrl;

        const subResp = await pageWindow.fetch(subUrl);
        const subJson = await subResp.json();
        const lines = (subJson.body || [])
          .map((item) => (item.content || "").trim())
          .filter(Boolean);
        const subtitleText = lines.join("。");
        if (!subtitleText) {
          state.subtitleFetched.add(bvidKey);
          return;
        }

        const meta = getCurrentVideoMeta();
        const newCtx = engine.encodeVideoContext(meta, subtitleText);
        newCtx.aid = aid;
        newCtx.cid = cid;
        state.videoCtxByBvid.set(bvidKey, newCtx);
        state.subtitleFetched.add(bvidKey);

        // Re-score queued gray comments for this video using Stage-2
        const qSet = state.grayQueueByBvid.get(bvidKey);
        if (qSet && qSet.size > 0) {
          for (const rpid of qSet) {
            const c = state.commentMetaMap.get(rpid);
            if (c) {
              const sb = engine.scoreComment(c, newCtx);
              state.scoreMap.set(rpid, sb);
            }
          }
          qSet.clear();
          refreshAllCommentsUI();
        }
      } catch (err) {
        console.warn("[BiliWhaleFilter] Lazy subtitle fetch failed:", err);
      } finally {
        state.subtitleFetching.delete(bvidKey);
      }
    }

    function getOrCreateWindowPool(videoKey) {
      let wp = state.windowPoolByVideo.get(videoKey);
      if (!wp) {
        wp = {
          sortMode: "",
          orderedRpids: [],
          rpidSet: new Set(),
          dirtyWindows: new Set(),
        };
        state.windowPoolByVideo.set(videoKey, wp);
      }
      return wp;
    }

    function scoreOneComment(c, isTopLevel = null) {
      if (!engine.rulesLoaded && !engine.loaded) return null;
      const vInfo = engine.loaded ? ensureVideoContext() : null;
      const ctx = vInfo ? vInfo.ctx : null;
      const sb = engine.scoreComment(c, ctx);
      if (!sb) return null;
      if (isTopLevel === false && sb.canPass2) {
        sb.pass2Reason = "楼中楼（仅初筛）";
      }
      state.scoreMap.set(c.rpid, sb);

      if (sb.needsSubtitleReview && vInfo && vInfo.meta.aid && vInfo.meta.cid) {
        let qSet = state.grayQueueByBvid.get(vInfo.key);
        if (!qSet) {
          qSet = new Set();
          state.grayQueueByBvid.set(vInfo.key, qSet);
        }
        qSet.add(c.rpid);
        triggerLazySubtitleReview(vInfo.key, vInfo.meta.aid, vInfo.meta.cid);
      }
      return sb;
    }

    function runPass2ForVideo(videoKey, forceAll = false) {
      const key = videoKey || state.currentVideoKey;
      if (!key) return;
      const wp = state.windowPoolByVideo.get(key);
      if (!wp || wp.orderedRpids.length === 0) return;
      if (!engine.loaded || !engine.p1) return;

      const winK = (engine.p2 && engine.p2.windowK) || 30;
      const totalWins = Math.ceil(wp.orderedRpids.length / winK);
      const targetWins = forceAll
        ? Array.from({ length: totalWins }, (_, i) => i)
        : Array.from(wp.dirtyWindows.values());
      wp.dirtyWindows.clear();
      if (targetWins.length === 0) return;

      let changed = false;
      for (const wIdx of targetWins) {
        const start = wIdx * winK;
        const end = Math.min(wp.orderedRpids.length, start + winK);
        if (start >= end) continue;
        const rpids = wp.orderedRpids.slice(start, end);
        const windowItems = [];
        for (const rpid of rpids) {
          const sb = state.scoreMap.get(rpid);
          if (sb) windowItems.push(sb);
        }
        if (windowItems.length === 0) continue;

        const updates = engine.scorePass2Window(windowItems);
        for (const u of updates) {
          const cur = state.scoreMap.get(u.rpid);
          if (!cur || !cur.canPass2) continue;
          cur.p2 = u.p2;
          cur.prob = u.prob;
          cur.pass2Applied = u.pass2Applied;
          cur.pass2Reason = u.pass2Reason;
          cur.isAi = u.isAi;
          cur.isStrictAi = u.isStrictAi;
          cur.uMaxWcBand = u.uMaxWcBand;
          cur.rBandSimXP1 = u.rBandSimXP1;
          cur.gLikeSupBand = u.gLikeSupBand;
          cur.windowTotal = u.windowTotal;
          cur.windowValidLong = u.windowValidLong;
          if (u.pass2Applied && cur.source === "v1_pass1") {
            cur.source = "v1_pass2_copage";
          } else if (!u.pass2Applied && cur.source === "v1_pass2_copage") {
            cur.source = "v1_pass1";
          }
          changed = true;
        }
      }

      if (changed) {
        refreshAllCommentsUI();
      }
    }

    function schedulePass2WindowRescore(videoKey) {
      if (state.pass2Timer) {
        clearTimeout(state.pass2Timer);
      }
      state.pass2Timer = setTimeout(() => {
        state.pass2Timer = null;
        runPass2ForVideo(videoKey, false);
      }, PASS2_DEBOUNCE_MS);
    }

    function reScoreAllKnownComments() {
      if (!engine.rulesLoaded && !engine.loaded) return;
      const wp = state.currentVideoKey ? state.windowPoolByVideo.get(state.currentVideoKey) : null;
      for (const c of state.commentMetaMap.values()) {
        const isTop =
          typeof c.isTopLevel === "boolean"
            ? c.isTopLevel
            : wp
            ? wp.rpidSet.has(c.rpid)
            : null;
        scoreOneComment(c, isTop);
      }
      if (engine.loaded && state.currentVideoKey) {
        runPass2ForVideo(state.currentVideoKey, true);
      }
    }

    function extractVideoRouteKey(urlStr) {
      try {
        const u = new URL(urlStr || location.href, location.origin);
        const bv = /\/video\/(BV[0-9A-Za-z]+)/i.exec(u.pathname);
        if (bv) return bv[1];
        const bg = /\/bangumi\/play\/((?:ep|ss)\d+)/i.exec(u.pathname);
        if (bg) return bg[1];
        const av = /\/video\/(av\d+)/i.exec(u.pathname);
        if (av) return av[1];
        return u.pathname;
      } catch (_) {
        return String(urlStr || "");
      }
    }

    function checkSpaNavigation() {
      if (typeof location === "undefined") return;
      const curUrl = location.href;
      const nextKey = extractVideoRouteKey(curUrl);
      if (!state.currentVideoKey) {
        state.currentVideoKey = nextKey;
        state.lastUrl = curUrl;
        return;
      }
      if (nextKey !== state.currentVideoKey) {
        if (state.pass2Timer) {
          clearTimeout(state.pass2Timer);
          state.pass2Timer = null;
        }
        state.currentVideoKey = nextKey;
        state.currentVideoAid = 0;
        state.lastUrl = curUrl;
        state.commentMetaMap.clear();
        state.scoreMap.clear();
        state.activeViewRpids.clear();
        state.textLookupMap.clear();
        state.expandedRpids.clear();
        state.videoCtxByBvid.clear();
        state.windowPoolByVideo.clear();
        state.grayQueueByBvid.clear();
        state.pageStats = { scanned: 0, suspected: 0, collapsed: 0 };
        refreshAllCommentsUI();
      } else if (curUrl !== state.lastUrl) {
        state.lastUrl = curUrl;
      }
    }

    function ingestSingleReplyObj(item, fallbackBvid = "", fallbackAid = 0, isTopLevel = false) {
      checkSpaNavigation();
      if (!item || !item.rpid) return null;
      const itemAid = Number(item.oid || fallbackAid || 0);
      if (itemAid > 0 && !state.currentVideoAid) {
        state.currentVideoAid = itemAid;
      }
      const vMeta = getCurrentVideoMeta();
      const bvid = fallbackBvid || vMeta.bvid;
      const member = item.member || {};
      const content = item.content || {};
      const rpid = Number(item.rpid);
      const prevRec = state.commentMetaMap.get(rpid);
      const resolvedIsTop = Boolean(isTopLevel || (prevRec && prevRec.isTopLevel));
      const rec = {
        rpid,
        bvid,
        aid: Number(itemAid || vMeta.aid || 0),
        mid: Number(member.mid || item.mid || 0),
        uname: String(member.uname || ""),
        userLevel: Number((member.level_info && member.level_info.current_level) || 0),
        likeCount: Number(item.like || 0),
        ctime: Number(item.ctime || 0),
        rawContent: String(content.message || ""),
        isTopLevel: resolvedIsTop,
      };
      state.commentMetaMap.set(rpid, rec);
      state.activeViewRpids.add(rpid);
      const fpKey = `${rec.uname}::${rec.rawContent.slice(0, 48).replace(/\s+/g, "")}`;
      state.textLookupMap.set(fpKey, rpid);

      if (engine.rulesLoaded || engine.loaded) {
        scoreOneComment(rec, resolvedIsTop);
      }

      if (resolvedIsTop) {
        const videoKey = state.currentVideoKey || bvid || `aid_${rec.aid}`;
        const wp = getOrCreateWindowPool(videoKey);
        const winK = (engine.p2 && engine.p2.windowK) || 30;
        if (!wp.rpidSet.has(rpid)) {
          const seqIdx = wp.orderedRpids.length;
          wp.rpidSet.add(rpid);
          wp.orderedRpids.push(rpid);
          wp.dirtyWindows.add(Math.floor(seqIdx / winK));
        } else {
          const existingIdx = wp.orderedRpids.indexOf(rpid);
          if (existingIdx !== -1) {
            wp.dirtyWindows.add(Math.floor(existingIdx / winK));
          }
        }
      }

      // Preview sub-replies inside a main reply are scored via Pass-1 only (never mixed into K=30 main window)
      if (Array.isArray(item.replies) && item.replies.length > 0) {
        ingestReplyList(item.replies, bvid, rec.aid, false);
      }
      return rec;
    }

    function ingestReplyList(replies, fallbackBvid = "", fallbackAid = 0, isTopLevel = false) {
      if (!Array.isArray(replies)) return;
      for (const item of replies) {
        ingestSingleReplyObj(item, fallbackBvid, fallbackAid, isTopLevel);
      }
    }

    function isMainReplyApiUrl(urlStr) {
      if (!urlStr) return false;
      return urlStr.includes("/x/v2/reply/wbi/main") || urlStr.includes("/x/v2/reply/main");
    }

    function isReplyApiUrl(urlStr) {
      if (!urlStr) return false;
      return (
        isMainReplyApiUrl(urlStr) ||
        urlStr.includes("/x/v2/reply/wbi/reply") ||
        urlStr.includes("/x/v2/reply/reply") ||
        urlStr.includes("/x/v2/reply/dialog/cursor") ||
        urlStr.includes("/x/v2/reply/detail")
      );
    }

    function handleInterceptedApiPayload(urlStr, jsonData) {
      if (!jsonData || jsonData.code !== 0 || !jsonData.data) return;
      checkSpaNavigation();
      const d = jsonData.data;
      const vMeta = getCurrentVideoMeta();
      const isMain = isMainReplyApiUrl(urlStr);

      if (isMain) {
        const videoKey = state.currentVideoKey || vMeta.bvid || `aid_${vMeta.aid}`;
        const origin = typeof location !== "undefined" ? location.origin : "https://www.bilibili.com";
        const { mode, isFirstPage, hasReplies } = parseMainReplyRequestMeta(urlStr, d, origin);
        const wp = getOrCreateWindowPool(videoKey);
        const switchedSort = Boolean(wp.sortMode && wp.sortMode !== mode);
        // Only reset on a genuine page-1 reload that carries replies (never wipe on empty `is_end: true` tails)
        const reloadedPage1 = Boolean(isFirstPage && hasReplies && wp.orderedRpids.length > 0);
        if (switchedSort || reloadedPage1) {
          const prevRpids = wp.orderedRpids;
          wp.orderedRpids = [];
          wp.rpidSet.clear();
          wp.dirtyWindows.clear();
          if (switchedSort) {
            state.activeViewRpids.clear();
          }
          for (const oldRpid of prevRpids) {
            const oldMeta = state.commentMetaMap.get(oldRpid);
            if (oldMeta && (engine.rulesLoaded || engine.loaded)) {
              scoreOneComment(oldMeta, true);
            }
          }
        }
        wp.sortMode = mode;

        if (d.top && d.top.upper) ingestReplyList([d.top.upper], vMeta.bvid, vMeta.aid, true);
        if (Array.isArray(d.top_replies)) ingestReplyList(d.top_replies, vMeta.bvid, vMeta.aid, true);
        if (Array.isArray(d.replies)) ingestReplyList(d.replies, vMeta.bvid, vMeta.aid, true);
        if (hasReplies) {
          schedulePass2WindowRescore(videoKey);
        }
      } else {
        if (Array.isArray(d.replies)) ingestReplyList(d.replies, vMeta.bvid, vMeta.aid, false);
        if (d.root) ingestReplyList([d.root], vMeta.bvid, vMeta.aid, false);
      }
      setTimeout(refreshAllCommentsUI, 60);
    }

    function installNetworkHooks() {
      const origFetch = pageWindow.fetch;
      if (typeof origFetch === "function") {
        pageWindow.fetch = function (...args) {
          const reqUrl = typeof args[0] === "string" ? args[0] : (args[0] && args[0].url) || "";
          const p = origFetch.apply(this, args);
          if (isReplyApiUrl(reqUrl)) {
            p.then((resp) => {
              try {
                resp
                  .clone()
                  .json()
                  .then((data) => handleInterceptedApiPayload(reqUrl, data))
                  .catch(() => {});
              } catch (_) {}
            }).catch(() => {});
          }
          return p;
        };
      }

      const XHR = pageWindow.XMLHttpRequest;
      if (XHR && XHR.prototype) {
        const origOpen = XHR.prototype.open;
        const origSend = XHR.prototype.send;
        XHR.prototype.open = function (method, url, ...rest) {
          this.__biliWhaleUrl = typeof url === "string" ? url : "";
          return origOpen.call(this, method, url, ...rest);
        };
        XHR.prototype.send = function (...args) {
          const urlStr = this.__biliWhaleUrl || "";
          if (isReplyApiUrl(urlStr)) {
            this.addEventListener("load", () => {
              try {
                const data = JSON.parse(this.responseText);
                handleInterceptedApiPayload(urlStr, data);
              } catch (_) {}
            });
          }
          return origSend.apply(this, args);
        };
      }
    }

    // ============================================================================
    // 7. Shadow DOM Piercing & Tiered Comment UI Rendering
    // ============================================================================
    const SHADOW_STYLE_CSS = `
      .bwf-badge {
        display: inline-flex;
        align-items: center;
        gap: 4px;
        margin-left: 6px;
        padding: 1px 8px;
        border-radius: 8px;
        font-size: 11px;
        font-weight: 600;
        line-height: 18px;
        letter-spacing: 0.1px;
        vertical-align: middle;
        cursor: help;
        user-select: none;
        font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
      }
      .bwf-badge-confirmed {
        background: #ffdad6;
        color: #93000a;
        border: 1px solid rgba(186, 26, 26, 0.25);
      }
      .bwf-badge-strict {
        background: #ffdad6;
        color: #ba1a1a;
        border: 1px solid rgba(186, 26, 26, 0.22);
      }
      .bwf-badge-suspected {
        background: #ffefd5;
        color: #8a4b00;
        border: 1px solid rgba(180, 83, 9, 0.22);
      }
      .bwf-badge-human {
        background: #d1f5e5;
        color: #005138;
        border: 1px solid rgba(5, 150, 105, 0.22);
      }
      .bwf-badge-debug-human {
        background: rgba(114, 120, 126, 0.14);
        color: #41484d;
        border: 1px solid rgba(114, 120, 126, 0.26);
        font-weight: 500;
      }
      .bwf-collapse-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        padding: 7px 12px;
        margin: 6px 0;
        border-radius: 12px;
        background: #fff3f1;
        border: 1px solid rgba(186, 26, 26, 0.18);
        color: #7a1c17;
        font-size: 12px;
        font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
      }
      .bwf-collapse-bar.bwf-collapse-bar-expanded {
        background: #eff3f7;
        border-color: rgba(114, 120, 126, 0.24);
        color: #41484d;
      }
      .bwf-collapse-btn, .bwf-fb-btn {
        background: transparent;
        border: 1px solid rgba(114, 120, 126, 0.38);
        border-radius: 999px;
        padding: 2px 10px;
        font-size: 11px;
        font-weight: 500;
        color: #41484d;
        cursor: pointer;
        margin-left: 4px;
        transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
      }
      .bwf-collapse-btn:hover, .bwf-fb-btn:hover {
        background: rgba(0, 100, 148, 0.08);
        border-color: #006494;
        color: #006494;
      }
      .bwf-fb-btn.active-ai {
        background: #ffdad6;
        border-color: #ba1a1a;
        color: #93000a;
      }
      .bwf-fb-btn.active-human {
        background: #d1f5e5;
        border-color: #059669;
        color: #005138;
      }
      .bwf-badge-confirmed.bwf-dark, .bwf-badge-strict.bwf-dark {
        background: rgba(147, 0, 10, 0.55);
        color: #ffdad6;
        border-color: rgba(255, 180, 171, 0.35);
      }
      .bwf-badge-suspected.bwf-dark {
        background: rgba(138, 75, 0, 0.45);
        color: #ffdea8;
        border-color: rgba(255, 184, 108, 0.32);
      }
      .bwf-badge-human.bwf-dark {
        background: rgba(0, 81, 56, 0.5);
        color: #a6f2d1;
        border-color: rgba(108, 224, 179, 0.3);
      }
      .bwf-badge-debug-human.bwf-dark {
        background: rgba(140, 145, 152, 0.2);
        color: #c1c7ce;
        border-color: rgba(140, 145, 152, 0.32);
      }
      .bwf-collapse-bar.bwf-dark {
        background: rgba(147, 0, 10, 0.24);
        border-color: rgba(255, 180, 171, 0.26);
        color: #ffdad6;
      }
      .bwf-collapse-bar.bwf-collapse-bar-expanded.bwf-dark {
        background: rgba(65, 72, 77, 0.34);
        border-color: rgba(193, 199, 206, 0.24);
        color: #c1c7ce;
      }
      .bwf-collapse-bar.bwf-dark .bwf-collapse-btn,
      .bwf-fb-wrap.bwf-dark .bwf-fb-btn {
        border-color: rgba(193, 199, 206, 0.35);
        color: #c1c7ce;
      }
      .bwf-collapse-bar.bwf-dark .bwf-collapse-btn:hover,
      .bwf-fb-wrap.bwf-dark .bwf-fb-btn:hover {
        background: rgba(142, 205, 255, 0.14);
        border-color: #8ecdff;
        color: #8ecdff;
      }
      .bwf-fb-wrap.bwf-dark .bwf-fb-btn.active-ai {
        background: rgba(147, 0, 10, 0.6);
        border-color: #ffb4ab;
        color: #ffdad6;
      }
      .bwf-fb-wrap.bwf-dark .bwf-fb-btn.active-human {
        background: rgba(0, 81, 56, 0.6);
        border-color: #77d9b0;
        color: #a6f2d1;
      }
      .bwf-hidden-content {
        display: none !important;
      }
    `;

    function injectStyleIntoRoot(root) {
      if (!root || root.querySelector("style[data-bwf-style='1']")) return;
      const st = document.createElement("style");
      st.setAttribute("data-bwf-style", "1");
      st.textContent = SHADOW_STYLE_CSS;
      root.appendChild(st);
    }

    function deepQueryText(root, selectors) {
      if (!root) return "";
      for (const sel of selectors) {
        const node = root.querySelector(sel);
        if (node) {
          const inner = node.shadowRoot ? (node.shadowRoot.textContent || "") : (node.textContent || "");
          const trimmed = inner.trim();
          if (trimmed) return trimmed;
        }
      }
      return "";
    }

    function resolveRpidFromElement(el) {
      if (!el) return null;
      const dataObj = el.__data || el.data || el._data;
      if (dataObj && dataObj.rpid) {
        const rpid = Number(dataObj.rpid);
        if (!state.commentMetaMap.has(rpid) || (engine.loaded && !state.scoreMap.has(rpid))) {
          const isTopEl =
            Boolean(el.tagName && el.tagName.toLowerCase() === "bili-comment-renderer") ||
            Boolean(el.classList && el.classList.contains("reply-item"));
          ingestSingleReplyObj(dataObj, "", 0, isTopEl);
          if (isTopEl) {
            schedulePass2WindowRescore(state.currentVideoKey);
          }
        }
        return rpid;
      }
      const attr = el.getAttribute && (el.getAttribute("data-rpid") || el.getAttribute("rpid"));
      if (attr && /^\d+$/.test(attr)) return Number(attr);

      const root = el.shadowRoot || el;
      const userInfoEl = root.querySelector("bili-comment-user-info");
      const userInfoSr = userInfoEl && userInfoEl.shadowRoot ? userInfoEl.shadowRoot : null;
      const uname =
        deepQueryText(userInfoSr || root, ["#user-name a", "#user-name", ".user-name", ".sub-user-name"]) ||
        deepQueryText(root, ["#user-name a", "#user-name", ".user-name", ".sub-user-name"]);

      const richEl = root.querySelector("bili-rich-text");
      let text = "";
      if (richEl && richEl.shadowRoot) {
        text = deepQueryText(richEl.shadowRoot, ["#contents", "p", "div"]);
      }
      if (!text) {
        text = deepQueryText(root, ["#content", ".reply-content", ".sub-reply-content", "bili-rich-text"]);
      }
      if (uname && text) {
        const key = `${uname}::${text.slice(0, 48).replace(/\s+/g, "")}`;
        if (state.textLookupMap.has(key)) return state.textLookupMap.get(key);
      }
      return null;
    }

    async function handleUserFeedback(rpid, label) {
      const comment = state.commentMetaMap.get(rpid);
      if (!comment) return;
      const existing = engine.manualOverrides.get(rpid);
      if (existing && existing.label === label) {
        engine.removeManualSample(rpid);
        await idb.delete("local_pool_store", rpid);
      } else {
        const vInfo = ensureVideoContext();
        const rec = engine.addManualSample(comment, label, vInfo ? vInfo.ctx : null);
        await idb.put("local_pool_store", rec);
      }
      reScoreAllKnownComments();
      refreshAllCommentsUI();
    }

    function renderCommentElement(el) {
      const rpid = resolveRpidFromElement(el);
      if (!rpid) return;
      const root = el.shadowRoot || el;
      injectStyleIntoRoot(root);

      const sb = state.scoreMap.get(rpid);
      const userInfoEl = root.querySelector("bili-comment-user-info");
      const userInfoSr = userInfoEl && userInfoEl.shadowRoot ? userInfoEl.shadowRoot : null;
      const badgeHostRoot = userInfoSr && userInfoSr.querySelector("#info") ? userInfoSr : root;
      if (badgeHostRoot !== root) injectStyleIntoRoot(badgeHostRoot);

      const headerEl =
        (userInfoSr && userInfoSr.querySelector("#info")) ||
        root.querySelector("#header, .user-info, .sub-user-info, #user-name");

      let bodyEl = root.querySelector("#main > #content, #content, .reply-content, .sub-reply-content");
      if (bodyEl && bodyEl.querySelector("bili-comment-user-info, bili-comment-action-buttons-renderer")) {
        bodyEl = root.querySelector("bili-rich-text") || bodyEl;
      }
      if (!bodyEl) {
        bodyEl = root.querySelector("bili-rich-text");
      }

      const actionBtnsEl = root.querySelector("bili-comment-action-buttons-renderer");
      let footerEl = root.querySelector("#footer, .reply-info, .sub-reply-info");
      if (!footerEl && actionBtnsEl && actionBtnsEl.parentElement) {
        footerEl = actionBtnsEl.parentElement;
      }

      const autoShouldCollapse =
        Boolean(sb) &&
        ((state.visualMode === "tiered" && sb.isStrictAi) ||
          (state.visualMode === "hide_all" && sb.isAi));
      const isCollapsed = autoShouldCollapse && !state.expandedRpids.has(rpid);
      const isDark = detectDarkTheme();

      // 1. Render Feedback Buttons ONLY in Debug Mode AND when comment is NOT collapsed
      if (footerEl) {
        let fbWrap = root.querySelector(".bwf-fb-wrap");
        if (!state.debugMode || isCollapsed) {
          if (fbWrap) fbWrap.remove();
        } else {
          if (!fbWrap) {
            fbWrap = document.createElement("span");
            fbWrap.className = "bwf-fb-wrap";
            const btnAi = document.createElement("button");
            btnAi.type = "button";
            btnAi.className = "bwf-fb-btn bwf-btn-ai";
            btnAi.textContent = "标为 AI";
            btnAi.addEventListener("click", (e) => {
              e.preventDefault();
              e.stopPropagation();
              handleUserFeedback(fbWrap._bwfRpid, 1);
            });
            const btnHuman = document.createElement("button");
            btnHuman.type = "button";
            btnHuman.className = "bwf-fb-btn bwf-btn-human";
            btnHuman.textContent = "标为真人";
            btnHuman.addEventListener("click", (e) => {
              e.preventDefault();
              e.stopPropagation();
              handleUserFeedback(fbWrap._bwfRpid, 0);
            });
            fbWrap.appendChild(btnAi);
            fbWrap.appendChild(btnHuman);
            footerEl.appendChild(fbWrap);
          }
          fbWrap._bwfRpid = rpid;
          fbWrap.classList.toggle("bwf-dark", isDark);
          const manual = engine.manualOverrides.get(rpid);
          const btnAi = fbWrap.querySelector(".bwf-btn-ai");
          const btnHuman = fbWrap.querySelector(".bwf-btn-human");
          if (btnAi) {
            const activeAi = Boolean(manual && manual.label === 1);
            btnAi.classList.toggle("active-ai", activeAi);
            btnAi.title = activeAi ? "再次点击撤销标记" : "手动标为 AI（可再次点击撤销）";
          }
          if (btnHuman) {
            const activeHuman = Boolean(manual && manual.label === 0);
            btnHuman.classList.toggle("active-human", activeHuman);
            btnHuman.title = activeHuman ? "再次点击撤销标记" : "手动标为真人（可再次点击撤销）";
          }
        }
      }

      if (!sb) return;

      // 2. Render Badge next to Username (details only when debugMode=true)
      if (headerEl) {
        let badge = badgeHostRoot.querySelector(".bwf-badge");
        const showDebugHuman = state.debugMode && !sb.isAi && sb.manualLabel !== 0;
        if (sb.isAi || sb.manualLabel === 0 || showDebugHuman) {
          if (!badge) {
            badge = document.createElement("span");
            badge.className = "bwf-badge";
            headerEl.appendChild(badge);
          }
          const pct = (sb.prob * 100).toFixed(1);
          if (sb.manualLabel === 0) {
            badge.className = "bwf-badge bwf-badge-human";
            badge.textContent = "已标为真人";
          } else if (sb.source === "manual_override" && sb.manualLabel === 1) {
            badge.className = "bwf-badge bwf-badge-confirmed";
            badge.textContent = "确认 AI";
          } else if (sb.source && sb.source.startsWith("anchor_")) {
            badge.className = "bwf-badge bwf-badge-confirmed";
            badge.textContent = "确认 AI";
          } else if (sb.isStrictAi) {
            badge.className = "bwf-badge bwf-badge-strict";
            badge.textContent = state.debugMode ? `大概率 AI (${pct}%)` : "大概率 AI";
          } else if (sb.isAi) {
            badge.className = "bwf-badge bwf-badge-suspected";
            badge.textContent = state.debugMode ? `可能 AI (${pct}%)` : "可能 AI";
          } else {
            badge.className = "bwf-badge bwf-badge-debug-human";
            badge.textContent = `人类 (${pct}%)`;
          }
          badge.classList.toggle("bwf-dark", isDark);
          const p1Pct = ((sb.p1 !== undefined ? sb.p1 : sb.prob) * 100).toFixed(1);
          const p2Text = sb.pass2Applied && sb.p2 !== null && sb.p2 !== undefined
            ? `${(sb.p2 * 100).toFixed(1)}%（同页改写相似度 ${Number(sb.uMaxWcBand || 0).toFixed(3)}，窗口 ${sb.windowValidLong}/${sb.windowTotal}）`
            : `未触发（${sb.pass2Reason || "-"}）`;
          badge.title = state.debugMode
            ? [
                `来源: ${sb.source}${sb.matchedRule ? " | 规则: " + sb.matchedRule : ""}`,
                `模型档位: ${engine.edgeTier === "compact_1k" ? "轻量版" : "标准版"} | 分词: ${engine.jiebaReady ? "jieba-wasm" : "内置词表回退"}`,
                `初筛得分: ${p1Pct}% | 命中特征词: ${sb.ngramHits || 0}（得分 ${sb.ngramScore || 0}）`,
                `同页聚合复判: ${p2Text}`,
                `修辞特征: ${sb.sRhetoric} | 标点规范度: ${sb.sPunct} | 有效字数: ${sb.effLen || 0}`,
                `标题相关度: ${sb.sMeta}` +
                  (sb.hasSubtitle ? ` | 字幕相关度: ${sb.sSubGlobal}` : ""),
              ].join("\n")
            : "";
        } else if (badge) {
          badge.remove();
        }
      }

      // 3. Persistent Bidirectional Tiered Collapse / Expand Bar (never recreated on refresh)
      if (bodyEl) {
        let bar = root.querySelector(".bwf-collapse-bar");
        if (autoShouldCollapse) {
          if (!bar) {
            bar = document.createElement("div");
            bar.className = "bwf-collapse-bar";
            const txt = document.createElement("span");
            txt.className = "bwf-collapse-text";
            const btnWrap = document.createElement("span");
            btnWrap.className = "bwf-collapse-actions";
            const toggleBtn = document.createElement("button");
            toggleBtn.type = "button";
            toggleBtn.className = "bwf-collapse-btn bwf-toggle-collapse";
            toggleBtn.addEventListener("click", (e) => {
              e.preventDefault();
              e.stopPropagation();
              const targetRpid = bar._bwfRpid;
              if (state.expandedRpids.has(targetRpid)) {
                state.expandedRpids.delete(targetRpid);
              } else {
                state.expandedRpids.add(targetRpid);
              }
              renderCommentElement(el);
              recomputePageStats();
              refreshPanelUI();
            });
            btnWrap.appendChild(toggleBtn);
            bar.appendChild(txt);
            bar.appendChild(btnWrap);
            bodyEl.parentNode.insertBefore(bar, bodyEl);
          }
          bar._bwfRpid = rpid;
          bar.classList.toggle("bwf-dark", isDark);

          const txt = bar.querySelector(".bwf-collapse-text");
          const toggleBtn = bar.querySelector(".bwf-toggle-collapse");
          const pct = (sb.prob * 100).toFixed(1);
          const p1Short = ((sb.p1 !== undefined ? sb.p1 : sb.prob) * 100).toFixed(1);
          const detailSuffix = state.debugMode
            ? sb.source.startsWith("anchor_")
              ? ` · 规则命中: ${sb.source}`
              : sb.pass2Applied
              ? ` · 复判 ${pct}%（初筛 ${p1Short}%，同页改写 ${Number(sb.uMaxWcBand || 0).toFixed(2)}）`
              : ` · 初筛 ${p1Short}%`
            : "";

          if (isCollapsed) {
            bodyEl.classList.add("bwf-hidden-content");
            bar.classList.remove("bwf-collapse-bar-expanded");
            const nextTxt = `已折叠 AI 评论${detailSuffix}`;
            if (txt && txt.textContent !== nextTxt) txt.textContent = nextTxt;
            if (toggleBtn && toggleBtn.textContent !== "展开") toggleBtn.textContent = "展开";
          } else {
            bodyEl.classList.remove("bwf-hidden-content");
            bar.classList.add("bwf-collapse-bar-expanded");
            const nextTxt = `已展开 AI 评论${detailSuffix}`;
            if (txt && txt.textContent !== nextTxt) txt.textContent = nextTxt;
            if (toggleBtn && toggleBtn.textContent !== "收起") toggleBtn.textContent = "收起";
          }
        } else {
          bodyEl.classList.remove("bwf-hidden-content");
          if (bar) bar.remove();
        }
      }
    }

    const observedShadowRoots = new WeakSet();
    let domRefreshTimer = null;
    function scheduleDomRefresh() {
      if (domRefreshTimer) return;
      domRefreshTimer = setTimeout(() => {
        domRefreshTimer = null;
        refreshAllCommentsUI();
      }, 120);
    }

    const sharedShadowObserver =
      typeof MutationObserver !== "undefined"
        ? new MutationObserver(() => {
            scheduleDomRefresh();
          })
        : null;

    function observeShadowRoot(sr) {
      if (!sr || !sharedShadowObserver || observedShadowRoots.has(sr)) return;
      observedShadowRoots.add(sr);
      try {
        sharedShadowObserver.observe(sr, { childList: true, subtree: true });
      } catch (_) {}
    }

    function walkCommentRenderers(node, out) {
      if (!node) return;
      if (node.tagName) {
        const tag = node.tagName.toLowerCase();
        if (
          tag === "bili-comment-renderer" ||
          tag === "bili-comment-reply-renderer" ||
          (node.classList &&
            (node.classList.contains("reply-item") || node.classList.contains("sub-reply-item")))
        ) {
          out.push(node);
        }
      }
      if (node.shadowRoot) {
        observeShadowRoot(node.shadowRoot);
        for (const ch of node.shadowRoot.children) walkCommentRenderers(ch, out);
      }
      if (node.children) {
        for (const ch of node.children) walkCommentRenderers(ch, out);
      }
    }

    function recomputePageStats() {
      let scanned = 0;
      let suspected = 0;
      let collapsed = 0;
      const iterRpids =
        state.activeViewRpids.size > 0
          ? state.activeViewRpids.values()
          : state.scoreMap.keys();
      for (const rpid of iterRpids) {
        const sb = state.scoreMap.get(rpid);
        if (!sb) continue;
        scanned += 1;
        if (sb.isAi) suspected += 1;
        const shouldCollapse =
          (state.visualMode === "tiered" && sb.isStrictAi) ||
          (state.visualMode === "hide_all" && sb.isAi);
        if (shouldCollapse && !state.expandedRpids.has(sb.rpid)) {
          collapsed += 1;
        }
      }
      state.pageStats = { scanned, suspected, collapsed };
    }

    function refreshAllCommentsUI() {
      const container = document.querySelector("bili-comments, #comment, .bili-comment");
      if (container) {
        const targets = [];
        walkCommentRenderers(container, targets);
        for (const el of targets) renderCommentElement(el);
      }
      recomputePageStats();
      refreshPanelUI();
    }

    // ============================================================================
    // 8. Floating Control Panel & JSON/CSV Feedback Exporter
    // ============================================================================
    function triggerDownload(filename, content, mimeType) {
      const blob = new Blob([content], { type: mimeType });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }

    async function exportFeedback(format) {
      const allEntries = await idb.getAll("local_pool_store");
      const cleanItems = engine.exportManualRecords(allEntries);
      if (cleanItems.length === 0) {
        alert("暂无手动标记的评论。");
        return;
      }

      const stamp = new Date().toISOString().slice(0, 10);
      if (format === "json") {
        triggerDownload(
          `bili_whale_feedback_${stamp}.json`,
          JSON.stringify(cleanItems, null, 2),
          "application/json;charset=utf-8"
        );
      } else {
        const cols = [
          "rpid",
          "bvid",
          "aid",
          "mid",
          "uname",
          "user_level",
          "like_count",
          "label",
          "label_source",
          "raw_content",
          "clean_content",
          "masked_content",
        ];
        const esc = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
        const lines = [cols.join(",")];
        for (const row of cleanItems) {
          lines.push(cols.map((c) => esc(row[c])).join(","));
        }
        triggerDownload(
          `bili_whale_feedback_${stamp}.csv`,
          "\uFEFF" + lines.join("\n"),
          "text/csv;charset=utf-8"
        );
      }
    }

    let panelHost = null;
    let panelDragState = {
      movedWhileOpen: false,
      savedFabPosBeforeOpen: null,
      anchorRight: true,
      anchorBottom: true,
    };

    function detectDarkTheme() {
      try {
        const html = document.documentElement;
        const body = document.body;
        const commentHost = document.querySelector("bili-comments, #commentapp, #comment");
        const readAttrs = (el) => {
          if (!el || typeof el.getAttribute !== "function") return {};
          return {
            "data-darkreader-scheme": el.getAttribute("data-darkreader-scheme") || "",
            "data-dark": el.getAttribute("data-dark") || "",
            "data-theme": el.getAttribute("data-theme") || "",
            "data-color-scheme": el.getAttribute("data-color-scheme") || "",
          };
        };
        const getBg = (el) =>
          el && typeof getComputedStyle === "function" ? getComputedStyle(el).backgroundColor || "" : "";
        return detectDarkThemeFromEnv({
          htmlClasses: html && html.classList ? Array.from(html.classList) : [],
          htmlAttrs: readAttrs(html),
          bodyClasses: body && body.classList ? Array.from(body.classList) : [],
          bodyAttrs: readAttrs(body),
          commentBgColor: getBg(commentHost),
          bodyBgColor: getBg(body),
          htmlBgColor: getBg(html),
        });
      } catch (_) {
        return false;
      }
    }

    function applyThresholdsToAllScoresAndRefresh() {
      for (const sb of state.scoreMap.values()) {
        engine.applyThresholdsToScoreBreakdown(sb);
      }
      refreshAllCommentsUI();
    }

    function getDisplayThresholdsPct() {
      const th = engine.getEffectiveThresholds(Boolean(state.pass2Enabled && engine.p2 && engine.p2.enabled));
      return {
        optPct: Math.max(
          5,
          Math.min(99, Math.round(Number(th.tau_opt || DEFAULT_EDGE_THRESHOLDS.tau_opt) * 100))
        ),
        strictPct: Math.max(
          5,
          Math.min(99, Math.round(Number(th.tau_strict || DEFAULT_EDGE_THRESHOLDS.tau_strict) * 100))
        ),
        isCustom: Boolean(state.customThresholds),
      };
    }

    function getViewportSize() {
      const vw =
        (document.documentElement && document.documentElement.clientWidth) ||
        window.innerWidth ||
        1280;
      const vh =
        (document.documentElement && document.documentElement.clientHeight) ||
        window.innerHeight ||
        720;
      return { vw, vh };
    }

    function clampWidgetPosition(widgetEl, desiredX, desiredY, lockedW = 0, lockedH = 0) {
      const { vw, vh } = getViewportSize();
      const pad = 12;
      const rect = widgetEl.getBoundingClientRect();
      const measuredW = Math.max(rect.width || 0, widgetEl.offsetWidth || 0);
      const measuredH = Math.max(rect.height || 0, widgetEl.offsetHeight || 0);
      const w = lockedW > 0 ? lockedW : measuredW || (state.panelOpen ? 368 : 118);
      const h = lockedH > 0 ? lockedH : measuredH || (state.panelOpen ? 540 : 48);
      const maxX = Math.max(pad, vw - w - pad);
      const maxY = Math.max(pad, vh - h - pad);
      const x = Math.max(pad, Math.min(maxX, Math.round(desiredX)));
      const y = Math.max(pad, Math.min(maxY, Math.round(desiredY)));
      widgetEl.style.left = `${x}px`;
      widgetEl.style.top = `${y}px`;
      return { x, y, w, h, vw, vh };
    }

    function positionWidgetForCurrentState(widgetEl) {
      if (!widgetEl) return;
      const { vw, vh } = getViewportSize();
      if (!state.widgetPos) {
        const defaultW = state.panelOpen ? 368 : 118;
        const defaultH = state.panelOpen ? 540 : 48;
        state.widgetPos = {
          x: Math.max(12, vw - defaultW - 24),
          y: Math.max(12, vh - defaultH - 84),
        };
      }
      const clamped = clampWidgetPosition(widgetEl, state.widgetPos.x, state.widgetPos.y);
      state.widgetPos = { x: clamped.x, y: clamped.y };
    }

    function setPanelOpen(nextOpen) {
      const sr = panelHost && panelHost.shadowRoot;
      const widgetEl = sr && sr.querySelector("#bwf-widget");
      if (!widgetEl) {
        state.panelOpen = Boolean(nextOpen);
        return;
      }
      const { vw, vh } = getViewportSize();
      const prevRect = widgetEl.getBoundingClientRect();

      if (nextOpen && !state.panelOpen) {
        panelDragState.savedFabPosBeforeOpen = { x: prevRect.left, y: prevRect.top };
        panelDragState.movedWhileOpen = false;
        panelDragState.anchorRight = prevRect.left + prevRect.width / 2 > vw / 2;
        panelDragState.anchorBottom = prevRect.top + prevRect.height / 2 > vh / 2;
        state.panelOpen = true;
        widgetEl.classList.add("is-open");
        refreshPanelUI();
        const newRect = widgetEl.getBoundingClientRect();
        const targetX = panelDragState.anchorRight ? prevRect.right - newRect.width : prevRect.left;
        const targetY = panelDragState.anchorBottom ? prevRect.bottom - newRect.height : prevRect.top;
        const clamped = clampWidgetPosition(widgetEl, targetX, targetY);
        state.widgetPos = { x: clamped.x, y: clamped.y };
      } else if (!nextOpen && state.panelOpen) {
        state.panelOpen = false;
        widgetEl.classList.remove("is-open");
        refreshPanelUI();
        const fabRect = widgetEl.getBoundingClientRect();
        let targetX;
        let targetY;
        if (!panelDragState.movedWhileOpen && panelDragState.savedFabPosBeforeOpen) {
          targetX = panelDragState.savedFabPosBeforeOpen.x;
          targetY = panelDragState.savedFabPosBeforeOpen.y;
        } else {
          targetX = panelDragState.anchorRight ? prevRect.right - fabRect.width : prevRect.left;
          targetY = panelDragState.anchorBottom ? prevRect.bottom - fabRect.height : prevRect.top;
        }
        const clamped = clampWidgetPosition(widgetEl, targetX, targetY);
        state.widgetPos = { x: clamped.x, y: clamped.y };
        saveSetting("widgetPos", state.widgetPos);
      } else {
        refreshPanelUI();
      }
    }

    function refreshPanelUI() {
      if (!panelHost || !panelHost.shadowRoot) return;
      const sr = panelHost.shadowRoot;
      const widgetEl = sr.querySelector("#bwf-widget");
      if (!widgetEl) return;

      widgetEl.setAttribute("data-theme", detectDarkTheme() ? "dark" : "light");
      widgetEl.classList.toggle("is-open", Boolean(state.panelOpen));

      const st = state.pageStats || { scanned: 0, suspected: 0, collapsed: 0 };
      const fabCountEl = sr.querySelector("#bwf-fab-count");
      if (fabCountEl) {
        if (st.suspected > 0) {
          fabCountEl.textContent = String(st.suspected);
          fabCountEl.style.display = "inline-flex";
        } else {
          fabCountEl.style.display = "none";
        }
      }

      // 1. Minimal Status Pill (state + version only)
      const statusPill = sr.querySelector("#bwf-status-pill");
      if (statusPill) {
        const ver = (engine.meta && engine.meta.version) || "";
        const verSuffix = ver ? ` · ${ver}` : "";
        if (state.syncingAssets) {
          statusPill.className = "md-status-pill is-syncing";
          statusPill.textContent = `同步中${verSuffix}`;
        } else if (engine.loaded) {
          statusPill.className = "md-status-pill is-ready";
          statusPill.textContent = `已就绪${verSuffix}`;
        } else if (state.assets.classifier.status === "加载失败" || state.assets.model.status === "加载失败") {
          statusPill.className = "md-status-pill is-warn";
          statusPill.textContent = "内置规则";
        } else {
          statusPill.className = "md-status-pill is-syncing";
          statusPill.textContent = "加载中...";
        }
      }

      // 2. Minimal Model & Manual Annotation Overview
      const summaryEl = sr.querySelector("#bwf-model-summary");
      if (summaryEl) {
        const loadedText = engine.loaded
          ? "模型已加载"
          : engine.rulesLoaded
          ? "规则已启用（模型加载中）"
          : "初始化中";
        summaryEl.innerHTML =
          `<span class="md-dot ${engine.loaded ? "is-ready" : ""}"></span>` +
          `<span>${loadedText}</span>` +
          `<span class="md-sep">·</span>` +
          `<span>手动标注 <b>${engine.manualOverrides.size}</b> 条</span>`;
      }

      // 3. Page Stats
      const statScanned = sr.querySelector("#bwf-stat-scanned");
      const statSuspected = sr.querySelector("#bwf-stat-suspected");
      const statCollapsed = sr.querySelector("#bwf-stat-collapsed");
      if (statScanned) statScanned.textContent = String(st.scanned);
      if (statSuspected) statSuspected.textContent = String(st.suspected);
      if (statCollapsed) statCollapsed.textContent = String(st.collapsed);

      // 4. Component Diagnostics (tucked inside advanced/data-source details only)
      const diagEl = sr.querySelector("#bwf-asset-diag");
      if (diagEl) {
        const rowItem = (a, label) => {
          const cls = a.ready ? "is-ok" : "is-warn";
          const det = a.detail ? ` (${a.detail})` : "";
          return `<div class="md-diag-row"><span>${label}</span><span class="md-diag-val ${cls}">${a.status}${det}</span></div>`;
        };
        diagEl.innerHTML =
          rowItem(state.assets.rules, "规则") +
          rowItem(state.assets.jieba, "分词") +
          rowItem(state.assets.model, "词向量") +
          rowItem(state.assets.classifier, "分类模型");
      }

      // 5. Adjustable Threshold Sliders
      const thInfo = getDisplayThresholdsPct();
      const optSlider = sr.querySelector("#bwf-th-opt");
      const strictSlider = sr.querySelector("#bwf-th-strict");
      const optValEl = sr.querySelector("#bwf-th-opt-val");
      const strictValEl = sr.querySelector("#bwf-th-strict-val");
      const thModeBadge = sr.querySelector("#bwf-th-mode-badge");
      const thResetBtn = sr.querySelector("#bwf-th-reset-btn");
      if (optSlider) {
        optSlider.value = String(thInfo.optPct);
        optSlider.style.setProperty("--md-slider-pct", `${((thInfo.optPct - 5) / 94) * 100}%`);
      }
      if (strictSlider) {
        strictSlider.value = String(thInfo.strictPct);
        strictSlider.style.setProperty("--md-slider-pct", `${((thInfo.strictPct - 5) / 94) * 100}%`);
      }
      if (optValEl) optValEl.textContent = `${thInfo.optPct}%`;
      if (strictValEl) strictValEl.textContent = `${thInfo.strictPct}%`;
      if (thModeBadge) {
        thModeBadge.textContent = thInfo.isCustom ? "自定义" : "模型默认";
        thModeBadge.classList.toggle("is-custom", thInfo.isCustom);
      }
      if (thResetBtn) {
        thResetBtn.disabled = !thInfo.isCustom;
      }

      // 6. Segmented Controls & MD3 Switches
      for (const btn of sr.querySelectorAll("[data-bwf-tier]")) {
        const active = btn.getAttribute("data-bwf-tier") === state.edgeTier;
        btn.classList.toggle("is-active", active);
        btn.setAttribute("aria-pressed", active ? "true" : "false");
      }
      for (const btn of sr.querySelectorAll("[data-bwf-visual]")) {
        const active = btn.getAttribute("data-bwf-visual") === state.visualMode;
        btn.classList.toggle("is-active", active);
        btn.setAttribute("aria-pressed", active ? "true" : "false");
      }
      const visualHint = sr.querySelector("#bwf-visual-hint");
      if (visualHint) {
        visualHint.textContent =
          state.visualMode === "tiered"
            ? "大概率与确认 AI 自动折叠，可能 AI 仅打标"
            : state.visualMode === "badge_only"
            ? "所有识别出的 AI 评论均仅打标不折叠"
            : "可能、大概率与确认 AI 全部自动折叠";
      }

      const p2Chk = sr.querySelector("#bwf-pass2-enabled");
      if (p2Chk) p2Chk.checked = Boolean(state.pass2Enabled);
      const dbgChk = sr.querySelector("#bwf-debug-mode");
      if (dbgChk) dbgChk.checked = Boolean(state.debugMode);

      const rulesInp = sr.querySelector("#bwf-src-rules");
      if (rulesInp && document.activeElement !== rulesInp) rulesInp.value = state.rulesUrl;
      const modelInp = sr.querySelector("#bwf-src-model");
      if (modelInp && document.activeElement !== modelInp) modelInp.value = state.modelRepo;
      const dsInp = sr.querySelector("#bwf-src-dataset");
      if (dsInp && document.activeElement !== dsInp) dsInp.value = state.datasetRepo;
      const wasmInp = sr.querySelector("#bwf-src-wasm");
      if (wasmInp && document.activeElement !== wasmInp) wasmInp.value = state.jiebaWasmUrl;

      positionWidgetForCurrentState(widgetEl);
    }

    function mountControlPanel() {
      if (panelHost || !document.body) return;
      panelHost = document.createElement("div");
      panelHost.id = "bili-whale-filter-host";
      const sr = panelHost.attachShadow({ mode: "open" });
      sr.innerHTML = `
        <style>
          :host {
            all: initial;
          }
          .bwf-widget {
            --md-primary: #006494;
            --md-on-primary: #ffffff;
            --md-primary-container: #cbe6ff;
            --md-on-primary-container: #001e30;
            --md-secondary-container: #d3e5f5;
            --md-on-secondary-container: #0c1d29;
            --md-surface: #f7f9fc;
            --md-surface-container-low: #f1f4f9;
            --md-surface-container: #ebf0f6;
            --md-surface-container-high: #e4ebf2;
            --md-surface-container-highest: #dce4ed;
            --md-on-surface: #181c20;
            --md-on-surface-variant: #41484d;
            --md-outline: #72787e;
            --md-outline-variant: #c1c7ce;
            --md-error: #ba1a1a;
            --md-error-container: #ffdad6;
            --md-on-error-container: #410002;
            --md-ok: #006c4c;
            --md-ok-container: #c8f5e0;
            --md-warn: #8a4b00;
            --md-warn-container: #ffefd5;
            --md-elev-3: 0 4px 12px rgba(15, 23, 42, 0.14), 0 1px 3px rgba(15, 23, 42, 0.12);
            --md-elev-card: 0 12px 32px rgba(15, 23, 42, 0.18), 0 2px 6px rgba(15, 23, 42, 0.10);

            position: fixed;
            z-index: 99999;
            font-family: "Roboto", system-ui, -apple-system, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
            color: var(--md-on-surface);
            box-sizing: border-box;
            user-select: none;
            transition: border-radius 220ms cubic-bezier(0.2, 0, 0, 1),
                        box-shadow 220ms cubic-bezier(0.2, 0, 0, 1);
          }
          .bwf-widget[data-theme="dark"] {
            --md-primary: #8ecdff;
            --md-on-primary: #00344f;
            --md-primary-container: #004b70;
            --md-on-primary-container: #cbe6ff;
            --md-secondary-container: #384956;
            --md-on-secondary-container: #d3e5f5;
            --md-surface: #111418;
            --md-surface-container-low: #181c20;
            --md-surface-container: #1d2126;
            --md-surface-container-high: #262b30;
            --md-surface-container-highest: #31363c;
            --md-on-surface: #e0e2e8;
            --md-on-surface-variant: #c1c7ce;
            --md-outline: #8b9198;
            --md-outline-variant: #41484d;
            --md-error: #ffb4ab;
            --md-error-container: #93000a;
            --md-on-error-container: #ffdad6;
            --md-ok: #77d9b0;
            --md-ok-container: #005138;
            --md-warn: #ffba69;
            --md-warn-container: #633400;
            --md-elev-3: 0 4px 16px rgba(0, 0, 0, 0.45), 0 1px 4px rgba(0, 0, 0, 0.35);
            --md-elev-card: 0 14px 36px rgba(0, 0, 0, 0.56), 0 2px 8px rgba(0, 0, 0, 0.36);
          }
          .bwf-widget * {
            box-sizing: border-box;
          }
          .bwf-widget.is-dragging {
            transition: none !important;
          }
          .bwf-widget:not(.is-open) {
            width: max-content;
          }

          /* Collapsed Extended FAB Face */
          .bwf-fab-face {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            width: max-content;
            flex-shrink: 0;
            white-space: nowrap;
            height: 46px;
            padding: 0 16px 0 14px;
            border: 1px solid rgba(0, 100, 148, 0.14);
            border-radius: 16px;
            background: var(--md-primary-container);
            color: var(--md-on-primary-container);
            font-size: 13px;
            font-weight: 600;
            letter-spacing: 0.15px;
            cursor: grab;
            touch-action: none;
            box-shadow: var(--md-elev-3);
            transition: filter 150ms ease, transform 150ms ease, box-shadow 150ms ease;
          }
          .bwf-fab-face > span {
            white-space: nowrap;
            flex-shrink: 0;
          }
          .bwf-fab-face:hover {
            filter: brightness(0.97);
            box-shadow: 0 6px 16px rgba(15, 23, 42, 0.2);
          }
          .bwf-widget.is-dragging .bwf-fab-face {
            cursor: grabbing;
          }
          .bwf-fab-icon {
            width: 18px;
            height: 18px;
            flex-shrink: 0;
          }
          .bwf-fab-count {
            display: none;
            align-items: center;
            justify-content: center;
            min-width: 20px;
            height: 20px;
            padding: 0 6px;
            border-radius: 999px;
            background: var(--md-primary);
            color: var(--md-on-primary);
            font-size: 11px;
            font-weight: 700;
            line-height: 1;
          }
          .bwf-widget.is-open .bwf-fab-face {
            display: none;
          }

          /* Expanded Unified MD3 Surface Card */
          .bwf-panel-face {
            display: none;
            flex-direction: column;
            width: 368px;
            max-width: calc(100vw - 24px);
            max-height: min(680px, calc(100vh - 24px));
            border-radius: 28px;
            background: var(--md-surface);
            border: 1px solid var(--md-outline-variant);
            box-shadow: var(--md-elev-card);
            overflow: hidden;
          }
          .bwf-widget.is-open .bwf-panel-face {
            display: flex;
            animation: bwf-morph-in 180ms cubic-bezier(0.2, 0, 0, 1);
          }
          @keyframes bwf-morph-in {
            from { opacity: 0.65; transform: scale(0.94); }
            to { opacity: 1; transform: scale(1); }
          }

          /* Draggable Top Header */
          .bwf-card-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            padding: 14px 14px 12px 18px;
            background: var(--md-surface);
            border-bottom: 1px solid var(--md-outline-variant);
            cursor: grab;
            touch-action: none;
            flex-shrink: 0;
          }
          .bwf-widget.is-dragging .bwf-card-header {
            cursor: grabbing;
          }
          .bwf-header-left {
            display: flex;
            align-items: center;
            gap: 8px;
            min-width: 0;
          }
          .bwf-grip {
            width: 14px;
            height: 14px;
            color: var(--md-outline);
            flex-shrink: 0;
          }
          .bwf-app-title {
            font-size: 15px;
            font-weight: 600;
            color: var(--md-on-surface);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
          }
          .bwf-header-right {
            display: flex;
            align-items: center;
            gap: 6px;
            flex-shrink: 0;
          }
          .md-status-pill {
            display: inline-flex;
            align-items: center;
            height: 24px;
            padding: 0 10px;
            border-radius: 999px;
            font-size: 11px;
            font-weight: 600;
            white-space: nowrap;
          }
          .md-status-pill.is-ready {
            background: var(--md-ok-container);
            color: var(--md-ok);
          }
          .md-status-pill.is-syncing {
            background: var(--md-secondary-container);
            color: var(--md-on-secondary-container);
          }
          .md-status-pill.is-warn {
            background: var(--md-warn-container);
            color: var(--md-warn);
          }
          .md-icon-btn {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 32px;
            height: 32px;
            border-radius: 999px;
            border: none;
            background: transparent;
            color: var(--md-on-surface-variant);
            cursor: pointer;
            transition: background-color 140ms ease, color 140ms ease;
          }
          .md-icon-btn:hover {
            background: var(--md-surface-container-highest);
            color: var(--md-on-surface);
          }

          /* Scrollable Body */
          .bwf-card-body {
            padding: 12px 14px 16px;
            overflow-y: auto;
            display: flex;
            flex-direction: column;
            gap: 10px;
          }
          .bwf-card-body::-webkit-scrollbar {
            width: 6px;
          }
          .bwf-card-body::-webkit-scrollbar-thumb {
            background: var(--md-outline-variant);
            border-radius: 999px;
          }

          /* MD3 Section Card */
          .md-card {
            background: var(--md-surface-container-low);
            border-radius: 16px;
            padding: 12px 14px;
            display: flex;
            flex-direction: column;
            gap: 10px;
          }
          .md-section-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
          }
          .md-section-title {
            font-size: 12px;
            font-weight: 600;
            letter-spacing: 0.3px;
            color: var(--md-on-surface-variant);
          }

          /* Overview & Stats */
          .md-summary-line {
            display: flex;
            align-items: center;
            gap: 6px;
            font-size: 12px;
            color: var(--md-on-surface-variant);
          }
          .md-dot {
            width: 8px;
            height: 8px;
            border-radius: 999px;
            background: var(--md-outline);
            flex-shrink: 0;
          }
          .md-dot.is-ready {
            background: var(--md-ok);
          }
          .md-sep {
            opacity: 0.5;
          }
          .md-stats-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 8px;
          }
          .md-stat-tile {
            background: var(--md-surface-container);
            border-radius: 12px;
            padding: 8px 10px;
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 2px;
          }
          .md-stat-num {
            font-size: 16px;
            font-weight: 700;
            color: var(--md-on-surface);
            line-height: 1.2;
          }
          .md-stat-label {
            font-size: 11px;
            color: var(--md-on-surface-variant);
          }

          /* MD3 Sliders */
          .md-th-badge {
            display: inline-flex;
            align-items: center;
            height: 20px;
            padding: 0 8px;
            border-radius: 999px;
            font-size: 11px;
            font-weight: 500;
            background: var(--md-surface-container-highest);
            color: var(--md-on-surface-variant);
          }
          .md-th-badge.is-custom {
            background: var(--md-primary-container);
            color: var(--md-on-primary-container);
          }
          .md-slider-group {
            display: flex;
            flex-direction: column;
            gap: 4px;
          }
          .md-slider-label-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-size: 12px;
            color: var(--md-on-surface);
          }
          .md-slider-val {
            font-weight: 700;
            font-variant-numeric: tabular-nums;
            color: var(--md-primary);
            min-width: 36px;
            text-align: right;
          }
          .md-slider {
            -webkit-appearance: none;
            appearance: none;
            width: 100%;
            height: 6px;
            border-radius: 999px;
            background: linear-gradient(
              to right,
              var(--md-primary) 0%,
              var(--md-primary) var(--md-slider-pct, 75%),
              var(--md-surface-container-highest) var(--md-slider-pct, 75%),
              var(--md-surface-container-highest) 100%
            );
            outline: none;
            cursor: pointer;
            margin: 6px 0 2px;
          }
          .md-slider::-webkit-slider-thumb {
            -webkit-appearance: none;
            appearance: none;
            width: 18px;
            height: 18px;
            border-radius: 999px;
            background: var(--md-primary);
            border: 2px solid var(--md-surface);
            box-shadow: 0 1px 4px rgba(0, 0, 0, 0.25);
            transition: transform 120ms ease, box-shadow 120ms ease;
          }
          .md-slider::-webkit-slider-thumb:hover {
            transform: scale(1.12);
            box-shadow: 0 0 0 6px rgba(0, 100, 148, 0.14);
          }
          .md-slider::-moz-range-thumb {
            width: 18px;
            height: 18px;
            border-radius: 999px;
            background: var(--md-primary);
            border: 2px solid var(--md-surface);
            box-shadow: 0 1px 4px rgba(0, 0, 0, 0.25);
          }

          /* MD3 Segmented Button */
          .md-segmented {
            display: flex;
            width: 100%;
            border-radius: 999px;
            border: 1px solid var(--md-outline-variant);
            overflow: hidden;
            background: var(--md-surface);
          }
          .md-seg-btn {
            flex: 1;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: 4px;
            height: 34px;
            padding: 0 8px;
            border: none;
            border-right: 1px solid var(--md-outline-variant);
            background: transparent;
            color: var(--md-on-surface-variant);
            font-size: 12px;
            font-weight: 500;
            cursor: pointer;
            transition: background-color 140ms ease, color 140ms ease;
          }
          .md-seg-btn:last-child {
            border-right: none;
          }
          .md-seg-btn:hover:not(.is-active) {
            background: var(--md-surface-container);
          }
          .md-seg-btn.is-active {
            background: var(--md-secondary-container);
            color: var(--md-on-secondary-container);
            font-weight: 600;
          }
          .md-helper-text {
            font-size: 11px;
            color: var(--md-on-surface-variant);
            line-height: 1.45;
          }

          /* MD3 Switch Row */
          .md-switch-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            padding: 2px 0;
            cursor: pointer;
          }
          .md-switch-text {
            display: flex;
            flex-direction: column;
            gap: 2px;
            min-width: 0;
          }
          .md-switch-title {
            font-size: 13px;
            font-weight: 500;
            color: var(--md-on-surface);
          }
          .md-switch-sub {
            font-size: 11px;
            color: var(--md-on-surface-variant);
          }
          .md-switch {
            position: relative;
            width: 46px;
            height: 26px;
            flex-shrink: 0;
          }
          .md-switch input {
            position: absolute;
            inset: 0;
            width: 100%;
            height: 100%;
            margin: 0;
            opacity: 0;
            cursor: pointer;
            z-index: 2;
          }
          .md-switch input:focus-visible + .md-switch-track {
            outline: 2px solid var(--md-primary);
            outline-offset: 2px;
          }
          .md-switch-track {
            position: absolute;
            inset: 0;
            border-radius: 999px;
            background: var(--md-surface-container-highest);
            border: 2px solid var(--md-outline);
            transition: background-color 160ms ease, border-color 160ms ease;
          }
          .md-switch-track::after {
            content: "";
            position: absolute;
            top: 50%;
            left: 4px;
            width: 14px;
            height: 14px;
            border-radius: 999px;
            background: var(--md-outline);
            transform: translateY(-50%);
            transition: left 160ms cubic-bezier(0.2, 0, 0, 1), width 160ms ease, height 160ms ease, background-color 160ms ease;
          }
          .md-switch input:checked + .md-switch-track {
            background: var(--md-primary);
            border-color: var(--md-primary);
          }
          .md-switch input:checked + .md-switch-track::after {
            left: 22px;
            width: 18px;
            height: 18px;
            background: var(--md-on-primary);
          }

          /* MD3 Buttons */
          .md-btn-row {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            align-items: center;
          }
          .md-btn {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            height: 32px;
            padding: 0 14px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 500;
            cursor: pointer;
            border: 1px solid transparent;
            transition: background-color 140ms ease, filter 140ms ease, opacity 140ms ease;
          }
          .md-btn:disabled {
            opacity: 0.42;
            cursor: not-allowed;
          }
          .md-btn-filled {
            background: var(--md-primary);
            color: var(--md-on-primary);
          }
          .md-btn-filled:hover:not(:disabled) {
            filter: brightness(1.06);
          }
          .md-btn-tonal {
            background: var(--md-secondary-container);
            color: var(--md-on-secondary-container);
          }
          .md-btn-tonal:hover:not(:disabled) {
            filter: brightness(0.96);
          }
          .md-btn-outlined {
            background: transparent;
            border-color: var(--md-outline-variant);
            color: var(--md-on-surface);
          }
          .md-btn-outlined:hover:not(:disabled) {
            background: var(--md-surface-container-high);
          }
          .md-btn-text {
            height: 26px;
            padding: 0 10px;
            background: transparent;
            color: var(--md-primary);
          }
          .md-btn-text:hover:not(:disabled) {
            background: var(--md-surface-container-high);
          }
          .md-btn-danger {
            background: transparent;
            border-color: var(--md-outline-variant);
            color: var(--md-error);
          }
          .md-btn-danger:hover:not(:disabled) {
            background: var(--md-error-container);
            color: var(--md-on-error-container);
            border-color: transparent;
          }

          /* Advanced Expander & Inputs */
          .md-details {
            border-top: 1px solid var(--md-outline-variant);
            padding-top: 8px;
          }
          .md-details summary {
            cursor: pointer;
            font-size: 12px;
            font-weight: 500;
            color: var(--md-on-surface-variant);
            list-style: none;
            display: flex;
            align-items: center;
            justify-content: space-between;
          }
          .md-details summary::-webkit-details-marker {
            display: none;
          }
          .md-details summary::after {
            content: "▾";
            font-size: 12px;
            transition: transform 150ms ease;
          }
          .md-details[open] summary::after {
            transform: rotate(180deg);
          }
          .md-details-body {
            margin-top: 10px;
            display: flex;
            flex-direction: column;
            gap: 8px;
          }
          .md-diag-box {
            background: var(--md-surface-container);
            border-radius: 12px;
            padding: 8px 10px;
            display: flex;
            flex-direction: column;
            gap: 4px;
            font-size: 11px;
          }
          .md-diag-row {
            display: flex;
            justify-content: space-between;
            gap: 8px;
            color: var(--md-on-surface-variant);
          }
          .md-diag-val {
            font-weight: 600;
            text-align: right;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
            max-width: 230px;
          }
          .md-diag-val.is-ok {
            color: var(--md-ok);
          }
          .md-diag-val.is-warn {
            color: var(--md-warn);
          }
          .md-input {
            width: 100%;
            height: 34px;
            padding: 0 12px;
            border-radius: 10px;
            border: 1px solid var(--md-outline-variant);
            background: var(--md-surface);
            color: var(--md-on-surface);
            font-size: 12px;
            outline: none;
            user-select: text;
          }
          .md-input:focus {
            border-color: var(--md-primary);
            box-shadow: 0 0 0 2px rgba(0, 100, 148, 0.16);
          }
          .md-divider {
            height: 1px;
            background: var(--md-outline-variant);
            opacity: 0.65;
          }
        </style>
        <div class="bwf-widget" id="bwf-widget" data-theme="light">
          <button type="button" class="bwf-fab-face" id="bwf-toggle" title="点击展开设置，按住可拖动到屏幕任意位置">
            <svg class="bwf-fab-icon" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
              <path d="M12 2L4 5v6.09c0 5.05 3.41 9.76 8 10.91 4.59-1.15 8-5.86 8-10.91V5l-8-3zm-1 14.5l-3.5-3.5 1.41-1.41L11 13.67l4.59-4.59L17 10.5 11 16.5z"/>
            </svg>
            <span>过滤设置</span>
            <span class="bwf-fab-count" id="bwf-fab-count">0</span>
          </button>

          <div class="bwf-panel-face" id="bwf-panel" role="dialog" aria-label="Bilibili Whale Filter 设置">
            <div class="bwf-card-header" id="bwf-drag-header" title="按住标题栏可拖动面板">
              <div class="bwf-header-left">
                <svg class="bwf-grip" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                  <path d="M9 5a1.5 1.5 0 1 1 0 3 1.5 1.5 0 0 1 0-3zm6 0a1.5 1.5 0 1 1 0 3 1.5 1.5 0 0 1 0-3zM9 10.5a1.5 1.5 0 1 1 0 3 1.5 1.5 0 0 1 0-3zm6 0a1.5 1.5 0 1 1 0 3 1.5 1.5 0 0 1 0-3zM9 16a1.5 1.5 0 1 1 0 3 1.5 1.5 0 0 1 0-3zm6 0a1.5 1.5 0 1 1 0 3 1.5 1.5 0 0 1 0-3z"/>
                </svg>
                <span class="bwf-app-title">Whale Filter</span>
              </div>
              <div class="bwf-header-right">
                <span class="md-status-pill is-syncing" id="bwf-status-pill">加载中...</span>
                <button type="button" class="md-icon-btn" id="bwf-close" title="收起为悬浮按钮" aria-label="收起">
                  <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                    <path d="M19 6.41L17.59 5 12 10.59 6.41 5 5 6.41 10.59 12 5 17.59 6.41 19 12 13.41 17.59 19 19 17.59 13.41 12z"/>
                  </svg>
                </button>
              </div>
            </div>

            <div class="bwf-card-body">
              <div class="md-card">
                <div class="md-summary-line" id="bwf-model-summary">
                  <span class="md-dot"></span><span>初始化中 · 手动标注 <b>0</b> 条</span>
                </div>
                <div class="md-stats-grid">
                  <div class="md-stat-tile">
                    <span class="md-stat-num" id="bwf-stat-scanned">0</span>
                    <span class="md-stat-label">已扫描</span>
                  </div>
                  <div class="md-stat-tile">
                    <span class="md-stat-num" id="bwf-stat-suspected">0</span>
                    <span class="md-stat-label">检出 AI</span>
                  </div>
                  <div class="md-stat-tile">
                    <span class="md-stat-num" id="bwf-stat-collapsed">0</span>
                    <span class="md-stat-label">已折叠</span>
                  </div>
                </div>
              </div>

              <div class="md-card">
                <div class="md-section-head">
                  <div style="display:flex;align-items:center;gap:6px">
                    <span class="md-section-title">判定阈值</span>
                    <span class="md-th-badge" id="bwf-th-mode-badge">模型默认</span>
                  </div>
                  <button type="button" class="md-btn md-btn-text" id="bwf-th-reset-btn" disabled>恢复默认</button>
                </div>
                <div class="md-slider-group">
                  <div class="md-slider-label-row">
                    <span>可能 AI 阈值</span>
                    <span class="md-slider-val" id="bwf-th-opt-val">75%</span>
                  </div>
                  <input type="range" class="md-slider" id="bwf-th-opt" min="5" max="99" step="1" value="75" />
                </div>
                <div class="md-slider-group">
                  <div class="md-slider-label-row">
                    <span>大概率 AI 阈值</span>
                    <span class="md-slider-val" id="bwf-th-strict-val">90%</span>
                  </div>
                  <input type="range" class="md-slider" id="bwf-th-strict" min="5" max="99" step="1" value="90" />
                </div>
              </div>

              <div class="md-card">
                <span class="md-section-title">显示方式</span>
                <div class="md-segmented" role="group" aria-label="评论显示方式">
                  <button type="button" class="md-seg-btn is-active" data-bwf-visual="tiered">分级处理</button>
                  <button type="button" class="md-seg-btn" data-bwf-visual="badge_only">仅打标</button>
                  <button type="button" class="md-seg-btn" data-bwf-visual="hide_all">全部折叠</button>
                </div>
                <div class="md-helper-text" id="bwf-visual-hint">大概率与确认 AI 自动折叠，可能 AI 仅打标</div>

                <div class="md-divider"></div>

                <span class="md-section-title">模型档位</span>
                <div class="md-segmented" role="group" aria-label="模型档位">
                  <button type="button" class="md-seg-btn is-active" data-bwf-tier="standard">标准版</button>
                  <button type="button" class="md-seg-btn" data-bwf-tier="compact_1k">轻量版</button>
                </div>

                <div class="md-divider"></div>

                <label class="md-switch-row">
                  <span class="md-switch-text">
                    <span class="md-switch-title">同页相似评论聚合复判</span>
                    <span class="md-switch-sub">结合同页上下文降低误判</span>
                  </span>
                  <span class="md-switch">
                    <input type="checkbox" id="bwf-pass2-enabled" />
                    <span class="md-switch-track"></span>
                  </span>
                </label>

                <label class="md-switch-row">
                  <span class="md-switch-text">
                    <span class="md-switch-title">调试模式</span>
                    <span class="md-switch-sub">显示得分明细与手动标注按钮</span>
                  </span>
                  <span class="md-switch">
                    <input type="checkbox" id="bwf-debug-mode" />
                    <span class="md-switch-track"></span>
                  </span>
                </label>
              </div>

              <div class="md-card">
                <span class="md-section-title">数据与标注</span>
                <div class="md-btn-row">
                  <button type="button" class="md-btn md-btn-filled" id="bwf-sync-btn">检查更新</button>
                  <button type="button" class="md-btn md-btn-tonal" id="bwf-exp-json">导出 JSON</button>
                  <button type="button" class="md-btn md-btn-tonal" id="bwf-exp-csv">导出 CSV</button>
                  <button type="button" class="md-btn md-btn-danger" id="bwf-clear-pool">清空标注</button>
                </div>
                <details class="md-details" id="bwf-adv-details">
                  <summary>数据源配置、本地导入与组件状态</summary>
                  <div class="md-details-body">
                    <div class="md-diag-box" id="bwf-asset-diag"></div>
                    <input class="md-input" id="bwf-src-rules" placeholder="自定义规则 URL（留空使用默认源）" />
                    <input class="md-input" id="bwf-src-model" placeholder="词向量模型 HF Repo (${DEFAULT_BASE_MODEL_REPO})" />
                    <input class="md-input" id="bwf-src-dataset" placeholder="分类模型 HF Dataset Repo (${DEFAULT_DATASET_REPO})" />
                    <input class="md-input" id="bwf-src-wasm" placeholder="自定义 jieba-wasm URL（留空使用默认源）" />
                    <div class="md-btn-row">
                      <button type="button" class="md-btn md-btn-tonal" id="bwf-save-src-btn">保存并同步</button>
                      <button type="button" class="md-btn md-btn-outlined" id="bwf-reset-src-btn">恢复默认</button>
                      <input type="file" id="bwf-file-input" accept=".json,.safetensors,.wasm" multiple style="display:none" />
                      <button type="button" class="md-btn md-btn-outlined" id="bwf-import-btn">本地导入</button>
                      <button type="button" class="md-btn md-btn-danger" id="bwf-clear-cache-btn">清除缓存</button>
                    </div>
                  </div>
                </details>
              </div>
            </div>
          </div>
        </div>
      `;

      const widgetEl = sr.querySelector("#bwf-widget");
      const fabBtn = sr.querySelector("#bwf-toggle");
      const headerEl = sr.querySelector("#bwf-drag-header");
      const closeBtn = sr.querySelector("#bwf-close");

      function attachFreeDrag(handleEl, { ignoreSelector = "" } = {}) {
        let dragging = false;
        let moved = false;
        let suppressNextClick = false;
        let suppressTimer = null;
        let startX = 0;
        let startY = 0;
        let originLeft = 0;
        let originTop = 0;
        let dragW = 0;
        let dragH = 0;

        handleEl.addEventListener("pointerdown", (e) => {
          if (e.button !== 0) return;
          if (ignoreSelector && e.target && e.target.closest && e.target.closest(ignoreSelector)) {
            return;
          }
          dragging = true;
          moved = false;
          startX = e.clientX;
          startY = e.clientY;
          const rect = widgetEl.getBoundingClientRect();
          originLeft = rect.left;
          originTop = rect.top;
          dragW = Math.max(rect.width || 0, widgetEl.offsetWidth || 0);
          dragH = Math.max(rect.height || 0, widgetEl.offsetHeight || 0);
          widgetEl.classList.add("is-dragging");
          if (typeof handleEl.setPointerCapture === "function") {
            try {
              handleEl.setPointerCapture(e.pointerId);
            } catch (_) {}
          }
        });

        handleEl.addEventListener("pointermove", (e) => {
          if (!dragging) return;
          const dx = e.clientX - startX;
          const dy = e.clientY - startY;
          if (!moved && (Math.abs(dx) > 5 || Math.abs(dy) > 5)) {
            moved = true;
          }
          if (moved) {
            const clamped = clampWidgetPosition(
              widgetEl,
              originLeft + dx,
              originTop + dy,
              dragW,
              dragH
            );
            state.widgetPos = { x: clamped.x, y: clamped.y };
            if (state.panelOpen) {
              panelDragState.movedWhileOpen = true;
              panelDragState.anchorRight = clamped.x + clamped.w / 2 > clamped.vw / 2;
              panelDragState.anchorBottom = clamped.y + clamped.h / 2 > clamped.vh / 2;
            }
          }
        });

        const finishDrag = () => {
          if (!dragging) return;
          dragging = false;
          widgetEl.classList.remove("is-dragging");
          if (moved) {
            suppressNextClick = true;
            if (suppressTimer) clearTimeout(suppressTimer);
            suppressTimer = setTimeout(() => {
              suppressNextClick = false;
              suppressTimer = null;
            }, 80);
            saveSetting("widgetPos", state.widgetPos);
          }
        };
        handleEl.addEventListener("pointerup", finishDrag);
        handleEl.addEventListener("pointercancel", finishDrag);
        handleEl.addEventListener(
          "click",
          (e) => {
            if (suppressNextClick) {
              suppressNextClick = false;
              if (suppressTimer) {
                clearTimeout(suppressTimer);
                suppressTimer = null;
              }
              e.preventDefault();
              e.stopImmediatePropagation();
            }
          },
          true
        );
      }

      attachFreeDrag(fabBtn);
      fabBtn.addEventListener("click", () => {
        setPanelOpen(true);
      });
      attachFreeDrag(headerEl, {
        ignoreSelector: "#bwf-close",
      });
      closeBtn.onclick = (e) => {
        e.stopPropagation();
        setPanelOpen(false);
      };

      window.addEventListener("resize", () => {
        if (widgetEl) positionWidgetForCurrentState(widgetEl);
      });
      let lastDetectedDark = detectDarkTheme();
      const checkPageThemeChange = () => {
        const nextDark = detectDarkTheme();
        if (nextDark !== lastDetectedDark) {
          lastDetectedDark = nextDark;
          refreshAllCommentsUI();
        }
      };
      try {
        const themeObs = new MutationObserver(checkPageThemeChange);
        const attrCfg = {
          attributes: true,
          attributeFilter: [
            "class",
            "style",
            "data-theme",
            "data-dark",
            "data-color-scheme",
            "data-darkreader-scheme",
          ],
        };
        if (document.documentElement) themeObs.observe(document.documentElement, attrCfg);
        if (document.body) themeObs.observe(document.body, attrCfg);
      } catch (_) {}

      // Threshold sliders
      const optSlider = sr.querySelector("#bwf-th-opt");
      const strictSlider = sr.querySelector("#bwf-th-strict");
      const handleSliderChange = (changedWhich, persist = false) => {
        let optPct = Number(optSlider.value);
        let strictPct = Number(strictSlider.value);
        if (changedWhich === "opt" && optPct > strictPct) {
          strictPct = optPct;
          strictSlider.value = String(strictPct);
        } else if (changedWhich === "strict" && strictPct < optPct) {
          optPct = strictPct;
          optSlider.value = String(optPct);
        }
        state.customThresholds = engine.setCustomThresholds({
          tau_opt: optPct / 100,
          tau_strict: strictPct / 100,
        });
        if (persist) {
          saveSetting("customThresholds", state.customThresholds);
        }
        applyThresholdsToAllScoresAndRefresh();
      };
      optSlider.addEventListener("input", () => handleSliderChange("opt", false));
      optSlider.addEventListener("change", () => handleSliderChange("opt", true));
      strictSlider.addEventListener("input", () => handleSliderChange("strict", false));
      strictSlider.addEventListener("change", () => handleSliderChange("strict", true));

      sr.querySelector("#bwf-th-reset-btn").onclick = () => {
        state.customThresholds = null;
        engine.setCustomThresholds(null);
        saveSetting("customThresholds", null);
        applyThresholdsToAllScoresAndRefresh();
      };

      // Display mode segmented buttons
      for (const btn of sr.querySelectorAll("[data-bwf-visual]")) {
        btn.onclick = () => {
          const val = btn.getAttribute("data-bwf-visual") || "tiered";
          if (state.visualMode === val) return;
          state.visualMode = val;
          saveSetting("visualMode", val);
          refreshAllCommentsUI();
        };
      }

      // Model tier segmented buttons
      for (const btn of sr.querySelectorAll("[data-bwf-tier]")) {
        btn.onclick = async () => {
          const val = btn.getAttribute("data-bwf-tier") === "compact_1k" ? "compact_1k" : DEFAULT_EDGE_TIER;
          if (state.edgeTier === val) return;
          state.edgeTier = val;
          saveSetting("edgeTier", state.edgeTier);
          refreshPanelUI();
          await syncAllAssets(true);
        };
      }

      sr.querySelector("#bwf-sync-btn").onclick = async () => {
        await syncAllAssets(true);
      };
      sr.querySelector("#bwf-clear-cache-btn").onclick = async () => {
        if (!confirm("确认清除缓存的规则、分词、词向量模型与分类模型？")) return;
        await clearAllAssetCaches();
      };

      sr.querySelector("#bwf-save-src-btn").onclick = async () => {
        state.rulesUrl = (sr.querySelector("#bwf-src-rules").value || "").trim();
        state.modelRepo = (sr.querySelector("#bwf-src-model").value || "").trim();
        state.datasetRepo = (sr.querySelector("#bwf-src-dataset").value || "").trim();
        state.jiebaWasmUrl = (sr.querySelector("#bwf-src-wasm").value || "").trim();
        saveSetting("rulesUrl", state.rulesUrl);
        saveSetting("modelRepo", state.modelRepo);
        saveSetting("datasetRepo", state.datasetRepo);
        saveSetting("jiebaWasmUrl", state.jiebaWasmUrl);
        await syncAllAssets(true);
      };
      sr.querySelector("#bwf-reset-src-btn").onclick = async () => {
        state.rulesUrl = "";
        state.modelRepo = "";
        state.datasetRepo = "";
        state.jiebaWasmUrl = "";
        saveSetting("rulesUrl", "");
        saveSetting("modelRepo", "");
        saveSetting("datasetRepo", "");
        saveSetting("jiebaWasmUrl", "");
        refreshPanelUI();
        await syncAllAssets(true);
      };

      const fileInp = sr.querySelector("#bwf-file-input");
      sr.querySelector("#bwf-import-btn").onclick = () => fileInp.click();
      fileInp.onchange = async () => {
        if (!fileInp.files || !fileInp.files.length) return;
        try {
          const loadedItems = await installLocalAssetFiles(fileInp.files);
          if (loadedItems.length > 0) {
            alert(`已加载本地文件: ${loadedItems.join(", ")}`);
          } else {
            alert("文件已暂存：词向量模型需同时导入 tokenizer.json + model.safetensors；分类模型可直接单独导入 metadata.json");
          }
        } catch (err) {
          alert(`本地文件导入失败: ${err.message}`);
        } finally {
          fileInp.value = "";
        }
      };

      const p2Chk = sr.querySelector("#bwf-pass2-enabled");
      if (p2Chk) {
        p2Chk.onchange = () => {
          state.pass2Enabled = Boolean(p2Chk.checked);
          engine.pass2RuntimeEnabled = state.pass2Enabled;
          saveSetting("pass2Enabled", state.pass2Enabled);
          reScoreAllKnownComments();
          refreshAllCommentsUI();
        };
      }
      const dbgChk = sr.querySelector("#bwf-debug-mode");
      if (dbgChk) {
        dbgChk.onchange = () => {
          state.debugMode = Boolean(dbgChk.checked);
          saveSetting("debugMode", state.debugMode);
          refreshAllCommentsUI();
        };
      }

      sr.querySelector("#bwf-exp-json").onclick = () => exportFeedback("json");
      sr.querySelector("#bwf-exp-csv").onclick = () => exportFeedback("csv");
      sr.querySelector("#bwf-clear-pool").onclick = async () => {
        if (!confirm("确认清空本地保存的手动标注记录？")) return;
        await idb.clear("local_pool_store");
        engine.clearLocalPools();
        reScoreAllKnownComments();
        refreshAllCommentsUI();
        refreshPanelUI();
      };

      document.body.appendChild(panelHost);
      refreshPanelUI();
    }

    installNetworkHooks();
    if (typeof GM_registerMenuCommand === "function") {
      GM_registerMenuCommand("打开/关闭 Bilibili Whale Filter 面板", () => {
        mountControlPanel();
        setPanelOpen(!state.panelOpen);
      });
    }

    const startDomWatch = () => {
      state.currentVideoKey = extractVideoRouteKey(location.href);
      state.lastUrl = location.href;
      mountControlPanel();
      const obs = new MutationObserver(() => {
        scheduleDomRefresh();
      });
      obs.observe(document.body, { childList: true, subtree: true });
      window.addEventListener("popstate", checkSpaNavigation);
      setInterval(checkSpaNavigation, 800);
      refreshAllCommentsUI();
    };

    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", startDomWatch, { once: true });
    } else {
      startDomWatch();
    }
    loadSettingsAndPool();
  }

  initBrowserRuntime();

  return {
    parseSafetensors,
    EMBEDDED_ANCHOR_RULES,
    JiebaWasmBridge,
    WhaleClientEngine,
    computePunctuationNormScore,
    computeAiRhetoricScore,
    isRepetitiveSpam,
    splitSubtitleChunks,
    applyNumMask,
    preprocessCharAtomNum,
    computeClusterEffLen,
    extractClusterCharSet,
    parseMainReplyRequestMeta,
    resolveVideoMetaFromSources,
    parseOpaqueColorLuminance,
    detectDarkThemeFromEnv,
  };
});
