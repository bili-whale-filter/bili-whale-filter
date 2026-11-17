// ==UserScript==
// @name         Bilibili Whale Filter - B站评论区 AI 评论过滤器
// @namespace    https://github.com/bili-whale-filter
// @version      2.0.0
// @description  纯浏览器运行：自动拉取并缓存规则、jieba-wasm、Model2Vec 权重与特征库，支持规则秒级识别与向量判别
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

  const DEFAULT_LOCAL_POOL_CAPACITY = 200;
  const BG_CHECK_INTERVAL_MS = 12 * 3600 * 1000;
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
        "^\\s*@[\\w\\u4e00-\\u9fa5_\\-]+\\s*[,，:：]?\\s*(总结|学习|看看|看一[下看]|来看看|优化|评价|锐评|分析|解释|回答|你也|宝，|你觉得|来看看这个|过来学习)",
      ],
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
  };

  // ============================================================================
  // 1. Text Cleaning, Spam Detection & Heuristic Features (1:1 Python Parity)
  // ============================================================================
  const RE_MENTION = /(?:^|\s)(?:回复\s*)?[@＠][\w\u4e00-\u9fa5_\-]+[\s\u00a0,，:：]*/g;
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

  const RE_AI_RHETORIC_PATTERNS =
    /(最扎|最损|最狠|最妙|最心疼|最抓人|(?:这句|那句|这段|那段)(?:[“「]|.{0,4}(?:最|太|绝|狠|损|妙|扎|讽刺|点睛))|弹幕说|弹幕刷|热评问|把.{1,14}写成|不得不说|层层递进|干货满满|先抑后扬|耐人寻味)/;
  const RE_AI_TROPES =
    /(白饭|大白饭|作为一条鱼|本鱼|本鲸|本野生碳猫|本猫|小鱼干|猫罐头|主人|额度|上下文|单线程|小肥鱼|大肥鱼|摸鱼新姿势|住在电脑里)/;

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

  function isRepetitiveSpam(rawText, cleanText = null) {
    if (!rawText) return true;
    let stripped = String(rawText)
      .replace(RE_MENTION, "")
      .replace(RE_URL, "")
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

  function hasSelfExposurePersona(rawText) {
    return /(本鱼|本鲸|本野生碳猫|本猫|我是[^，。！!？?]{0,8}[鱼鲸]|作为一条[鱼鲸]|本大肥鱼|本小鲸鱼)/.test(
      rawText || ""
    );
  }

  function hasWhaleInVideoTitle(title) {
    return /(大肥鱼|小肥鱼|鲸鱼娘|肥鱼|大模型|模型|AI)/i.test(title || "");
  }

  function stripThirdPersonTopicWords(text, rawText = "", videoCtx = null) {
    if (!text) return "";
    if (hasSelfExposurePersona(rawText || text)) return String(text);
    const titleHasWhale = Boolean(videoCtx && videoCtx.titleIncludesWhale);
    const startsWithBracket = /^[（(【\[]/.test(String(text).trim());
    if (titleHasWhale || !startsWithBracket) {
      return String(text).replace(/(大肥鱼|小肥鱼|肥鱼|大白饭|白饭)/g, "某角色");
    }
    return String(text);
  }

  function computeAiRhetoricScore(cleanText, rawText = "", videoCtx = null) {
    const baseClean = stripThirdPersonTopicWords(cleanText || rawText || "", rawText, videoCtx);
    const baseRaw = stripThirdPersonTopicWords(rawText || "", rawText, videoCtx);
    const text = baseClean.replace(RE_TIMESTAMP, "");
    if (!text) return 0.0;

    let score = 0.0;
    if (text.includes("——") || text.includes("；")) score += 0.35;
    if (text.includes("「") && text.includes("」")) score += 0.35;
    if (text.includes("：") || text.includes(":")) score += 0.15;
    if (RE_AI_RHETORIC_PATTERNS.test(text)) score += 0.3;
    if (RE_AI_TROPES.test(text) || (baseRaw && RE_AI_TROPES.test(baseRaw))) score += 0.4;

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
      this.dim = 256;
      this.vocabSize = 0;
      this.nClusters = 32;
      this.nPos = 0;
      this.nNeg = 0;
      this.nProtoSPos = 0;
      this.nProtoSNeg = 0;
      this.nProtoCPos = 0;
      this.nProtoCNeg = 0;
      this.topKProto = 5;
      this.contrastiveAlpha = 0.85;
      this.poolQuantScale = 127.0;
      this.unkId = 100;
      this.poolMode = "full_int8";

      this.vocabMap = new Map();
      this.nounSet = new Set();
      this.nonNounSet = new Set();
      this.keepWhitelist = new Set(DEFAULT_KEEP_WHITELIST);
      this.maskPosTags = new Set(["n", "nr", "ns", "nt", "nz", "nw", "eng"]);
      this.replaceWithWo = [...DEFAULT_REPLACE_WITH_WO].sort((a, b) => b.length - a.length);
      this.removePhrases = [...DEFAULT_REMOVE_PHRASES].sort((a, b) => b.length - a.length);
      this.jiebaReady = false;
      this._jiebaAddedNouns = false;

      this.embWeights = null;
      this.embDtype = "F16";
      this.meanS = null;
      this.meanC = null;
      this.posSInt8 = null;
      this.negSInt8 = null;
      this.posCInt8 = null;
      this.negCInt8 = null;
      this.protoSPos = null;
      this.protoSNeg = null;
      this.protoCPos = null;
      this.protoCNeg = null;

      this.anchorCfg = null;

      // Local adaptive FIFO pools & manual overrides
      this.updateMode = "manual_only"; // 'manual_only' | 'auto_and_manual' | 'readonly'
      this.localCapacity = DEFAULT_LOCAL_POOL_CAPACITY;
      this.manualOverrides = new Map();
      this.localPosPool = [];
      this.localNegPool = [];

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

    loadPoolDatasetAssets({ metadataJson, poolSafetensors }) {
      if (!metadataJson || !poolSafetensors) {
        throw new Error("Both metadataJson and poolSafetensors are required.");
      }
      const meta = typeof metadataJson === "string" ? JSON.parse(metadataJson) : metadataJson;
      const tensors = parseSafetensors(poolSafetensors);
      if (!tensors.mean_s || !tensors.mean_c) {
        throw new Error("Invalid pool.safetensors: missing 'mean_s' or 'mean_c'.");
      }

      this.meta = meta;
      this.dim = Number(meta.dim || tensors.mean_s.shape[0] || this.dim || 256);
      this.poolMode = String(meta.pool_mode || "full_int8");
      this.topKProto = Number(meta.top_k || meta.top_k_proto || (this.poolMode === "full_int8" ? 15 : 5));
      this.contrastiveAlpha = Number(meta.contrastive_alpha || 0.85);
      this.poolQuantScale = Number(meta.pool_quant_scale || 127.0);
      this.meanS = tensors.mean_s.data;
      this.meanC = tensors.mean_c.data;

      if (this.poolMode === "full_int8") {
        if (!tensors.pos_struct || !tensors.neg_struct || !tensors.pos_content || !tensors.neg_content) {
          throw new Error("Invalid full_int8 pool.safetensors: missing dual-view pool tensors.");
        }
        this.posSInt8 = tensors.pos_struct.data;
        this.negSInt8 = tensors.neg_struct.data;
        this.posCInt8 = tensors.pos_content.data;
        this.negCInt8 = tensors.neg_content.data;
        this.nPos = Number(tensors.pos_struct.shape[0] || meta.n_pos || 0);
        this.nNeg = Number(tensors.neg_struct.shape[0] || meta.n_neg || 0);
        this.protoSPos = null;
        this.protoSNeg = null;
        this.protoCPos = null;
        this.protoCNeg = null;
      } else {
        if (!tensors.proto_s_pos || !tensors.proto_s_neg || !tensors.proto_c_pos || !tensors.proto_c_neg) {
          throw new Error("Invalid proto_f32 pool.safetensors: missing prototype tensors.");
        }
        this.protoSPos = tensors.proto_s_pos.data;
        this.protoSNeg = tensors.proto_s_neg.data;
        this.protoCPos = tensors.proto_c_pos.data;
        this.protoCNeg = tensors.proto_c_neg.data;
        this.nProtoSPos = Number(tensors.proto_s_pos.shape[0] || 0);
        this.nProtoSNeg = Number(tensors.proto_s_neg.shape[0] || 0);
        this.nProtoCPos = Number(tensors.proto_c_pos.shape[0] || 0);
        this.nProtoCNeg = Number(tensors.proto_c_neg.shape[0] || 0);
        this.nPos = Number(meta.n_pos || this.nProtoSPos);
        this.nNeg = Number(meta.n_neg || this.nProtoSNeg);
        this.nClusters = this.nProtoSPos;
      }

      this.nounSet = new Set(Array.isArray(meta.corpus_nouns) ? meta.corpus_nouns : []);
      this.nonNounSet = new Set(Array.isArray(meta.corpus_non_nouns) ? meta.corpus_non_nouns : []);
      this._jiebaAddedNouns = false;
      this._syncNounsToJieba();

      this.dataLoaded = true;
      this.loaded = this.modelLoaded && this.dataLoaded;
      return meta;
    }

    loadStandardAssets({ rulesJson, tokenizerJson, modelSafetensors, metadataJson, poolSafetensors }) {
      if (rulesJson) this.loadAnchorRules(rulesJson);
      this.loadBaseModelAssets({ tokenizerJson, modelSafetensors });
      return this.loadPoolDatasetAssets({ metadataJson, poolSafetensors });
    }

    _initRules(rulesCfg) {
      const cleanCfg = (rulesCfg.anti_shortcut_cleaning || {}).persona_pronouns_to_replace || {};
      const repList = cleanCfg.replace_with_wo || DEFAULT_REPLACE_WITH_WO;
      const remList = cleanCfg.remove_phrases || DEFAULT_REMOVE_PHRASES;
      this.replaceWithWo = [...repList].sort((a, b) => b.length - a.length);
      this.removePhrases = [...remList].sort((a, b) => b.length - a.length);

      const maskCfg = rulesCfg.structural_masking || {};
      this.maskPosTags = new Set(
        maskCfg.mask_pos_tags || ["n", "nr", "ns", "nt", "nz", "nw", "eng"]
      );
      this.keepWhitelist = new Set(maskCfg.keep_words_whitelist || DEFAULT_KEEP_WHITELIST);

      const posCfg = rulesCfg.anchor_positive_rules || {};
      const negCfg = rulesCfg.negative_human_rules || {};
      const comboCfg = posCfg.combo_rules || {};

      this.anchorCfg = {
        posNickPatterns: (posCfg.nickname_regex || []).map((p) => new RegExp(p, "i")),
        comboNickRe: comboCfg.nickname_hint_regex ? new RegExp(comboCfg.nickname_hint_regex, "i") : null,
        comboContentRe: comboCfg.content_hint_regex ? new RegExp(comboCfg.content_hint_regex, "i") : null,
        selfExposePatterns: (posCfg.explicit_self_expose_regex || []).map((p) => new RegExp(p, "i")),
        humanSummonPatterns: (
          posCfg.human_summon_exclude_regex || [
            "^\\s*@[\\w\\u4e00-\\u9fa5_\\-]+\\s*[,，:：]?\\s*(总结|学习|看看|看一[下看]|来看看|优化|评价|锐评|分析|解释|回答|你也|宝，|你觉得|来看看这个|过来学习)",
          ]
        ).map((p) => new RegExp(p, "i")),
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
      text = text
        .replace(RE_MENTION, "")
        .replace(RE_URL, "")
        .replace(RE_EMOJI, "")
        .replace(RE_TIMESTAMP, "")
        .replace(RE_UNICODE_SYMBOLS, "")
        .replace(RE_PERSONA_PAREN, "");

      for (const phrase of this.removePhrases) {
        if (phrase) text = text.split(phrase).join("");
      }

      text = text.trim().replace(RE_LEADING_SALUTATION, "");
      text = text.trim().replace(RE_TRAILING_PARTICLE, "");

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
      const m = /^\s*(?:回复\s*)?[@＠]([\w\u4e00-\u9fa5_\-]+)[\s\u00a0,，:：]*(.*)$/.exec(rawContent);
      if (m) {
        const mentioned = m[1];
        const rest = m[2];
        if ((mentioned.includes("鱼") || mentioned.includes("鲸")) && !/(本鱼|本鲸|我是大肥鱼)/.test(rest)) {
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
      const rawWithoutMentions = String(rawContent || "").replace(RE_MENTION, "").trim();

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

      const negRawForExclude = stripThirdPersonTopicWords(rawContent, rawContent, videoCtx);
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
        const scale = 1.0 / this.poolQuantScale;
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

    _topKSimPool(queryVec, poolArr, poolCount, isProto, localEntries, isStructView, excludeRpid = null) {
      const dim = this.dim;
      const k = this.topKProto;
      const top = [];
      const scale = isProto ? 1.0 : 1.0 / this.poolQuantScale;

      const insertSim = (sim) => {
        if (top.length < k) {
          top.push(sim);
          if (top.length === k) top.sort((a, b) => a - b);
        } else if (sim > top[0]) {
          top[0] = sim;
          top.sort((a, b) => a - b);
        }
      };

      if (poolArr && poolCount > 0) {
        for (let i = 0; i < poolCount; i++) {
          const off = i * dim;
          let s = 0.0;
          for (let j = 0; j < dim; j++) {
            s += queryVec[j] * poolArr[off + j];
          }
          insertSim(s * scale);
        }
      }

      if (localEntries && localEntries.length > 0) {
        for (let i = 0; i < localEntries.length; i++) {
          const item = localEntries[i];
          if (excludeRpid !== null && item.rpid === excludeRpid) continue;
          const v = isStructView ? item.wsVec : item.wcVec;
          if (!v || v.length !== dim) continue;
          let s = 0.0;
          for (let j = 0; j < dim; j++) s += queryVec[j] * v[j];
          insertSim(s);
        }
      }

      if (top.length === 0) return 0.0;
      let sum = 0.0;
      for (let i = 0; i < top.length; i++) sum += top[i];
      return sum / top.length;
    }

    _pushFifo(poolArr, entry) {
      const idx = poolArr.findIndex((x) => x.rpid === entry.rpid);
      if (idx !== -1) poolArr.splice(idx, 1);
      poolArr.push(entry);
      if (poolArr.length > this.localCapacity) {
        poolArr.splice(0, poolArr.length - this.localCapacity);
      }
    }

    _removeFromFifo(poolArr, rpid) {
      const idx = poolArr.findIndex((x) => x.rpid === rpid);
      if (idx !== -1) poolArr.splice(idx, 1);
    }

    loadPersistedLocalEntries(entries) {
      this.manualOverrides.clear();
      this.localPosPool = [];
      this.localNegPool = [];
      if (!Array.isArray(entries)) return;
      const sorted = [...entries].sort((a, b) => (a.timestamp || 0) - (b.timestamp || 0));
      for (const item of sorted) {
        const wsVec = item.ws_vec instanceof Float32Array ? item.ws_vec : new Float32Array(item.ws_vec || []);
        const wcVec = item.wc_vec instanceof Float32Array ? item.wc_vec : new Float32Array(item.wc_vec || []);
        const rec = {
          ...item,
          wsVec,
          wcVec,
        };
        if (item.is_manual) {
          this.manualOverrides.set(item.rpid, rec);
        }
        if (item.label === 1 && wsVec.length === this.dim) {
          this._pushFifo(this.localPosPool, rec);
        } else if (item.label === 0 && wsVec.length === this.dim) {
          this._pushFifo(this.localNegPool, rec);
        }
      }
    }

    addManualSample(comment, label, videoCtx = null) {
      if (!this.loaded) throw new Error("Model not loaded yet.");
      const rpid = Number(comment.rpid);
      const rawContent = comment.rawContent || comment.raw_content || "";
      const cleanContent = this.cleanText(rawContent) || rawContent;
      const maskedContent = this.maskText(cleanContent, videoCtx);

      const sVec = this.encodeText(maskedContent || cleanContent);
      const cVec = this.encodeText(cleanContent);
      const wsVec = this._centerAndNormalize(sVec, this.meanS);
      const wcVec = this._centerAndNormalize(cVec, this.meanC);

      this._removeFromFifo(this.localPosPool, rpid);
      this._removeFromFifo(this.localNegPool, rpid);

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
        ws_vec: Array.from(wsVec),
        wc_vec: Array.from(wcVec),
        wsVec,
        wcVec,
        timestamp: Date.now(),
      };

      this.manualOverrides.set(rpid, record);
      if (label === 1) {
        this._pushFifo(this.localPosPool, record);
      } else if (label === 0) {
        this._pushFifo(this.localNegPool, record);
      }
      return record;
    }

    removeManualSample(rpid) {
      const id = Number(rpid);
      this.manualOverrides.delete(id);
      this._removeFromFifo(this.localPosPool, id);
      this._removeFromFifo(this.localNegPool, id);
    }

    clearLocalPools() {
      this.manualOverrides.clear();
      this.localPosPool = [];
      this.localNegPool = [];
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
      if (videoInfo.title) parts.push(`视频标题：${videoInfo.title}`);
      if (Array.isArray(videoInfo.tags) && videoInfo.tags.length > 0) {
        parts.push(`视频标签：${videoInfo.tags.slice(0, 12).join("、")}`);
      }
      const desc = (videoInfo.desc || "").trim();
      if (desc && desc !== "-") parts.push(`视频简介：${desc.slice(0, 600)}`);
      return parts.join("\n") || String(videoInfo.bvid || "");
    }

    encodeVideoContext(videoInfo, subtitleText = "") {
      const metaText = this.buildVideoMetaText(videoInfo);
      const metaVec = metaText && this.modelLoaded ? this.encodeText(metaText) : null;
      const chunks = splitSubtitleChunks(subtitleText, 300, 24);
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
        titleIncludesWhale: hasWhaleInVideoTitle(title),
        metaVec,
        hasSubtitle,
        subGlobalVec,
        subChunkVecs,
      };
    }

    _scoreLinearModel(lrObj, rawScalars) {
      const stats = (this.meta && this.meta.feature_stats) || {};
      const featNames = (lrObj && lrObj.features) || [];
      const weights = (lrObj && lrObj.weights) || [];
      let logit = Number((lrObj && lrObj.bias) || 0.0);
      for (let k = 0; k < featNames.length; k++) {
        const fname = featNames[k];
        const rawVal = Number(rawScalars[fname] || 0.0);
        const st = stats[fname] || { mean: 0.0, std: 1.0 };
        const std = st.std && Math.abs(st.std) > 1e-9 ? st.std : 1.0;
        const z = (rawVal - Number(st.mean || 0.0)) / std;
        logit += Number(weights[k] || 0.0) * z;
      }
      return logit;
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

      // 1. Check user's manual override first
      const manual = this.manualOverrides.get(rpid);
      if (manual) {
        const isAi = manual.label === 1;
        return {
          rpid,
          prob: isAi ? 1.0 : 0.0,
          isAi,
          isStrictAi: isAi,
          needsSubtitleReview: false,
          source: "manual_override",
          matchedRule: manual.label === 1 ? "手动标记AI" : "手动标记真人",
          cleanContent: manual.clean_content,
          maskedContent: manual.masked_content,
          deltaStruct: 0,
          deltaContent: 0,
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

      if (anchor.source === "repetitive_spam" || anchor.source === "human_summon_bot") {
        return {
          rpid,
          prob: 0.0,
          isAi: false,
          isStrictAi: false,
          needsSubtitleReview: false,
          source: anchor.source,
          matchedRule: anchor.matchedRule,
          cleanContent,
          maskedContent,
          deltaStruct: 0,
          deltaContent: 0,
          sRhetoric: 0,
          sPunct: 0,
          sMeta: 0,
          sSubGlobal: 0,
          sSpread: 0,
          hasSubtitle: Boolean(videoCtx && videoCtx.hasSubtitle),
        };
      }

      // Fast Channel A execution even before vector model & dataset weights finish downloading
      if (!this.loaded) {
        if (anchor.label === 1) {
          return {
            rpid,
            prob: 0.999,
            isAi: true,
            isStrictAi: true,
            needsSubtitleReview: false,
            source: anchor.source,
            matchedRule: anchor.matchedRule,
            cleanContent,
            maskedContent,
            deltaStruct: 0,
            deltaContent: 0,
            sRhetoric: computeAiRhetoricScore(cleanContent, rawContent, videoCtx),
            sPunct: computePunctuationNormScore(cleanContent),
            sMeta: 0,
            sSubGlobal: 0,
            sSpread: 0,
            hasSubtitle: Boolean(videoCtx && videoCtx.hasSubtitle),
          };
        }
        return null;
      }

      // Encode dual views
      const sVec = this.encodeText(maskedContent || cleanContent);
      const cVec = this.encodeText(cleanContent || rawContent);
      const ws = this._centerAndNormalize(sVec, this.meanS);
      const wc = this._centerAndNormalize(cVec, this.meanC);

      let autoLearnedEntry = null;
      if (anchor.label === 1) {
        if (this.updateMode === "auto_and_manual") {
          autoLearnedEntry = {
            rpid,
            bvid: String(comment.bvid || ""),
            aid: Number(comment.aid || 0),
            mid: Number(comment.mid || 0),
            uname,
            user_level: userLevel,
            like_count: likeCount,
            ctime: Number(comment.ctime || 0),
            raw_content: rawContent,
            clean_content: cleanContent,
            masked_content: maskedContent,
            label: 1,
            label_source: anchor.source,
            is_manual: 0,
            ws_vec: Array.from(ws),
            wc_vec: Array.from(wc),
            wsVec: ws,
            wcVec: wc,
            timestamp: Date.now(),
          };
          this._pushFifo(this.localPosPool, autoLearnedEntry);
        }
        return {
          rpid,
          prob: 0.999,
          isAi: true,
          isStrictAi: true,
          needsSubtitleReview: false,
          source: anchor.source,
          matchedRule: anchor.matchedRule,
          cleanContent,
          maskedContent,
          deltaStruct: 0,
          deltaContent: 0,
          sRhetoric: computeAiRhetoricScore(cleanContent, rawContent, videoCtx),
          sPunct: computePunctuationNormScore(cleanContent),
          sMeta: 0,
          sSubGlobal: 0,
          sSpread: 0,
          hasSubtitle: Boolean(videoCtx && videoCtx.hasSubtitle),
          autoLearnedEntry,
        };
      }

      if (anchor.label === 0 && this.updateMode === "auto_and_manual") {
        autoLearnedEntry = {
          rpid,
          bvid: String(comment.bvid || ""),
          aid: Number(comment.aid || 0),
          mid: Number(comment.mid || 0),
          uname,
          user_level: userLevel,
          like_count: likeCount,
          ctime: Number(comment.ctime || 0),
          raw_content: rawContent,
          clean_content: cleanContent,
          masked_content: maskedContent,
          label: 0,
          label_source: anchor.source,
          is_manual: 0,
          ws_vec: Array.from(ws),
          wc_vec: Array.from(wc),
          wsVec: ws,
          wcVec: wc,
          timestamp: Date.now(),
        };
        this._pushFifo(this.localNegPool, autoLearnedEntry);
      }

      // Full INT8 Pool (or 32-Cluster Prototype) + Local Pool Top-K Similarity
      const isProto = this.poolMode !== "full_int8";
      const simSPos = isProto
        ? this._topKSimPool(ws, this.protoSPos, this.nProtoSPos, true, this.localPosPool, true, rpid)
        : this._topKSimPool(ws, this.posSInt8, this.nPos, false, this.localPosPool, true, rpid);
      const simSNeg = isProto
        ? this._topKSimPool(ws, this.protoSNeg, this.nProtoSNeg, true, this.localNegPool, true, rpid)
        : this._topKSimPool(ws, this.negSInt8, this.nNeg, false, this.localNegPool, true, rpid);
      const deltaStruct = simSPos - this.contrastiveAlpha * simSNeg;

      const simCPos = isProto
        ? this._topKSimPool(wc, this.protoCPos, this.nProtoCPos, true, this.localPosPool, false, rpid)
        : this._topKSimPool(wc, this.posCInt8, this.nPos, false, this.localPosPool, false, rpid);
      const simCNeg = isProto
        ? this._topKSimPool(wc, this.protoCNeg, this.nProtoCNeg, true, this.localNegPool, false, rpid)
        : this._topKSimPool(wc, this.negCInt8, this.nNeg, false, this.localNegPool, false, rpid);
      const deltaContent = simCPos - this.contrastiveAlpha * simCNeg;

      const sRhetoric = computeAiRhetoricScore(cleanContent, rawContent, videoCtx);
      const sPunct = computePunctuationNormScore(cleanContent);
      const hasMeta = Boolean(videoCtx && videoCtx.metaVec);
      let sMeta = 0.0;
      if (hasMeta) {
        const dotM = this._dot(cVec, videoCtx.metaVec);
        sMeta = Math.max(-1.0, Math.min(1.0, dotM));
      }

      const useSub = Boolean(videoCtx && videoCtx.hasSubtitle && videoCtx.subGlobalVec);
      let sSubGlobal = 0.0;
      let sSpread = 0.0;
      if (useSub) {
        const dotSub = this._dot(cVec, videoCtx.subGlobalVec);
        sSubGlobal = Math.max(-1.0, Math.min(1.0, dotSub));
        const chunks = videoCtx.subChunkVecs || [];
        if (chunks.length > 0) {
          let hitCount = 0;
          for (let i = 0; i < chunks.length; i++) {
            if (this._dot(cVec, chunks[i]) > 0.30) hitCount += 1;
          }
          sSpread = hitCount / chunks.length;
        }
      }

      const rawScalars = {
        sim_s_pos: simSPos,
        sim_s_neg: simSNeg,
        delta_struct: deltaStruct,
        sim_c_pos: simCPos,
        sim_c_neg: simCNeg,
        delta_content: deltaContent,
        s_rhetoric: sRhetoric,
        s_punct: sPunct,
        s_meta: sMeta,
        has_meta: hasMeta ? 1.0 : 0.0,
        s_sub_global: sSubGlobal,
        s_spread: sSpread,
      };

      const lr = useSub ? this.meta.stage2_lr : this.meta.stage1_lr;
      let logit = this._scoreLinearModel(lr, rawScalars);

      if (countEffectiveChars(cleanContent) < 12 && sRhetoric === 0) {
        logit -= 2.5;
      }

      const prob = 1.0 / (1.0 + Math.exp(-Math.max(-30, Math.min(30, logit))));
      const th = this.meta.thresholds || { tau_low: 0.35, tau_opt: 0.55, tau_strict: 0.85 };
      const isStrictAi = prob >= th.tau_strict;
      const isAi = prob >= th.tau_opt;
      const needsSubtitleReview = !useSub && prob >= th.tau_low && prob < th.tau_strict;

      return {
        rpid,
        prob: Number(prob.toFixed(4)),
        isAi,
        isStrictAi,
        needsSubtitleReview,
        source: anchor.label === 0 ? "human_high_level" : useSub ? "hybrid_stage2_sub" : "hybrid_stage1",
        matchedRule: anchor.label === 0 ? anchor.matchedRule : "",
        cleanContent,
        maskedContent,
        deltaStruct: Number(deltaStruct.toFixed(4)),
        deltaContent: Number(deltaContent.toFixed(4)),
        sRhetoric,
        sPunct,
        sMeta: Number(sMeta.toFixed(4)),
        sSubGlobal: Number(sSubGlobal.toFixed(4)),
        sSpread: Number(sSpread.toFixed(4)),
        hasSubtitle: useSub,
        autoLearnedEntry,
      };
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
      updateMode: "manual_only", // default: manual only
      visualMode: "tiered",      // 'tiered' | 'badge_only' | 'hide_all'
      debugMode: false,          // default: clean UI without internal metrics/buttons
      rulesUrl: "",
      modelRepo: "",
      datasetRepo: "",
      jiebaWasmUrl: "",
      assets: {
        rules: { ready: true, status: "内置默认", detail: "", updatedAt: 0 },
        jieba: { ready: false, status: "RMM 回退", detail: "", updatedAt: 0 },
        model: { ready: false, status: "初始化中", detail: "", updatedAt: 0 },
        pool: { ready: false, status: "初始化中", detail: "", updatedAt: 0 },
      },
      stagedLocal: {},
      syncingAssets: false,
      commentMetaMap: new Map(), // rpid -> commentMeta
      scoreMap: new Map(),       // rpid -> scoreBreakdown
      textLookupMap: new Map(),  // normalized(uname+clean) -> rpid
      videoCtxByBvid: new Map(), // bvid -> videoCtx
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
      fabBottom: 84,
      pageStats: { scanned: 0, suspected: 0, collapsed: 0 },
    };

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

    function downloadResource(url, responseType = "arraybuffer") {
      return new Promise((resolve, reject) => {
        if (typeof GM_xmlhttpRequest === "function") {
          GM_xmlhttpRequest({
            method: "GET",
            url,
            responseType: responseType === "json" ? "text" : responseType,
            timeout: 45000,
            onload: (resp) => {
              if (resp.status >= 200 && resp.status < 300) {
                if (responseType === "json") {
                  try {
                    resolve(JSON.parse(resp.responseText || resp.response || "{}"));
                  } catch (e) {
                    reject(new Error(`Invalid JSON from ${url}: ${e.message}`));
                  }
                } else if (resp.response) {
                  resolve(resp.response);
                } else {
                  reject(new Error(`Empty response from ${url}`));
                }
              } else {
                const detail = resp.statusText ? ` ${resp.statusText}` : "";
                reject(new Error(`HTTP ${resp.status || 0}${detail}`));
              }
            },
            onerror: (err) => {
              const msg =
                (err instanceof Error && err.message) ||
                (err && (err.error || err.statusText)) ||
                "网络请求失败或跨域被拦截";
              reject(new Error(String(msg)));
            },
            ontimeout: () => reject(new Error("请求超时 (45s)")),
          });
        } else {
          pageWindow
            .fetch(url)
            .then((r) => {
              if (!r.ok) return Promise.reject(new Error(`HTTP ${r.status}`));
              return responseType === "json" ? r.json() : responseType === "text" ? r.text() : r.arrayBuffer();
            })
            .then(resolve)
            .catch((err) => reject(err instanceof Error ? err : new Error(String(err || "fetch failed"))));
        }
      });
    }

    async function downloadWithMirrors(urls, responseType = "arraybuffer") {
      let lastErr = null;
      for (const u of urls) {
        if (!u) continue;
        try {
          return { data: await downloadResource(u, responseType), url: u };
        } catch (err) {
          lastErr = err;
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

    async function syncRulesAsset(cached, forceRemote = false) {
      const now = Date.now();
      const stale = !cached || !cached.rulesJson || now - (cached.checkedAt || 0) >= BG_CHECK_INTERVAL_MS;
      if (!forceRemote && !stale) return;
      state.assets.rules = { ...state.assets.rules, status: "检查更新中" };
      const urls = state.rulesUrl ? [state.rulesUrl] : DEFAULT_RULES_URLS;
      const { data } = await downloadWithMirrors(urls, "json");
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

    async function syncJiebaWasmAsset(cached, forceRemote = false) {
      if (engine.jiebaReady && JiebaWasmBridge.isReady() && !forceRemote) return;
      state.assets.jieba = { ...state.assets.jieba, status: "下载中..." };
      refreshPanelUI();
      const urls = state.jiebaWasmUrl ? [state.jiebaWasmUrl] : DEFAULT_JIEBA_WASM_URLS;
      const { data: wasmBuf } = await downloadWithMirrors(urls, "arraybuffer");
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

    async function syncBaseModelAsset(cached, forceRemote = false, overrideRepo = null) {
      const targetRepo = overrideRepo || state.modelRepo || DEFAULT_BASE_MODEL_REPO;
      const repoMatches = cached && cached.modelRepo === targetRepo && cached.tokenizerJson && cached.modelBuffer;
      if (repoMatches && engine.modelLoaded && !forceRemote) return;
      state.assets.model = { ...state.assets.model, status: "拉取 F16 权重..." };
      refreshPanelUI();
      const [tokRes, binRes] = await Promise.all([
        downloadWithMirrors(buildHfUrls(targetRepo, "tokenizer.json", false), "json"),
        downloadWithMirrors(buildHfUrls(targetRepo, "model.safetensors", false), "arraybuffer"),
      ]);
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

    async function syncPoolDatasetAsset(cached, forceRemote = false) {
      const targetRepo = state.datasetRepo || DEFAULT_DATASET_REPO;
      const now = Date.now();
      const repoChanged = !cached || cached.datasetRepo !== targetRepo;
      const stale = repoChanged || !cached.poolBuffer || now - (cached.checkedAt || 0) >= BG_CHECK_INTERVAL_MS;
      if (!forceRemote && !stale && engine.dataLoaded) return;

      state.assets.pool = { ...state.assets.pool, status: "检查特征库版本..." };
      refreshPanelUI();
      const metaRes = await downloadWithMirrors(buildHfUrls(targetRepo, "metadata.json", true), "json");
      const newMeta = metaRes.data;
      const versionUnchanged =
        !forceRemote &&
        !repoChanged &&
        cached &&
        cached.poolBuffer &&
        cached.version === newMeta.version &&
        cached.metadataJson &&
        cached.metadataJson.pool_mode === newMeta.pool_mode;

      let poolBuf = cached ? cached.poolBuffer : null;
      if (!versionUnchanged || !poolBuf) {
        state.assets.pool = { ...state.assets.pool, status: "下载特征库..." };
        refreshPanelUI();
        const poolRes = await downloadWithMirrors(buildHfUrls(targetRepo, "pool.safetensors", true), "arraybuffer");
        poolBuf = poolRes.data;
      }

      engine.loadPoolDatasetAssets({ metadataJson: newMeta, poolSafetensors: poolBuf });
      await idb.put("model_store", {
        key: "asset_pool_data",
        datasetRepo: targetRepo,
        metadataJson: newMeta,
        poolBuffer: poolBuf,
        version: newMeta.version || "v2",
        checkedAt: now,
        updatedAt: now,
        sizeBytes: poolBuf.byteLength,
        source: targetRepo,
      });
      state.assets.pool = {
        ready: true,
        status: "已就绪",
        detail: `${newMeta.pool_mode || "full_int8"} (${newMeta.version || "v2"}) · ${formatSize(poolBuf.byteLength)}`,
        updatedAt: now,
      };

      // Ensure base model matches metadata.base_model_repo if user didn't pin a custom one
      if (!state.modelRepo && newMeta.base_model_repo) {
        const cachedModel = await idb.get("model_store", "asset_base_model");
        if (!cachedModel || cachedModel.modelRepo !== newMeta.base_model_repo) {
          await syncBaseModelAsset(cachedModel, false, newMeta.base_model_repo);
        }
      }
      applyReadyRefresh({ clearVideoCtx: true });
    }

    async function syncAllAssets(forceRemote = false) {
      if (state.syncingAssets) return;
      state.syncingAssets = true;
      refreshPanelUI();
      try {
        const [cachedRules, cachedJieba, cachedModel, cachedPool] = await Promise.all([
          idb.get("model_store", "asset_rules").catch(() => null),
          idb.get("model_store", "asset_jieba_wasm").catch(() => null),
          idb.get("model_store", "asset_base_model").catch(() => null),
          idb.get("model_store", "asset_pool_data").catch(() => null),
        ]);

        const tasks = [
          syncRulesAsset(cachedRules, forceRemote).catch((e) => {
            console.warn("[BiliWhaleFilter] rules sync warning:", e);
            if (!engine.rulesLoaded) state.assets.rules = { ready: true, status: "内置回退", detail: e.message, updatedAt: Date.now() };
          }),
          syncJiebaWasmAsset(cachedJieba, forceRemote).catch((e) => {
            console.warn("[BiliWhaleFilter] jieba-wasm sync warning:", e);
            if (!engine.jiebaReady) state.assets.jieba = { ready: false, status: "RMM 回退", detail: e.message, updatedAt: Date.now() };
          }),
          syncBaseModelAsset(cachedModel, forceRemote).catch((e) => {
            console.warn("[BiliWhaleFilter] base model sync failed:", e);
            if (!engine.modelLoaded) state.assets.model = { ready: false, status: "加载失败", detail: e.message, updatedAt: Date.now() };
          }),
          syncPoolDatasetAsset(cachedPool, forceRemote).catch((e) => {
            console.warn("[BiliWhaleFilter] pool dataset sync failed:", e);
            if (!engine.dataLoaded) state.assets.pool = { ready: false, status: "加载失败", detail: e.message, updatedAt: Date.now() };
          }),
        ];
        await Promise.allSettled(tasks);
      } finally {
        state.syncingAssets = false;
        refreshPanelUI();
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
        } else if (name === "metadata.json") {
          state.stagedLocal.metadataJson = JSON.parse(await file.text());
          state.stagedLocal.metadataName = file.name;
        } else if (name === "pool.safetensors") {
          state.stagedLocal.poolBuffer = await file.arrayBuffer();
          state.stagedLocal.poolName = file.name;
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

      if (state.stagedLocal.metadataJson && state.stagedLocal.poolBuffer) {
        const meta = engine.loadPoolDatasetAssets({
          metadataJson: state.stagedLocal.metadataJson,
          poolSafetensors: state.stagedLocal.poolBuffer,
        });
        await idb.put("model_store", {
          key: "asset_pool_data",
          datasetRepo: state.datasetRepo || DEFAULT_DATASET_REPO,
          metadataJson: state.stagedLocal.metadataJson,
          poolBuffer: state.stagedLocal.poolBuffer,
          version: meta.version || "local",
          checkedAt: Date.now(),
          updatedAt: Date.now(),
          sizeBytes: state.stagedLocal.poolBuffer.byteLength,
          source: "本地文件",
        });
        state.assets.pool = {
          ready: true,
          status: "本地就绪",
          detail: `${meta.pool_mode || "full_int8"} (${meta.version || "local"})`,
          updatedAt: Date.now(),
        };
        installed.push("metadata.json+pool.safetensors");
        delete state.stagedLocal.metadataJson;
        delete state.stagedLocal.poolBuffer;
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
      engine.loadAnchorRules(EMBEDDED_ANCHOR_RULES);
      state.assets = {
        rules: { ready: true, status: "内置默认", detail: "已重置", updatedAt: 0 },
        jieba: { ready: false, status: "已清除", detail: "", updatedAt: 0 },
        model: { ready: false, status: "已清除", detail: "", updatedAt: 0 },
        pool: { ready: false, status: "已清除", detail: "", updatedAt: 0 },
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
        state.updateMode = readStr("updateMode", "manual_only") || "manual_only";
        state.visualMode = readStr("visualMode", "tiered") || "tiered";
        state.rulesUrl = readStr("rulesUrl", "");
        state.modelRepo = readStr("modelRepo", "");
        state.datasetRepo = readStr("datasetRepo", "");
        state.jiebaWasmUrl = readStr("jiebaWasmUrl", "");
        const rawDebug = map.has("debugMode")
          ? map.get("debugMode")
          : typeof GM_getValue === "function"
          ? GM_getValue("debugMode", false)
          : false;
        state.debugMode = Boolean(rawDebug);
        const rawBottom = map.has("fabBottom")
          ? Number(map.get("fabBottom"))
          : typeof GM_getValue === "function"
          ? Number(GM_getValue("fabBottom", 84))
          : 84;
        if (Number.isFinite(rawBottom) && rawBottom >= 20 && rawBottom <= 600) {
          state.fabBottom = rawBottom;
        }
      } catch (_) {}
      engine.updateMode = state.updateMode;

      try {
        const entries = await idb.getAll("local_pool_store");
        engine.loadPersistedLocalEntries(entries);
      } catch (_) {}

      // Step 1: Hydrate synchronously from IndexedDB caches
      try {
        const [cachedRules, cachedJieba, cachedModel, cachedPool] = await Promise.all([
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
        if (cachedPool && cachedPool.metadataJson && cachedPool.poolBuffer && cachedPool.datasetRepo === desiredDatasetRepo) {
          const meta = engine.loadPoolDatasetAssets({
            metadataJson: cachedPool.metadataJson,
            poolSafetensors: cachedPool.poolBuffer,
          });
          state.assets.pool = {
            ready: true,
            status: "缓存就绪",
            detail: `${meta.pool_mode || "full_int8"} (${meta.version || "v2"}) · ${formatSize(cachedPool.sizeBytes || 0)}`,
            updatedAt: cachedPool.updatedAt || 0,
          };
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

    function getCurrentVideoMeta() {
      const init = pageWindow.__INITIAL_STATE__ || {};
      const vd = init.videoData || {};
      const bvidMatch = /\/video\/(BV[0-9A-Za-z]+)/i.exec(location.pathname);
      const bvid = vd.bvid || (bvidMatch ? bvidMatch[1] : "");
      const aid = Number(vd.aid || init.aid || 0);
      const cid = Number(vd.cid || (vd.pages && vd.pages[0] && vd.pages[0].cid) || 0);
      const title = vd.title || document.title.replace(/_哔哩哔哩.*$/, "").trim();
      const desc = vd.desc || "";
      const tags = Array.isArray(init.tags)
        ? init.tags.map((t) => t.tag_name).filter(Boolean)
        : [];
      return { bvid, aid, cid, title, desc, tags };
    }

    function ensureVideoContext() {
      if (!engine.loaded) return null;
      const meta = getCurrentVideoMeta();
      const key = meta.bvid || `aid_${meta.aid}` || "page_default";
      let ctx = state.videoCtxByBvid.get(key);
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

    function scoreOneComment(c) {
      if (!engine.rulesLoaded && !engine.loaded) return null;
      const vInfo = engine.loaded ? ensureVideoContext() : null;
      const ctx = vInfo ? vInfo.ctx : null;
      const sb = engine.scoreComment(c, ctx);
      if (!sb) return null;
      state.scoreMap.set(c.rpid, sb);

      if (sb.autoLearnedEntry) {
        idb.put("local_pool_store", sb.autoLearnedEntry).catch(() => {});
      }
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

    function reScoreAllKnownComments() {
      if (!engine.rulesLoaded && !engine.loaded) return;
      for (const c of state.commentMetaMap.values()) {
        scoreOneComment(c);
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
        state.currentVideoKey = nextKey;
        state.lastUrl = curUrl;
        state.commentMetaMap.clear();
        state.scoreMap.clear();
        state.textLookupMap.clear();
        state.expandedRpids.clear();
        state.videoCtxByBvid.clear();
        state.grayQueueByBvid.clear();
        state.pageStats = { scanned: 0, suspected: 0, collapsed: 0 };
        refreshAllCommentsUI();
      } else if (curUrl !== state.lastUrl) {
        state.lastUrl = curUrl;
      }
    }

    function ingestSingleReplyObj(item, fallbackBvid = "", fallbackAid = 0) {
      checkSpaNavigation();
      if (!item || !item.rpid) return null;
      const vMeta = getCurrentVideoMeta();
      const bvid = fallbackBvid || vMeta.bvid;
      const member = item.member || {};
      const content = item.content || {};
      const rpid = Number(item.rpid);
      const rec = {
        rpid,
        bvid,
        aid: Number(item.oid || fallbackAid || vMeta.aid || 0),
        mid: Number(member.mid || item.mid || 0),
        uname: String(member.uname || ""),
        userLevel: Number((member.level_info && member.level_info.current_level) || 0),
        likeCount: Number(item.like || 0),
        ctime: Number(item.ctime || 0),
        rawContent: String(content.message || ""),
      };
      state.commentMetaMap.set(rpid, rec);
      const fpKey = `${rec.uname}::${rec.rawContent.slice(0, 48).replace(/\s+/g, "")}`;
      state.textLookupMap.set(fpKey, rpid);

      if (engine.rulesLoaded || engine.loaded) {
        scoreOneComment(rec);
      }

      if (Array.isArray(item.replies) && item.replies.length > 0) {
        ingestReplyList(item.replies, bvid, rec.aid);
      }
      return rec;
    }

    function ingestReplyList(replies, fallbackBvid = "", fallbackAid = 0) {
      if (!Array.isArray(replies)) return;
      for (const item of replies) {
        ingestSingleReplyObj(item, fallbackBvid, fallbackAid);
      }
    }

    function isReplyApiUrl(urlStr) {
      if (!urlStr) return false;
      return (
        urlStr.includes("/x/v2/reply/wbi/main") ||
        urlStr.includes("/x/v2/reply/main") ||
        urlStr.includes("/x/v2/reply/wbi/reply") ||
        urlStr.includes("/x/v2/reply/reply") ||
        urlStr.includes("/x/v2/reply/dialog/cursor") ||
        urlStr.includes("/x/v2/reply/detail")
      );
    }

    function handleInterceptedApiPayload(urlStr, jsonData) {
      if (!jsonData || jsonData.code !== 0 || !jsonData.data) return;
      const d = jsonData.data;
      const vMeta = getCurrentVideoMeta();
      if (Array.isArray(d.replies)) ingestReplyList(d.replies, vMeta.bvid, vMeta.aid);
      if (Array.isArray(d.top_replies)) ingestReplyList(d.top_replies, vMeta.bvid, vMeta.aid);
      if (d.top && d.top.upper) ingestReplyList([d.top.upper], vMeta.bvid, vMeta.aid);
      if (d.root) ingestReplyList([d.root], vMeta.bvid, vMeta.aid);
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
        padding: 1px 7px;
        border-radius: 999px;
        font-size: 11px;
        font-weight: 600;
        line-height: 18px;
        vertical-align: middle;
        cursor: help;
        user-select: none;
      }
      .bwf-badge-strict {
        background: rgba(239, 68, 68, 0.14);
        color: #dc2626;
        border: 1px solid rgba(239, 68, 68, 0.35);
      }
      .bwf-badge-suspected {
        background: rgba(245, 158, 11, 0.14);
        color: #d97706;
        border: 1px solid rgba(245, 158, 11, 0.35);
      }
      .bwf-badge-human {
        background: rgba(16, 185, 129, 0.12);
        color: #059669;
        border: 1px solid rgba(16, 185, 129, 0.3);
      }
      .bwf-badge-debug-human {
        background: rgba(148, 163, 184, 0.14);
        color: #64748b;
        border: 1px solid rgba(148, 163, 184, 0.35);
        font-weight: 500;
      }
      .bwf-collapse-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        padding: 5px 10px;
        margin: 4px 0;
        border-radius: 6px;
        background: rgba(239, 68, 68, 0.06);
        border: 1px dashed rgba(239, 68, 68, 0.35);
        color: #7f1d1d;
        font-size: 12px;
      }
      .bwf-collapse-bar.bwf-collapse-bar-expanded {
        background: rgba(148, 163, 184, 0.08);
        border-color: rgba(148, 163, 184, 0.45);
        color: #475569;
      }
      .bwf-collapse-btn, .bwf-fb-btn {
        background: transparent;
        border: 1px solid rgba(148, 163, 184, 0.45);
        border-radius: 4px;
        padding: 1px 6px;
        font-size: 11px;
        color: #64748b;
        cursor: pointer;
        margin-left: 4px;
      }
      .bwf-collapse-btn:hover, .bwf-fb-btn:hover {
        border-color: #00aeec;
        color: #00aeec;
      }
      .bwf-fb-btn.active-ai {
        background: #fee2e2;
        border-color: #ef4444;
        color: #b91c1c;
      }
      .bwf-fb-btn.active-human {
        background: #d1fae5;
        border-color: #10b981;
        color: #047857;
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
          ingestSingleReplyObj(dataObj);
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
      if (!comment || !engine.loaded) return;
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
          } else if (sb.isStrictAi) {
            badge.className = "bwf-badge bwf-badge-strict";
            badge.textContent = state.debugMode
              ? sb.source.startsWith("anchor_")
                ? "规则 AI"
                : `高置信 AI (${pct}%)`
              : sb.source.startsWith("anchor_")
              ? "规则 AI"
              : "高置信 AI";
          } else if (sb.isAi) {
            badge.className = "bwf-badge bwf-badge-suspected";
            badge.textContent = state.debugMode ? `疑似 AI (${pct}%)` : "疑似 AI";
          } else {
            badge.className = "bwf-badge bwf-badge-debug-human";
            badge.textContent = `人类 (${pct}%)`;
          }
          badge.title = state.debugMode
            ? [
                `来源: ${sb.source}${sb.matchedRule ? " | 规则: " + sb.matchedRule : ""}`,
                `分词: ${engine.jiebaReady ? "jieba-wasm" : "RMM 回退"}`,
                `综合概率: ${pct}%`,
                `句式对比 Δ_struct: ${sb.deltaStruct}`,
                `内容对比 Δ_content: ${sb.deltaContent}`,
                `修辞 s_rhetoric: ${sb.sRhetoric} | 标点 s_punct: ${sb.sPunct}`,
                `标题相关度 s_meta: ${sb.sMeta}` +
                  (sb.hasSubtitle ? ` | 字幕相关度 s_sub: ${sb.sSubGlobal}` : ""),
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

          const txt = bar.querySelector(".bwf-collapse-text");
          const toggleBtn = bar.querySelector(".bwf-toggle-collapse");
          const pct = (sb.prob * 100).toFixed(1);
          const detailSuffix = state.debugMode
            ? sb.source.startsWith("anchor_")
              ? ` · 命中规则: ${sb.source}`
              : ` · 置信度 ${pct}% (Δs=${sb.deltaStruct}, rhet=${sb.sRhetoric})`
            : "";

          if (isCollapsed) {
            bodyEl.classList.add("bwf-hidden-content");
            bar.classList.remove("bwf-collapse-bar-expanded");
            const nextTxt = `已折叠疑似 AI 评论${detailSuffix}`;
            if (txt && txt.textContent !== nextTxt) txt.textContent = nextTxt;
            if (toggleBtn && toggleBtn.textContent !== "展开") toggleBtn.textContent = "展开";
          } else {
            bodyEl.classList.remove("bwf-hidden-content");
            bar.classList.add("bwf-collapse-bar-expanded");
            const nextTxt = `已展开疑似 AI 评论${detailSuffix}`;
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
      for (const sb of state.scoreMap.values()) {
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
    function refreshPanelUI() {
      if (!panelHost || !panelHost.shadowRoot) return;
      const sr = panelHost.shadowRoot;
      const fab = sr.querySelector("#bwf-toggle");
      if (fab) {
        fab.style.bottom = `${state.fabBottom}px`;
      }
      const drawer = sr.querySelector(".bwf-drawer");
      if (!drawer) return;
      drawer.style.display = state.panelOpen ? "block" : "none";
      drawer.style.bottom = `${Math.min(520, state.fabBottom + 42)}px`;

      const statusEl = sr.querySelector("#bwf-status");
      if (statusEl) {
        const cv = (engine.meta && engine.meta.cv_metrics) || {};
        const modeLabel = engine.loaded
          ? `<b style="color:#10b981">规则与向量模型已就绪</b>`
          : `<b style="color:#0284c7">规则匹配已启用（等待加载模型）</b>`;
        const rowBadge = (a, label) => {
          const color = a.ready ? "#059669" : "#d97706";
          const det = a.detail ? ` <span style="color:#64748b">(${a.detail})</span>` : "";
          return `<div>• ${label}: <b style="color:${color}">${a.status}</b>${det}</div>`;
        };
        const poolSummary = engine.dataLoaded
          ? `样本库: ${engine.nPos}+${engine.nNeg} 条 | 5 折 AUC: ${cv.roc_auc || "-"} | 本地补充: +${engine.localPosPool.length}/-${engine.localNegPool.length} · 标注 <b>${engine.manualOverrides.size}</b> 条`
          : `本地补充: +${engine.localPosPool.length}/-${engine.localNegPool.length} · 手动标注 <b>${engine.manualOverrides.size}</b> 条`;
        statusEl.innerHTML =
          `<div style="margin-bottom:4px">状态: ${modeLabel}${state.syncingAssets ? " · 同步中" : ""}</div>` +
          rowBadge(state.assets.rules, "锚点规则 anchor_rules.json") +
          rowBadge(state.assets.jieba, "分词模块 jieba-wasm") +
          rowBadge(state.assets.model, "词向量模型 ritrieve-zh-v1-m2v") +
          rowBadge(state.assets.pool, "特征库 pool.safetensors") +
          `<div style="margin-top:4px;color:#475569">${poolSummary}</div>`;
      }
      const statsEl = sr.querySelector("#bwf-page-stats");
      if (statsEl) {
        const st = state.pageStats || { scanned: 0, suspected: 0, collapsed: 0 };
        statsEl.textContent = `本页统计: 已扫描 ${st.scanned} | 疑似 AI ${st.suspected} | 已折叠 ${st.collapsed}`;
      }
      const rulesInp = sr.querySelector("#bwf-src-rules");
      if (rulesInp && document.activeElement !== rulesInp) rulesInp.value = state.rulesUrl;
      const modelInp = sr.querySelector("#bwf-src-model");
      if (modelInp && document.activeElement !== modelInp) modelInp.value = state.modelRepo;
      const dsInp = sr.querySelector("#bwf-src-dataset");
      if (dsInp && document.activeElement !== dsInp) dsInp.value = state.datasetRepo;
      const wasmInp = sr.querySelector("#bwf-src-wasm");
      if (wasmInp && document.activeElement !== wasmInp) wasmInp.value = state.jiebaWasmUrl;

      for (const r of sr.querySelectorAll("input[name='bwf_update_mode']")) {
        r.checked = r.value === state.updateMode;
      }
      for (const r of sr.querySelectorAll("input[name='bwf_visual_mode']")) {
        r.checked = r.value === state.visualMode;
      }
      const dbgChk = sr.querySelector("#bwf-debug-mode");
      if (dbgChk) dbgChk.checked = Boolean(state.debugMode);
    }

    function mountControlPanel() {
      if (panelHost || !document.body) return;
      panelHost = document.createElement("div");
      panelHost.id = "bili-whale-filter-host";
      const sr = panelHost.attachShadow({ mode: "open" });
      sr.innerHTML = `
        <style>
          .bwf-fab {
            position: fixed; right: 68px; bottom: ${state.fabBottom}px; z-index: 99999;
            background: #0f172a; color: #f8fafc; border: 1px solid #334155;
            border-radius: 999px; padding: 8px 14px; font-size: 12px; font-weight: 600;
            cursor: grab; box-shadow: 0 6px 18px rgba(0,0,0,0.22); touch-action: none; user-select: none;
          }
          .bwf-fab:hover { background: #1e293b; border-color: #00aeec; }
          .bwf-drawer {
            display: none; position: fixed; right: 68px; bottom: ${Math.min(520, state.fabBottom + 42)}px; z-index: 99999;
            width: 360px; max-height: 76vh; overflow-y: auto;
            background: #ffffff; color: #1e293b; border: 1px solid #cbd5e1;
            border-radius: 12px; padding: 14px; font-size: 12px;
            box-shadow: 0 12px 32px rgba(15, 23, 42, 0.22); font-family: system-ui, sans-serif;
          }
          .bwf-title { font-size: 14px; font-weight: 700; margin-bottom: 8px; display: flex; justify-content: space-between; align-items: center; }
          .bwf-box { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 8px 10px; margin-bottom: 10px; line-height: 1.6; }
          .bwf-btn { padding: 5px 10px; border-radius: 6px; border: 1px solid #cbd5e1; background: #fff; cursor: pointer; font-size: 12px; }
          .bwf-btn-primary { background: #00aeec; color: #fff; border-color: #00aeec; }
          .bwf-row { display: flex; gap: 6px; align-items: center; margin-top: 6px; flex-wrap: wrap; }
          .bwf-input { flex: 1; min-width: 140px; padding: 5px 8px; border: 1px solid #cbd5e1; border-radius: 6px; font-size: 12px; }
          label.bwf-opt { display: block; margin: 3px 0; cursor: pointer; }
        </style>
        <button class="bwf-fab" id="bwf-toggle" title="点击打开面板，可上下拖拽调整高度">AI净网</button>
        <div class="bwf-drawer">
          <div class="bwf-title">
            <span>Bilibili Whale Filter</span>
            <button class="bwf-btn" id="bwf-close">关闭</button>
          </div>
          <div class="bwf-box" id="bwf-status">初始化中...</div>
          <div class="bwf-box" id="bwf-page-stats">本页统计: 已扫描 0 | 疑似 AI 0 | 已折叠 0</div>
          <div class="bwf-box">
            <b>1. 本地资源缓存 (IndexedDB)</b>
            <div class="bwf-row">
              <button class="bwf-btn bwf-btn-primary" id="bwf-sync-btn">检查更新</button>
              <button class="bwf-btn" id="bwf-clear-cache-btn" style="color:#dc2626">清除缓存</button>
            </div>
            <details style="margin-top:8px">
              <summary style="cursor:pointer;color:#475569;font-weight:600">数据源配置与本地导入</summary>
              <div style="margin-top:6px;display:flex;flex-direction:column;gap:5px">
                <input class="bwf-input" id="bwf-src-rules" placeholder="自定义规则 URL（留空使用默认源）" />
                <input class="bwf-input" id="bwf-src-model" placeholder="词向量模型 HF Repo (${DEFAULT_BASE_MODEL_REPO})" />
                <input class="bwf-input" id="bwf-src-dataset" placeholder="特征库 HF Repo (${DEFAULT_DATASET_REPO})" />
                <input class="bwf-input" id="bwf-src-wasm" placeholder="自定义 jieba-wasm URL（留空使用默认源）" />
                <div class="bwf-row">
                  <button class="bwf-btn" id="bwf-save-src-btn">保存并同步</button>
                  <button class="bwf-btn" id="bwf-reset-src-btn">恢复默认</button>
                  <input type="file" id="bwf-file-input" accept=".json,.safetensors,.wasm" multiple style="display:none" />
                  <button class="bwf-btn" id="bwf-import-btn">导入本地文件</button>
                </div>
              </div>
            </details>
          </div>
          <div class="bwf-box">
            <b>2. 本地样本池更新</b>
            <label class="bwf-opt"><input type="radio" name="bwf_update_mode" value="manual_only" /> 仅手动标注时更新（默认）</label>
            <label class="bwf-opt"><input type="radio" name="bwf_update_mode" value="auto_and_manual" /> 自动规则学习 + 手动标注</label>
            <label class="bwf-opt"><input type="radio" name="bwf_update_mode" value="readonly" /> 仅使用远程特征库（只读）</label>
          </div>
          <div class="bwf-box">
            <b>3. 评论显示方式</b>
            <label class="bwf-opt"><input type="radio" name="bwf_visual_mode" value="tiered" /> 分级处理：高置信折叠，疑似仅打标</label>
            <label class="bwf-opt"><input type="radio" name="bwf_visual_mode" value="badge_only" /> 全部只打标不折叠</label>
            <label class="bwf-opt"><input type="radio" name="bwf_visual_mode" value="hide_all" /> 疑似也全部折叠</label>
            <label class="bwf-opt" style="margin-top:6px;padding-top:6px;border-top:1px solid #e2e8f0">
              <input type="checkbox" id="bwf-debug-mode" /> 调试模式（显示得分详情与标注按钮）
            </label>
          </div>
          <div class="bwf-box">
            <b>4. 标注导出与清理</b>
            <div class="bwf-row">
              <button class="bwf-btn" id="bwf-exp-json">导出 JSON</button>
              <button class="bwf-btn" id="bwf-exp-csv">导出 CSV</button>
              <button class="bwf-btn" id="bwf-clear-pool" style="color:#dc2626">清空本地标注</button>
            </div>
          </div>
        </div>
      `;

      const fabBtn = sr.querySelector("#bwf-toggle");
      let fabDragging = false;
      let fabDraggedMoved = false;
      let dragStartY = 0;
      let dragStartBottom = state.fabBottom;

      fabBtn.addEventListener("pointerdown", (e) => {
        if (e.button !== 0) return;
        fabDragging = true;
        fabDraggedMoved = false;
        dragStartY = e.clientY;
        dragStartBottom = state.fabBottom;
        if (typeof fabBtn.setPointerCapture === "function") {
          try {
            fabBtn.setPointerCapture(e.pointerId);
          } catch (_) {}
        }
      });
      fabBtn.addEventListener("pointermove", (e) => {
        if (!fabDragging) return;
        const dy = e.clientY - dragStartY;
        if (Math.abs(dy) > 5) fabDraggedMoved = true;
        if (fabDraggedMoved) {
          const maxBottom = Math.max(120, (window.innerHeight || 720) - 60);
          state.fabBottom = Math.max(20, Math.min(maxBottom, Math.round(dragStartBottom - dy)));
          fabBtn.style.bottom = `${state.fabBottom}px`;
          const drawer = sr.querySelector(".bwf-drawer");
          if (drawer) drawer.style.bottom = `${Math.min(520, state.fabBottom + 42)}px`;
        }
      });
      const finishFabDrag = () => {
        if (!fabDragging) return;
        fabDragging = false;
        if (fabDraggedMoved) {
          saveSetting("fabBottom", state.fabBottom);
        }
      };
      fabBtn.addEventListener("pointerup", finishFabDrag);
      fabBtn.addEventListener("pointercancel", finishFabDrag);

      fabBtn.onclick = () => {
        if (fabDraggedMoved) {
          fabDraggedMoved = false;
          return;
        }
        state.panelOpen = !state.panelOpen;
        refreshPanelUI();
      };
      sr.querySelector("#bwf-close").onclick = () => {
        state.panelOpen = false;
        refreshPanelUI();
      };

      sr.querySelector("#bwf-sync-btn").onclick = async () => {
        await syncAllAssets(true);
      };
      sr.querySelector("#bwf-clear-cache-btn").onclick = async () => {
        if (!confirm("确认清除缓存的规则、WASM、模型与特征库？")) return;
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
            alert("文件已暂存：请同时导入 tokenizer.json + model.safetensors 或 metadata.json + pool.safetensors");
          }
        } catch (err) {
          alert(`本地文件导入失败: ${err.message}`);
        } finally {
          fileInp.value = "";
        }
      };

      for (const r of sr.querySelectorAll("input[name='bwf_update_mode']")) {
        r.onchange = () => {
          state.updateMode = r.value;
          engine.updateMode = r.value;
          saveSetting("updateMode", r.value);
        };
      }
      for (const r of sr.querySelectorAll("input[name='bwf_visual_mode']")) {
        r.onchange = () => {
          state.visualMode = r.value;
          saveSetting("visualMode", r.value);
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
        if (!confirm("确认清空本地保存的补充样本与手动标注？")) return;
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
        state.panelOpen = !state.panelOpen;
        mountControlPanel();
        refreshPanelUI();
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
  };
});
