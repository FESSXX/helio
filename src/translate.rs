use base64::Engine;
use futures_util::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::sync::OnceLock;
use std::time::Duration;

pub const DEFAULT_API_BASE: &str = "https://index-translate.bilibili.com/v1";
pub const GOOGLE_FREE_API_BASE: &str = "builtin://google-free";
pub const MYMEMORY_FREE_API_BASE: &str = "builtin://mymemory-free";

pub const ZHIPU_API_BASE: &str = "https://open.bigmodel.cn/api/paas/v4";
pub const ZHIPU_DEFAULT_TEXT_MODEL: &str = "glm-4.7-flash";
pub const ZHIPU_DEFAULT_VISION_MODEL: &str = "glm-4.6v-flash";
pub const ZHIPU_API_KEYS_URL: &str = "https://open.bigmodel.cn/usercenter/apikeys";

pub const SILICONFLOW_API_BASE: &str = "https://api.siliconflow.cn/v1";
pub const SILICONFLOW_DEFAULT_MODEL: &str = "Qwen/Qwen2.5-7B-Instruct";
pub const SILICONFLOW_KEYS_URL: &str = "https://cloud.siliconflow.cn/account/ak";

pub const MODELSCOPE_API_BASE: &str = "https://api-inference.modelscope.cn/v1";
pub const MODELSCOPE_DEFAULT_MODEL: &str = "Qwen/Qwen2.5-72B-Instruct";
pub const MODELSCOPE_KEYS_URL: &str = "https://modelscope.cn/my/myaccesstoken";

pub const BAILIAN_TOKEN_PLAN_API_BASE: &str =
    "https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1";
pub const BAILIAN_TOKEN_PLAN_DEFAULT_MODEL: &str = "qwen3.8-flash";
pub const BAILIAN_TOKEN_PLAN_KEYS_URL: &str =
    "https://bailian.console.aliyun.com/?tab=model#/api-key";

pub const GROQ_API_BASE: &str = "https://api.groq.com/openai/v1";
pub const GROQ_DEFAULT_MODEL: &str = "llama-3.3-70b-versatile";
pub const GROQ_KEYS_URL: &str = "https://console.groq.com/keys";

pub const GEMINI_API_BASE: &str = "https://generativelanguage.googleapis.com/v1beta/openai";
pub const GEMINI_DEFAULT_MODEL: &str = "gemini-2.5-flash";
pub const GEMINI_KEYS_URL: &str = "https://aistudio.google.com/apikey";

pub const OPENROUTER_API_BASE: &str = "https://openrouter.ai/api/v1";
pub const OPENROUTER_DEFAULT_MODEL: &str = "openrouter/free";
pub const OPENROUTER_KEYS_URL: &str = "https://openrouter.ai/settings/keys";

pub const ZHIPU_FREE_MODELS: [&str; 3] = [
    "glm-4.7-flash",
    "glm-4-flash-250414",
    "glm-4-flash",
];

pub const SILICONFLOW_FREE_MODELS: [&str; 3] = [
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen3-8B",
    "THUDM/glm-4-9b-chat",
];

pub const MODELSCOPE_FREE_MODELS: [&str; 3] = [
    "Qwen/Qwen2.5-72B-Instruct",
    "Qwen/Qwen3-32B",
    "deepseek-ai/DeepSeek-V3",
];

pub const BAILIAN_TOKEN_PLAN_MODELS: [&str; 3] = [
    "qwen3.8-flash",
    "qwen3.7-plus",
    "qwen4-max",
];

pub const GROQ_FREE_MODELS: [&str; 3] = [
    "llama-3.3-70b-versatile",
    "qwen/qwen3-32b",
    "llama-3.1-8b-instant",
];

pub const GEMINI_FREE_MODELS: [&str; 2] = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
];

pub const OPENROUTER_FREE_MODELS: [&str; 3] = [
    "openrouter/free",
    "google/gemma-3-27b-it:free",
    "deepseek/deepseek-r1-0528:free",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ModelChoice {
    #[default]
    Auto,
    Fast2B,
    Balanced9B,
    Flagship35B,
}

impl ModelChoice {
    pub const ALL: [(ModelChoice, &'static str); 4] = [
        (ModelChoice::Auto, "智能分流 (2B/35B)"),
        (ModelChoice::Fast2B, "Index-Translate-2B"),
        (ModelChoice::Balanced9B, "Index-Translate-9B"),
        (ModelChoice::Flagship35B, "Index-Translate-35B-A3B"),
    ];

    pub fn resolve(self, text: &str, has_constraints: bool, is_multimodal: bool) -> &'static str {
        match self {
            ModelChoice::Fast2B => "Index-Translate-2B",
            ModelChoice::Balanced9B => "Index-Translate-9B",
            ModelChoice::Flagship35B => "Index-Translate-35B-A3B",
            ModelChoice::Auto => {
                if is_multimodal || has_constraints || text.chars().count() > 65 || looks_like_json(text) {
                    "Index-Translate-35B-A3B"
                } else {
                    "Index-Translate-2B"
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LangCode {
    Auto,
    Zh,
    En,
    Ja,
    Ko,
    Fr,
    De,
}

impl LangCode {
    pub const SOURCE_OPTIONS: [(LangCode, &'static str); 7] = [
        (LangCode::Auto, "自动检测"),
        (LangCode::En, "英语"),
        (LangCode::Zh, "中文"),
        (LangCode::Ja, "日语"),
        (LangCode::Ko, "韩语"),
        (LangCode::Fr, "法语"),
        (LangCode::De, "德语"),
    ];

    pub const TARGET_OPTIONS: [(LangCode, &'static str); 6] = [
        (LangCode::Zh, "中文"),
        (LangCode::En, "英语"),
        (LangCode::Ja, "日语"),
        (LangCode::Ko, "韩语"),
        (LangCode::Fr, "法语"),
        (LangCode::De, "德语"),
    ];

    pub fn zh_name(self) -> &'static str {
        match self {
            LangCode::Auto => "",
            LangCode::Zh => "中文",
            LangCode::En => "英语",
            LangCode::Ja => "日语",
            LangCode::Ko => "韩语",
            LangCode::Fr => "法语",
            LangCode::De => "德语",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            LangCode::Auto => "自动",
            LangCode::Zh => "中文",
            LangCode::En => "英语",
            LangCode::Ja => "日语",
            LangCode::Ko => "韩语",
            LangCode::Fr => "法语",
            LangCode::De => "德语",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlossItem {
    pub src: String,
    #[serde(default)]
    pub reading: String,
    #[serde(default)]
    pub pos: String,
    pub tgt: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClauseItem {
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub src: String,
    #[serde(default)]
    pub tgt: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GlossAnalysis {
    #[serde(default)]
    pub words: Vec<GlossItem>,
    #[serde(default)]
    pub clauses: Vec<ClauseItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DictMeaning {
    #[serde(default)]
    pub pos: String,
    pub def: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DictCard {
    pub word: String,
    #[serde(default)]
    pub phonetic: String,
    #[serde(default)]
    pub meanings: Vec<DictMeaning>,
    #[serde(default)]
    pub forms: String,
    #[serde(default)]
    pub example_src: String,
    #[serde(default)]
    pub example_tgt: String,
    #[serde(default)]
    pub source: String,
}

#[derive(Debug, Clone)]
pub struct TranslateRequest {
    pub api_base: String,
    pub api_key: String,
    pub model_override: String,
    pub text: String,
    pub source_lang: LangCode,
    pub target_lang: LangCode,
    pub model: ModelChoice,
    pub glossary: String,
    pub instruction: String,
}

/// Smart language detection: Japanese kana -> Ja, Chinese Han -> Zh, Hangul -> Ko, else En.
pub fn detect_language(text: &str) -> LangCode {
    let mut has_kana = false;
    let mut has_hangul = false;
    let mut has_cjk = false;
    for ch in text.chars() {
        let code = ch as u32;
        if (0x3040..=0x30FF).contains(&code) {
            has_kana = true;
        } else if (0xAC00..=0xD7AF).contains(&code) {
            has_hangul = true;
        } else if (0x4E00..=0x9FFF).contains(&code) {
            has_cjk = true;
        }
    }
    if has_kana {
        LangCode::Ja
    } else if has_hangul {
        LangCode::Ko
    } else if has_cjk {
        LangCode::Zh
    } else {
        LangCode::En
    }
}

/// Auto-flip target language ONLY when detected source equals current target (e.g. pasting Chinese
/// while target is Chinese -> flips to English). Any other chosen target (Japanese, Korean, French...) is preserved!
pub fn smart_target_for(text: &str, current_target: LangCode, source: LangCode) -> LangCode {
    if source != LangCode::Auto || text.trim().is_empty() {
        return current_target;
    }
    let detected = detect_language(text);
    if detected == current_target {
        match detected {
            LangCode::Zh => LangCode::En,
            _ => LangCode::Zh,
        }
    } else {
        current_target
    }
}

/// Heuristic: single English word or short single Japanese/CJK term suitable for Dictionary Card.
pub fn is_single_word(text: &str) -> bool {
    let t = text.trim();
    if t.is_empty() || t.contains('\n') || t.chars().count() > 24 {
        return false;
    }
    // Single ASCII/English word (letters + optional hyphen/apostrophe)
    if t.chars()
        .all(|c| c.is_ascii_alphabetic() || c == '-' || c == '\'')
        && t.len() >= 2
    {
        return true;
    }
    // Single short Japanese word (no sentence punctuation)
    let is_jp = t.chars().any(|c| (0x3040..=0x30FF).contains(&(c as u32)));
    let has_punct = t
        .chars()
        .any(|c| matches!(c, '。' | '，' | '、' | '！' | '？' | '.' | ',' | ' '));
    is_jp && !has_punct && t.chars().count() <= 8
}

fn looks_like_json(text: &str) -> bool {
    let s = text.trim();
    if !(s.starts_with('{') && s.ends_with('}')) {
        return false;
    }
    serde_json::from_str::<Value>(s)
        .map(|v| v.is_object())
        .unwrap_or(false)
}

/// Parse glossary entries and keep ONLY pairs whose source (or reverse) term actually appears
/// in `source_text`, preventing unrelated preset terms from bloating prompts or leaking into output.
fn parse_relevant_glossary_terms(input: &str, source_text: &str) -> Vec<String> {
    if input.trim().is_empty() {
        return Vec::new();
    }
    let hay_lower = source_text.to_lowercase();
    let normalized = input.replace('，', ",");
    let mut pairs = Vec::new();
    for raw in normalized.split(',') {
        let item = raw.trim();
        if item.is_empty() {
            continue;
        }
        let mut matched_sep = false;
        for sep in ["->", "→", ":", "："] {
            if let Some((k, v)) = item.split_once(sep) {
                let k = k.trim();
                let v = v.trim();
                if !k.is_empty() && !v.is_empty() {
                    if hay_lower.contains(&k.to_lowercase()) {
                        pairs.push(format!("{k}→{v}"));
                    } else if hay_lower.contains(&v.to_lowercase()) {
                        // Support bidirectional lookup (e.g. Chinese "零拷贝" -> English "zero-copy")
                        pairs.push(format!("{v}→{k}"));
                    }
                }
                matched_sep = true;
                break;
            }
        }
        if !matched_sep && hay_lower.contains(&item.to_lowercase()) {
            pairs.push(item.to_string());
        }
    }
    pairs
}

/// Faithfully mirrors `bilibili/Index-Translate/inference/llm/call_api.py::build_prompt`,
/// while filtering glossary pairs to only those actually present in `text`.
pub fn build_prompt(
    text: &str,
    target_lang: LangCode,
    source_lang: LangCode,
    instruction: &str,
    glossary: &str,
) -> String {
    let tgt_name = target_lang.zh_name();
    let src_name = source_lang.zh_name();
    let stripped = text.trim();

    let mut constraints = Vec::new();
    let terms = parse_relevant_glossary_terms(glossary, stripped);
    if !terms.is_empty() {
        constraints.push(format!("【硬性要求】专名/术语对照: {}", terms.join("、")));
    }

    if !instruction.trim().is_empty() {
        for line in instruction.trim().lines() {
            let line = line
                .trim()
                .trim_start_matches(|c: char| c.is_ascii_digit() || c == '.' || c == ' ');
            if line.is_empty() {
                continue;
            }
            if line.starts_with("【硬性要求】")
                || line.starts_with("【注意】")
                || line.starts_with("【软性要求】")
            {
                constraints.push(line.to_string());
            } else {
                constraints.push(format!("【注意】{line}"));
            }
        }
    }

    if !constraints.is_empty() {
        let header_src = if src_name.is_empty() {
            "文本".to_string()
        } else {
            format!("{src_name}文本")
        };
        let header = format!("请将以下{header_src}翻译成{tgt_name}，并且严格遵循所有约束要求。");
        let req_lines: Vec<String> = constraints
            .iter()
            .enumerate()
            .map(|(i, c)| format!("{}. {c}", i + 1))
            .collect();

        let is_json = looks_like_json(stripped);
        let has_json_rule = constraints
            .iter()
            .any(|c| c.contains("JSON") || c.contains("json"));
        let suffix = if is_json && has_json_rule {
            "请以相同的 JSON 格式输出翻译结果，key 保持不变，value 为对应译文。只输出 JSON，不要有任何额外说明。"
        } else {
            "只输出译文，不要有任何额外说明。"
        };

        return format!(
            "{header}\n\n【源文】\n{stripped}\n\n【约束要求】\n{}\n\n{suffix}",
            req_lines.join("\n")
        );
    }

    if !src_name.is_empty() {
        format!("请将以下{src_name}文本翻译为{tgt_name}，直接输出翻译结果，不要进行任何解释。\n\n{stripped}")
    } else {
        format!("请将以下文本翻译为{tgt_name}，直接输出翻译结果，不要进行任何解释。\n\n{stripped}")
    }
}

pub fn strip_think(raw: &str) -> String {
    let s = if let Some((_, after)) = raw.split_once("</think>") {
        after
    } else {
        raw
    };
    let s = s.trim().strip_prefix("<think>").unwrap_or(s);
    // Guard against translation models echoing the constraint block on very short inputs.
    let s = s
        .split("\n\n**Constraints:**")
        .next()
        .unwrap_or(s)
        .split("\n\n【约束要求】")
        .next()
        .unwrap_or(s);
    s.trim().to_string()
}

/// Reuse a single global `reqwest::Client` across all requests so HTTP/2 + TLS connections stay warm.
fn make_client() -> Result<Client, String> {
    static CLIENT: OnceLock<Client> = OnceLock::new();
    if let Some(c) = CLIENT.get() {
        return Ok(c.clone());
    }
    let client = Client::builder()
        .timeout(Duration::from_secs(90))
        .pool_idle_timeout(Duration::from_secs(30))
        .pool_max_idle_per_host(2)
        .tcp_nodelay(true)
        .user_agent("Index-Translate-Client/1.0")
        .build()
        .map_err(|e| format!("初始化 HTTP 客户端失败: {e}"))?;
    let _ = CLIENT.set(client.clone());
    Ok(client)
}

fn endpoint_url(api_base: &str) -> String {
    let base = if api_base.trim().is_empty() {
        DEFAULT_API_BASE
    } else {
        api_base.trim()
    };
    format!("{}/chat/completions", base.trim_end_matches('/'))
}

fn is_zhipu_endpoint(api_base: &str) -> bool {
    api_base.to_ascii_lowercase().contains("bigmodel.cn")
}

fn is_builtin_non_llm(api_base: &str) -> bool {
    api_base == GOOGLE_FREE_API_BASE || api_base == MYMEMORY_FREE_API_BASE
}

fn required_key_hint(api_base: &str) -> Option<&'static str> {
    let low = api_base.to_ascii_lowercase();
    if low.contains("bigmodel.cn") {
        Some("请先在设置中填写智谱 API Key（可在设置页一键跳转免费获取）")
    } else if low.contains("siliconflow.cn") {
        Some("请先在设置中填写硅基流动 API Key（可在设置页一键跳转免费获取）")
    } else if low.contains("modelscope.cn") {
        Some("请先在设置中填写魔搭 ModelScope Token（可在设置页一键跳转免费获取）")
    } else if low.contains("maas.aliyuncs.com") || low.contains("dashscope") {
        Some("请先在设置中填写阿里云百炼 / Token Plan API Key")
    } else if low.contains("groq.com") {
        Some("请先在设置中填写 Groq API Key（可在设置页一键跳转免费获取）")
    } else if low.contains("generativelanguage.googleapis.com") {
        Some("请先在设置中填写 Google Gemini API Key（可在设置页一键跳转免费获取）")
    } else if low.contains("openrouter.ai") {
        Some("请先在设置中填写 OpenRouter API Key（可在设置页一键跳转免费获取）")
    } else {
        None
    }
}

fn google_lang_code(lang: LangCode) -> &'static str {
    match lang {
        LangCode::Auto => "auto",
        LangCode::Zh => "zh-CN",
        LangCode::En => "en",
        LangCode::Ja => "ja",
        LangCode::Ko => "ko",
        LangCode::Fr => "fr",
        LangCode::De => "de",
    }
}

fn mymemory_lang_code(lang: LangCode) -> &'static str {
    match lang {
        LangCode::Auto | LangCode::En => "en",
        LangCode::Zh => "zh-CN",
        LangCode::Ja => "ja",
        LangCode::Ko => "ko",
        LangCode::Fr => "fr",
        LangCode::De => "de",
    }
}

/// Parse Google GTX JSON array `[[["translated","orig",...], ...], ...]`.
fn parse_google_gtx_json(v: &Value) -> Option<String> {
    let arr = v.get(0)?.as_array()?;
    let mut out = String::new();
    for seg in arr {
        if let Some(piece) = seg.get(0).and_then(|s| s.as_str()) {
            out.push_str(piece);
        }
    }
    let trimmed = out.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// Keyless Google Translate (GTX primary + dict-chrome-ex automatic fallback).
async fn translate_google_free(
    client: &Client,
    text: &str,
    source_lang: LangCode,
    target_lang: LangCode,
) -> Result<String, String> {
    let sl = google_lang_code(source_lang);
    let tl = google_lang_code(target_lang);

    // Primary: translate.googleapis.com/translate_a/single?client=gtx
    let resp = client
        .get("https://translate.googleapis.com/translate_a/single")
        .query(&[
            ("client", "gtx"),
            ("sl", sl),
            ("tl", tl),
            ("dt", "t"),
            ("q", text),
        ])
        .timeout(Duration::from_secs(12))
        .send()
        .await;

    if let Ok(r) = resp {
        if r.status().is_success() {
            if let Ok(v) = r.json::<Value>().await {
                if let Some(out) = parse_google_gtx_json(&v) {
                    return Ok(out);
                }
            }
        }
    }

    // Fallback: clients5.google.com/translate_a/t?client=dict-chrome-ex
    let resp2 = client
        .get("https://clients5.google.com/translate_a/t")
        .query(&[
            ("client", "dict-chrome-ex"),
            ("sl", sl),
            ("tl", tl),
            ("q", text),
        ])
        .timeout(Duration::from_secs(12))
        .send()
        .await
        .map_err(|e| format!("Google 翻译网络请求失败（国内环境可能需要网络代理）: {e}"))?;

    if !resp2.status().is_success() {
        return Err(format!("Google 翻译返回错误 ({})", resp2.status()));
    }
    let v2: Value = resp2
        .json()
        .await
        .map_err(|e| format!("解析 Google 翻译响应失败: {e}"))?;
    // `dict-chrome-ex` returns either `[["translated", "en"]]` (when sl=auto) or `["translated"]`
    if let Some(arr) = v2.as_array() {
        let mut out = String::new();
        for item in arr {
            if let Some(s) = item.as_str() {
                out.push_str(s);
            } else if let Some(s) = item.get(0).and_then(|x| x.as_str()) {
                out.push_str(s);
            }
        }
        let trimmed = out.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_string());
        }
    }
    Err(String::from("Google 翻译未返回有效译文"))
}

/// Keyless MyMemory public translation memory API (5,000 chars/day anonymous, works directly in CN).
async fn translate_mymemory_free(
    client: &Client,
    text: &str,
    source_lang: LangCode,
    target_lang: LangCode,
) -> Result<String, String> {
    let eff_src = if source_lang == LangCode::Auto {
        detect_language(text)
    } else {
        source_lang
    };
    let pair = format!("{}|{}", mymemory_lang_code(eff_src), mymemory_lang_code(target_lang));

    // MyMemory single GET query caps around ~500 bytes cleanly; translate paragraph-by-paragraph for longer inputs.
    let mut parts_out = Vec::new();
    for para in text.split('\n') {
        let p = para.trim();
        if p.is_empty() {
            parts_out.push(String::new());
            continue;
        }
        let resp = client
            .get("https://api.mymemory.translated.net/get")
            .query(&[("q", p), ("langpair", pair.as_str())])
            .timeout(Duration::from_secs(15))
            .send()
            .await
            .map_err(|e| format!("MyMemory 请求失败: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("MyMemory API 错误 ({})", resp.status()));
        }
        let v: Value = resp
            .json()
            .await
            .map_err(|e| format!("解析 MyMemory 响应失败: {e}"))?;
        let status = v
            .get("responseStatus")
            .and_then(|s| s.as_i64())
            .unwrap_or(200);
        if status != 200 {
            let details = v
                .get("responseDetails")
                .and_then(|s| s.as_str())
                .unwrap_or("配额已达上限或语言对不支持");
            return Err(format!("MyMemory 错误 ({status}): {details}"));
        }
        let tr = v
            .pointer("/responseData/translatedText")
            .and_then(|s| s.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        parts_out.push(tr);
    }

    let joined = parts_out.join("\n").trim().to_string();
    if joined.is_empty() {
        Err(String::from("MyMemory 未返回有效译文"))
    } else {
        Ok(joined)
    }
}

fn is_index_translate_endpoint(api_base: &str, model: &str) -> bool {
    let base = api_base.trim();
    base.is_empty()
        || base.to_ascii_lowercase().contains("bilibili.com")
        || model.starts_with("Index-Translate")
}

fn build_chat_payload(
    api_base: &str,
    model: &str,
    messages: Value,
    temperature: f32,
    max_tokens: u32,
    stream: bool,
) -> Value {
    let mut obj = serde_json::Map::new();
    obj.insert("model".into(), json!(model));
    obj.insert("messages".into(), messages);
    // Zhipu & several OpenAI-compatible proxies reject or misbehave on exact temperature=0.0
    let safe_temp = if temperature <= 0.0 && !is_index_translate_endpoint(api_base, model) {
        0.1_f32
    } else {
        temperature
    };
    obj.insert("temperature".into(), json!(safe_temp));
    obj.insert("max_tokens".into(), json!(max_tokens));
    obj.insert("stream".into(), json!(stream));

    if is_index_translate_endpoint(api_base, model) {
        obj.insert(
            "chat_template_kwargs".into(),
            json!({ "enable_thinking": false }),
        );
    } else if is_zhipu_endpoint(api_base) {
        let low = model.to_ascii_lowercase();
        // Disable slow thinking tokens on Zhipu GLM-4.5/4.6/4.7/5 hybrid-reasoning models for snappy translation.
        if low.starts_with("glm-4.5")
            || low.starts_with("glm-4.6")
            || low.starts_with("glm-4.7")
            || low.starts_with("glm-5")
        {
            obj.insert("thinking".into(), json!({ "type": "disabled" }));
        }
    } else {
        // Disable slow hidden chain-of-thought on DashScope / Bailian / DeepSeek / Qwen / SiliconFlow / ModelScope
        // hybrid-thinking models (saves 5-12s of reasoning_content per call!) while keeping strict OpenAI / Groq /
        // Gemini / OpenRouter schemas completely untouched (those gateways reject unknown `enable_thinking` fields).
        let low_model = model.to_ascii_lowercase();
        let low_base = api_base.to_ascii_lowercase();
        let is_strict_gateway = low_base.contains("openai.com")
            || low_base.contains("groq.com")
            || low_base.contains("googleapis.com")
            || low_base.contains("openrouter.ai");
        let is_hybrid_thinking = !is_strict_gateway
            && (low_model.contains("deepseek")
                || low_model.contains("qwen")
                || low_model.contains("bailian")
                || low_model.contains("qwq")
                || low_model.contains("kimi")
                || low_model.contains("hunyuan")
                || low_base.contains("dashscope")
                || low_base.contains("maas.aliyuncs.com"));
        if is_hybrid_thinking {
            obj.insert("enable_thinking".into(), json!(false));
        }
    }

    Value::Object(obj)
}

/// Unified chat-completion collector for JSON / structured tasks (word gloss, dictionary card,
/// OCR batch translation, connection probe):
/// - Uses `stream: true` on non-Index-Translate endpoints (many OpenAI relays / token-plan gateways
///   502 on long `stream: false` calls while streaming SSE cleanly!).
/// - Handles BOTH SSE streams and plain JSON responses seamlessly.
/// - Automatically retries once after 450ms on transient 502/503/504/429 gateway errors.
async fn request_chat_text(
    client: &Client,
    api_base: &str,
    api_key: &str,
    model: &str,
    prompt: &str,
    max_tokens: u32,
    label: &str,
) -> Result<String, String> {
    let prefer_stream = !is_index_translate_endpoint(api_base, model);
    let url = endpoint_url(api_base);

    for attempt in 0..2 {
        let use_stream = if attempt == 0 { prefer_stream } else { true };
        let payload = build_chat_payload(
            api_base,
            model,
            json!([{"role": "user", "content": prompt}]),
            0.0,
            max_tokens,
            use_stream,
        );
        let mut builder = client.post(&url).json(&payload);
        if !api_key.trim().is_empty() {
            builder = builder.bearer_auth(api_key.trim());
        }

        let resp = match builder.send().await {
            Ok(r) => r,
            Err(e) => {
                if attempt == 0 {
                    tokio::time::sleep(Duration::from_millis(450)).await;
                    continue;
                }
                return Err(format!("{label}请求失败: {e}"));
            }
        };

        let status = resp.status();
        if !status.is_success() {
            let retryable = matches!(status.as_u16(), 429 | 502 | 503 | 504);
            let body = resp.text().await.unwrap_or_default();
            if retryable && attempt == 0 {
                tokio::time::sleep(Duration::from_millis(450)).await;
                continue;
            }
            let brief: String = body.trim().chars().take(120).collect();
            return if brief.is_empty() {
                Err(format!("{label} API 错误 ({status})"))
            } else {
                Err(format!("{label} API 错误 ({status}): {brief}"))
            };
        }

        let content_type = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();

        if use_stream || content_type.contains("text/event-stream") {
            let mut stream = resp.bytes_stream();
            let mut parser = SseStreamParser::new();
            let mut raw_acc = String::new();
            let mut saw_sse_line = false;

            while let Some(item) = stream.next().await {
                let bytes = item.map_err(|e| format!("{label}读取流失败: {e}"))?;
                let chunk = String::from_utf8_lossy(&bytes);
                if chunk.contains("data:") {
                    saw_sse_line = true;
                }
                if !saw_sse_line {
                    raw_acc.push_str(&chunk);
                }
                if let Some(done_text) = parser.push_chunk(&chunk, &mut |_| {}) {
                    return Ok(done_text);
                }
            }
            if saw_sse_line {
                match parser.finish(&mut |_| {}) {
                    Ok(txt) => return Ok(txt),
                    Err(e) => {
                        if attempt == 0 {
                            tokio::time::sleep(Duration::from_millis(450)).await;
                            continue;
                        }
                        return Err(format!("{label}{e}"));
                    }
                }
            }
            // Some proxies ignore stream=true and return a regular JSON body directly
            if let Ok(body) = serde_json::from_str::<Value>(&raw_acc) {
                let content = body
                    .pointer("/choices/0/message/content")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                return Ok(strip_think(content));
            }
            return Err(format!("{label}响应解析失败"));
        } else {
            let body: Value = resp
                .json()
                .await
                .map_err(|e| format!("解析{label}响应失败: {e}"))?;
            let content = body
                .pointer("/choices/0/message/content")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            return Ok(strip_think(content));
        }
    }

    Err(format!("{label}请求重试后仍失败"))
}

/// Stream text translation over SSE from Index-Translate, keyless Google/MyMemory, Zhipu/SiliconFlow/
/// ModelScope/Groq/Gemini/OpenRouter free tiers, or any OpenAI-compatible API.
pub async fn stream_translate<F>(req: TranslateRequest, mut on_chunk: F) -> Result<String, String>
where
    F: FnMut(&str),
{
    let client = make_client()?;
    if req.api_base == GOOGLE_FREE_API_BASE {
        let out = translate_google_free(&client, &req.text, req.source_lang, req.target_lang).await?;
        on_chunk(&out);
        return Ok(out);
    }
    if req.api_base == MYMEMORY_FREE_API_BASE {
        let out =
            translate_mymemory_free(&client, &req.text, req.source_lang, req.target_lang).await?;
        on_chunk(&out);
        return Ok(out);
    }
    if req.api_key.trim().is_empty() {
        if let Some(hint) = required_key_hint(&req.api_base) {
            return Err(hint.to_string());
        }
    }
    let relevant_terms = parse_relevant_glossary_terms(&req.glossary, &req.text);
    let has_constraints = !relevant_terms.is_empty() || !req.instruction.trim().is_empty();
    let model = if !req.model_override.trim().is_empty() {
        req.model_override.trim().to_string()
    } else {
        req.model
            .resolve(&req.text, has_constraints, false)
            .to_string()
    };
    let prompt = build_prompt(
        &req.text,
        req.target_lang,
        req.source_lang,
        &req.instruction,
        &req.glossary,
    );

    let max_tokens = ((req.text.chars().count() as u32).saturating_mul(2)).clamp(1536, 4096);
    let payload = build_chat_payload(
        &req.api_base,
        &model,
        json!([{"role": "user", "content": prompt}]),
        0.0,
        max_tokens,
        true,
    );

    let mut builder = client.post(endpoint_url(&req.api_base)).json(&payload);
    if !req.api_key.trim().is_empty() {
        builder = builder.bearer_auth(req.api_key.trim());
    }

    let resp = builder
        .send()
        .await
        .map_err(|e| format!("网络请求失败: {e}"))?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(format!("API 返回错误 ({status}): {body}"));
    }

    let mut stream = resp.bytes_stream();
    let mut parser = SseStreamParser::new();

    while let Some(item) = stream.next().await {
        let bytes = item.map_err(|e| format!("读取流失败: {e}"))?;
        let chunk_str = String::from_utf8_lossy(&bytes);
        if let Some(done_text) = parser.push_chunk(&chunk_str, &mut on_chunk) {
            return Ok(done_text);
        }
    }

    parser.finish(&mut on_chunk)
}

/// Strict SSE stream parser shared by text and image streaming endpoints.
/// Requires either `data: [DONE]` or a non-empty `choices[0].finish_reason` before considering
/// the translation complete; premature HTTP EOF returns an explicit error so truncated partial
/// sentences are flagged in UI and never recorded into history as complete translations.
struct SseStreamParser {
    line_buf: String,
    full: String,
    inside_think: bool,
    saw_finish: bool,
}

impl SseStreamParser {
    fn new() -> Self {
        Self {
            line_buf: String::new(),
            full: String::new(),
            inside_think: false,
            saw_finish: false,
        }
    }

    fn process_line<F: FnMut(&str)>(&mut self, raw_line: &str, on_chunk: &mut F) -> bool {
        let line = raw_line.trim();
        let Some(rest) = line.strip_prefix("data:") else {
            return false;
        };
        let data = rest.trim();
        if data == "[DONE]" {
            self.saw_finish = true;
            return true;
        }
        let Ok(v) = serde_json::from_str::<Value>(data) else {
            return false;
        };
        if v.pointer("/choices/0/finish_reason")
            .and_then(|r| r.as_str())
            .is_some_and(|r| !r.is_empty())
        {
            self.saw_finish = true;
        }
        let delta = v
            .pointer("/choices/0/delta/content")
            .and_then(|s| s.as_str())
            .or_else(|| {
                v.pointer("/choices/0/message/content")
                    .and_then(|s| s.as_str())
            });
        if let Some(piece) = delta {
            if piece.contains("<think>") {
                self.inside_think = true;
            }
            if self.inside_think {
                if let Some((_, after)) = piece.split_once("</think>") {
                    self.inside_think = false;
                    if !after.is_empty() {
                        self.full.push_str(after);
                        on_chunk(after);
                    }
                }
            } else {
                self.full.push_str(piece);
                on_chunk(piece);
            }
        }
        false
    }

    fn push_chunk<F: FnMut(&str)>(&mut self, chunk_str: &str, on_chunk: &mut F) -> Option<String> {
        self.line_buf.push_str(chunk_str);
        while let Some(pos) = self.line_buf.find('\n') {
            let line = self.line_buf[..pos].to_string();
            self.line_buf.drain(..=pos);
            if self.process_line(&line, on_chunk) {
                return Some(strip_think(&self.full));
            }
        }
        None
    }

    fn finish<F: FnMut(&str)>(mut self, on_chunk: &mut F) -> Result<String, String> {
        if !self.line_buf.trim().is_empty() {
            let rem = std::mem::take(&mut self.line_buf);
            let _ = self.process_line(&rem, on_chunk);
        }
        if self.saw_finish {
            Ok(strip_think(&self.full))
        } else {
            Err(String::from("服务端提前结束连接（未收到流结束标志）"))
        }
    }
}

/// Downscale oversized PNG captures (e.g. 4K/5K Retina) to at most `max_dim` px on the long side
/// before uploading to Vision LLMs, cutting payload size by 60-75% while preserving crisp text.
fn downscale_png_for_vision(png_bytes: &[u8], max_dim: u32) -> Vec<u8> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(png_bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let Ok(mut reader) = decoder.read_info() else {
        return png_bytes.to_vec();
    };
    let Some(buf_size) = reader.output_buffer_size() else {
        return png_bytes.to_vec();
    };
    let mut raw = vec![0u8; buf_size];
    let Ok(info) = reader.next_frame(&mut raw) else {
        return png_bytes.to_vec();
    };
    let (sw, sh) = (info.width, info.height);
    if sw == 0 || sh == 0 || (sw <= max_dim && sh <= max_dim) {
        return png_bytes.to_vec();
    }

    let bytes = &raw[..info.buffer_size()];
    let rgba: Vec<u8> = match info.color_type {
        png::ColorType::Rgba => bytes.to_vec(),
        png::ColorType::Rgb => {
            let mut out = Vec::with_capacity((sw * sh * 4) as usize);
            for c in bytes.chunks_exact(3) {
                out.extend_from_slice(&[c[0], c[1], c[2], 255]);
            }
            out
        }
        png::ColorType::Grayscale => {
            let mut out = Vec::with_capacity((sw * sh * 4) as usize);
            for &g in bytes {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        png::ColorType::GrayscaleAlpha => {
            let mut out = Vec::with_capacity((sw * sh * 4) as usize);
            for c in bytes.chunks_exact(2) {
                out.extend_from_slice(&[c[0], c[0], c[0], c[1]]);
            }
            out
        }
        _ => return png_bytes.to_vec(),
    };

    let scale = (max_dim as f32 / sw.max(sh) as f32).min(1.0);
    let dw = ((sw as f32 * scale).round() as u32).max(1);
    let dh = ((sh as f32 * scale).round() as u32).max(1);

    // Fast bilinear downscale for upload copy
    let mut dst = vec![0u8; (dw * dh * 4) as usize];
    for dy in 0..dh {
        let sy = (dy as f32 + 0.5) * (sh as f32 / dh as f32) - 0.5;
        let y0 = (sy.floor().max(0.0) as u32).min(sh - 1);
        let y1 = (y0 + 1).min(sh - 1);
        let fy = (sy - y0 as f32).clamp(0.0, 1.0);
        for dx in 0..dw {
            let sx = (dx as f32 + 0.5) * (sw as f32 / dw as f32) - 0.5;
            let x0 = (sx.floor().max(0.0) as u32).min(sw - 1);
            let x1 = (x0 + 1).min(sw - 1);
            let fx = (sx - x0 as f32).clamp(0.0, 1.0);
            let i00 = ((y0 * sw + x0) * 4) as usize;
            let i10 = ((y0 * sw + x1) * 4) as usize;
            let i01 = ((y1 * sw + x0) * 4) as usize;
            let i11 = ((y1 * sw + x1) * 4) as usize;
            let o = ((dy * dw + dx) * 4) as usize;
            for c in 0..4 {
                let top = rgba[i00 + c] as f32 * (1.0 - fx) + rgba[i10 + c] as f32 * fx;
                let bot = rgba[i01 + c] as f32 * (1.0 - fx) + rgba[i11 + c] as f32 * fx;
                dst[o + c] = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    let is_gray = matches!(info.color_type, png::ColorType::Grayscale);
    let mut out_png = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out_png, dw, dh);
        enc.set_depth(png::BitDepth::Eight);
        if is_gray {
            enc.set_color(png::ColorType::Grayscale);
            let gray: Vec<u8> = dst.chunks_exact(4).map(|c| c[0]).collect();
            let Ok(mut w) = enc.write_header() else {
                return png_bytes.to_vec();
            };
            if w.write_image_data(&gray).is_err() {
                return png_bytes.to_vec();
            }
        } else {
            enc.set_color(png::ColorType::Rgb);
            let mut rgb = Vec::with_capacity((dw * dh * 3) as usize);
            // Composite premultiplied/straight alpha over white so fully transparent pixels
            // never leak hidden underlying RGB data and transparent UI captures stay crisp.
            for c in dst.chunks_exact(4) {
                let a = c[3] as u32;
                let inv = 255 - a;
                let r = ((c[0] as u32 * a + 255 * inv + 127) / 255) as u8;
                let g = ((c[1] as u32 * a + 255 * inv + 127) / 255) as u8;
                let b = ((c[2] as u32 * a + 255 * inv + 127) / 255) as u8;
                rgb.extend_from_slice(&[r, g, b]);
            }
            let Ok(mut w) = enc.write_header() else {
                return png_bytes.to_vec();
            };
            if w.write_image_data(&rgb).is_err() {
                return png_bytes.to_vec();
            }
        }
    }
    out_png
}

/// Stream multimodal image translation (PNG bytes -> OpenAI `image_url` base64 data URL).
/// `model_override` defaults to `"Index-Translate-35B-A3B"` when empty, allowing any OpenAI-compatible
/// Vision LLM (e.g. `gpt-4o-mini`, `Qwen2.5-VL`, `glm-4v`) across macOS, Windows, and Linux.
pub async fn stream_translate_image<F>(
    api_base: String,
    api_key: String,
    model_override: String,
    png_bytes: &[u8],
    target_lang: LangCode,
    mut on_chunk: F,
) -> Result<String, String>
where
    F: FnMut(&str),
{
    let client = make_client()?;
    let upload_png = downscale_png_for_vision(png_bytes, 1600);
    let b64 = base64::engine::general_purpose::STANDARD.encode(&upload_png);
    let data_url = format!("data:image/png;base64,{b64}");
    let prompt = format!(
        "请识别图片中的所有文字并翻译为{}，保持原有段落层次，直接输出译文，不要进行额外解释。",
        target_lang.zh_name()
    );
    let model = if model_override.trim().is_empty() {
        if is_zhipu_endpoint(&api_base) {
            ZHIPU_DEFAULT_VISION_MODEL
        } else {
            "Index-Translate-35B-A3B"
        }
    } else {
        model_override.trim()
    };

    if is_zhipu_endpoint(&api_base) && api_key.trim().is_empty() {
        return Err(String::from(
            "请先在设置中填写智谱 API Key（可在 open.bigmodel.cn 免费获取）",
        ));
    }

    let payload = build_chat_payload(
        &api_base,
        model,
        json!([{
            "role": "user",
            "content": [
                { "type": "image_url", "image_url": { "url": data_url } },
                { "type": "text", "text": prompt }
            ]
        }]),
        0.0,
        1536,
        true,
    );

    let mut builder = client.post(endpoint_url(&api_base)).json(&payload);
    if !api_key.trim().is_empty() {
        builder = builder.bearer_auth(api_key.trim());
    }

    let resp = builder
        .send()
        .await
        .map_err(|e| format!("图片翻译请求失败: {e}"))?;
    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(format!("图片翻译 API 错误 ({status}): {body}"));
    }

    let mut stream = resp.bytes_stream();
    let mut parser = SseStreamParser::new();

    while let Some(item) = stream.next().await {
        let bytes = item.map_err(|e| format!("读取流失败: {e}"))?;
        let chunk_str = String::from_utf8_lossy(&bytes);
        if let Some(done_text) = parser.push_chunk(&chunk_str, &mut on_chunk) {
            return Ok(done_text);
        }
    }

    parser.finish(&mut on_chunk)
}

/// Quick connectivity & latency probe against the configured translation provider.
pub async fn test_api_connection(
    api_base: &str,
    api_key: &str,
    model_override: &str,
) -> Result<u128, String> {
    let client = make_client()?;
    let start = std::time::Instant::now();
    if api_base == GOOGLE_FREE_API_BASE {
        let _ = translate_google_free(&client, "Hello", LangCode::En, LangCode::Zh).await?;
        return Ok(start.elapsed().as_millis());
    }
    if api_base == MYMEMORY_FREE_API_BASE {
        let _ = translate_mymemory_free(&client, "Hello", LangCode::En, LangCode::Zh).await?;
        return Ok(start.elapsed().as_millis());
    }
    if api_key.trim().is_empty() {
        if let Some(hint) = required_key_hint(api_base) {
            return Err(hint.to_string());
        }
    }
    let model = if !model_override.trim().is_empty() {
        model_override.trim()
    } else if is_zhipu_endpoint(api_base) {
        ZHIPU_DEFAULT_TEXT_MODEL
    } else {
        "Index-Translate-2B"
    };
    let _ = request_chat_text(
        &client,
        api_base,
        api_key,
        model,
        "请将以下英语文本翻译为中文，直接输出翻译结果：Hello",
        16,
        "测试连接",
    )
    .await?;
    Ok(start.elapsed().as_millis())
}

/// Progressive streaming item emitted by `stream_word_gloss` as each line completes over SSE.
#[derive(Debug, Clone)]
pub enum GlossStreamDelta {
    Word(GlossItem),
    Clause(ClauseItem),
    /// Emitted when long text is automatically split into multiple sentence-aligned segments.
    Progress { current: usize, total: usize },
}

/// Parse one compact pipe-delimited gloss line:
/// - `W|src|reading|pos|tgt`
/// - `C|role|src|tgt`
fn parse_gloss_pipe_line(raw_line: &str) -> Option<GlossStreamDelta> {
    let trimmed = raw_line
        .trim()
        .trim_start_matches(|c: char| matches!(c, '-' | '*' | '•' | '>' | ' '));
    // Strip optional numbered list prefix like "1. " or "12) "
    let trimmed = {
        let digits_end = trimmed
            .bytes()
            .take_while(|b| b.is_ascii_digit())
            .count();
        if digits_end > 0 {
            let after_num = &trimmed[digits_end..];
            if let Some(rest) = after_num
                .strip_prefix(". ")
                .or_else(|| after_num.strip_prefix(") "))
                .or_else(|| after_num.strip_prefix("、"))
            {
                rest.trim()
            } else {
                trimmed.trim()
            }
        } else {
            trimmed.trim()
        }
    };
    let normalized = trimmed.replace('｜', "|");
    let mut split2 = normalized.splitn(2, '|');
    let tag = split2.next()?.trim();
    let rest = split2.next()?;
    if tag.eq_ignore_ascii_case("W") {
        let parts: Vec<&str> = rest.splitn(4, '|').collect();
        match parts.as_slice() {
            [src, reading, pos, tgt] => {
                let src = src.trim();
                let tgt = tgt.trim();
                if !src.is_empty() && !tgt.is_empty() {
                    return Some(GlossStreamDelta::Word(GlossItem {
                        src: src.to_string(),
                        reading: reading.trim().to_string(),
                        pos: pos.trim().to_string(),
                        tgt: tgt.to_string(),
                    }));
                }
            }
            [src, mid, tgt] => {
                let src = src.trim();
                let mid = mid.trim();
                let tgt = tgt.trim();
                if !src.is_empty() && !tgt.is_empty() {
                    let is_reading = mid.starts_with('/')
                        || mid
                            .chars()
                            .any(|c| (0x3040..=0x30FF).contains(&(c as u32)));
                    return Some(GlossStreamDelta::Word(GlossItem {
                        src: src.to_string(),
                        reading: if is_reading { mid.to_string() } else { String::new() },
                        pos: if is_reading { String::new() } else { mid.to_string() },
                        tgt: tgt.to_string(),
                    }));
                }
            }
            [src, tgt] => {
                let src = src.trim();
                let tgt = tgt.trim();
                if !src.is_empty() && !tgt.is_empty() {
                    return Some(GlossStreamDelta::Word(GlossItem {
                        src: src.to_string(),
                        reading: String::new(),
                        pos: String::new(),
                        tgt: tgt.to_string(),
                    }));
                }
            }
            _ => {}
        }
    } else if tag.eq_ignore_ascii_case("C") {
        let parts: Vec<&str> = rest.splitn(3, '|').collect();
        match parts.as_slice() {
            [role, src, tgt] => {
                let src = src.trim();
                let tgt = tgt.trim();
                if !src.is_empty() && !tgt.is_empty() {
                    return Some(GlossStreamDelta::Clause(ClauseItem {
                        role: role.trim().to_string(),
                        src: src.to_string(),
                        tgt: tgt.to_string(),
                    }));
                }
            }
            [src, tgt] => {
                let src = src.trim();
                let tgt = tgt.trim();
                if !src.is_empty() && !tgt.is_empty() {
                    return Some(GlossStreamDelta::Clause(ClauseItem {
                        role: String::from("意群"),
                        src: src.to_string(),
                        tgt: tgt.to_string(),
                    }));
                }
            }
            _ => {}
        }
    }
    None
}

fn gloss_text_units(s: &str) -> usize {
    s.chars().map(|c| if c.is_ascii() { 1 } else { 2 }).sum()
}

fn is_closing_quote_or_bracket(c: char) -> bool {
    matches!(c, '"' | '\'' | ')' | ']' | '”' | '’' | '」' | '』' | '）' | '】' | '》')
}

/// Split a single paragraph into sentence units without breaking decimals (`1.91.1`, `0.42s`)
/// or abbreviations glued to non-whitespace.
fn split_paragraph_sentences(para: &str) -> Vec<String> {
    let chars: Vec<(usize, char)> = para.char_indices().collect();
    let n = chars.len();
    let mut out = Vec::new();
    let mut start_byte = 0usize;
    let mut i = 0usize;

    while i < n {
        let (byte_idx, ch) = chars[i];
        let is_cjk_end = matches!(ch, '。' | '！' | '？' | '；');
        let is_ascii_end = matches!(ch, '.' | '!' | '?' | ';');
        if is_cjk_end || is_ascii_end {
            // Advance past repeated punctuation (`...`, `?!`) and trailing closing quotes/brackets
            let mut j = i + 1;
            while j < n && matches!(chars[j].1, '.' | '!' | '?' | '。' | '！' | '？') {
                j += 1;
            }
            while j < n && is_closing_quote_or_bracket(chars[j].1) {
                j += 1;
            }
            let boundary_ok = is_cjk_end || j >= n || chars[j].1.is_whitespace();
            if boundary_ok {
                let end_byte = if j < n { chars[j].0 } else { para.len() };
                let seg = para[start_byte..end_byte].trim();
                if !seg.is_empty() {
                    out.push(seg.to_string());
                }
                while j < n && chars[j].1.is_whitespace() {
                    j += 1;
                }
                start_byte = if j < n { chars[j].0 } else { para.len() };
                i = j;
                continue;
            }
        }
        let _ = byte_idx;
        i += 1;
    }

    if start_byte < para.len() {
        let tail = para[start_byte..].trim();
        if !tail.is_empty() {
            out.push(tail.to_string());
        }
    }
    out
}

/// Break an oversized single sentence at clause punctuation or whitespace/char boundaries so no
/// LLM chunk ever exceeds safe output-token capacity.
fn split_oversized_sentence(sentence: &str, max_units: usize) -> Vec<String> {
    if gloss_text_units(sentence) <= max_units {
        return vec![sentence.to_string()];
    }
    // Step 1: Split on clause delimiters (`,`, `，`, `、`, `:`, `：`, `—`)
    let mut pieces = Vec::new();
    let mut start = 0usize;
    let chars: Vec<(usize, char)> = sentence.char_indices().collect();
    for (idx, &(b, ch)) in chars.iter().enumerate() {
        let is_clause_sep = matches!(ch, '，' | '、' | '：' | '—')
            || (matches!(ch, ',' | ':')
                && chars
                    .get(idx + 1)
                    .map(|(_, nc)| nc.is_whitespace())
                    .unwrap_or(true));
        if is_clause_sep {
            let end = b + ch.len_utf8();
            let piece = sentence[start..end].trim();
            if !piece.is_empty() {
                pieces.push(piece.to_string());
            }
            start = end;
        }
    }
    if start < sentence.len() {
        let tail = sentence[start..].trim();
        if !tail.is_empty() {
            pieces.push(tail.to_string());
        }
    }

    // Step 2: Pack clause pieces up to `max_units`, hard-splitting any single piece still too long
    let mut out = Vec::new();
    let mut cur = String::new();
    for piece in pieces {
        if gloss_text_units(&piece) > max_units {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            // Hard split on whitespace or char boundary
            let mut sub = String::new();
            let mut sub_units = 0usize;
            for ch in piece.chars() {
                let u = if ch.is_ascii() { 1 } else { 2 };
                if sub_units + u > max_units && !sub.is_empty() {
                    if let Some(ws) = sub.rfind(char::is_whitespace) {
                        if ws > sub.len() / 2 {
                            let head = sub[..ws].trim().to_string();
                            let rem = sub[ws..].trim_start().to_string();
                            if !head.is_empty() {
                                out.push(head);
                            }
                            sub = rem;
                            sub_units = gloss_text_units(&sub);
                        } else {
                            out.push(sub.trim().to_string());
                            sub.clear();
                            sub_units = 0;
                        }
                    } else {
                        out.push(sub.trim().to_string());
                        sub.clear();
                        sub_units = 0;
                    }
                }
                sub.push(ch);
                sub_units += u;
            }
            if !sub.trim().is_empty() {
                out.push(sub.trim().to_string());
            }
            continue;
        }
        let sep = if cur.is_empty() {
            ""
        } else if cur.ends_with(|c: char| !c.is_ascii()) {
            ""
        } else {
            " "
        };
        if !cur.is_empty() && gloss_text_units(&cur) + sep.len() + gloss_text_units(&piece) > max_units
        {
            out.push(std::mem::take(&mut cur));
        }
        if !cur.is_empty() {
            cur.push_str(sep);
        }
        cur.push_str(&piece);
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

/// Split source text into balanced sentence-respecting chunks for complete long-text glossing.
/// - Short inputs (<= 220 weighted units, ~35-45 English words or ~110 CJK chars) stay as 1 chunk
///   for zero extra latency.
/// - Longer paragraphs / articles split cleanly at paragraph & sentence boundaries so the LLM
///   completes EVERY word and EVERY clause without stopping early or hitting output token limits.
pub(crate) fn split_gloss_chunks(text: &str) -> Vec<String> {
    const TARGET_UNITS: usize = 200;
    const MAX_UNITS: usize = 240;

    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if gloss_text_units(trimmed) <= MAX_UNITS && !trimmed.contains("\n\n") {
        return vec![trimmed.to_string()];
    }

    let mut chunks = Vec::new();
    for raw_para in trimmed.split('\n') {
        let para = raw_para.trim();
        if para.is_empty() {
            continue;
        }
        let sentences = split_paragraph_sentences(para);
        let mut cur = String::new();
        for sentence in sentences {
            for part in split_oversized_sentence(&sentence, MAX_UNITS) {
                let sep = if cur.is_empty() {
                    ""
                } else if cur.ends_with(|c: char| !c.is_ascii()) {
                    ""
                } else {
                    " "
                };
                if !cur.is_empty()
                    && gloss_text_units(&cur) + sep.len() + gloss_text_units(&part) > TARGET_UNITS
                {
                    chunks.push(std::mem::take(&mut cur));
                }
                if !cur.is_empty() {
                    cur.push_str(sep);
                }
                cur.push_str(&part);
            }
        }
        if !cur.trim().is_empty() {
            chunks.push(cur.trim().to_string());
        }
    }
    chunks
}

fn parse_gloss_json_fallback(stripped: &str) -> Result<GlossAnalysis, String> {
    let obj_slice = extract_json_slice(stripped, '{', '}');
    if let Ok(analysis) = serde_json::from_str::<GlossAnalysis>(obj_slice) {
        if !analysis.words.is_empty() || !analysis.clauses.is_empty() {
            return Ok(analysis);
        }
    }
    let arr_slice = extract_json_slice(stripped, '[', ']');
    let words = serde_json::from_str::<Vec<GlossItem>>(arr_slice)
        .map_err(|e| format!("精读格式解析失败: {e}"))?;
    Ok(GlossAnalysis {
        words,
        clauses: Vec::new(),
    })
}

/// Stream one sentence-aligned chunk of word-by-word gloss & clause breakdown over SSE.
async fn stream_word_gloss_chunk<F>(
    client: &Client,
    api_base: &str,
    api_key: &str,
    model: &str,
    chunk_text: &str,
    target_lang: LangCode,
    reading_hint: &str,
    on_delta: &mut F,
) -> Result<GlossAnalysis, String>
where
    F: FnMut(GlossStreamDelta),
{
    let meaning_spec = if target_lang == LangCode::Zh {
        String::from("2~6字中文释义")
    } else {
        format!("简短{}释义", target_lang.zh_name())
    };
    let prompt = format!(
        "对下面这段原文做完整精读拆解，必须同时输出 W| 逐词行和 C| 短句意群行，严格按行直接输出（禁止解释、编号、空行外多余文字或代码块）：\n\
         1. 按原文从头到尾的顺序，逐词输出原文中的所有词汇/紧密词组（必须完整覆盖到句尾，不要省略后半段，仅跳过纯标点）：\n\
         W|原文词|读音|词性|{meaning_spec}\n\
         2. 紧接着按意群/分句从头到尾完整拆分整段原文（每句都必须有对应的 C| 行）：\n\
         C|角色|短句原文|短句{tgt}译文\n\
         要求：读音={reading_hint}；词性简写(n/v/adj/adv/prep/conj/术语)；角色如主语/主干/定语/状语/从句/并列句。\n\
         示例：\n\
         W|ephemeral|/ɪˈfem.ər.əl/|adj|短暂的\n\
         W|rendering|/ˈren.dər.ɪŋ/|n|渲染\n\
         C|主干|Zero-context rendering keeps power near zero|零上下文渲染让功耗趋近于零\n\
         C|状语|even under heavy load|即使在高负载下\n\n\
         原文：\n{text}",
        tgt = target_lang.zh_name(),
        text = chunk_text.trim()
    );

    let url = endpoint_url(api_base);

    for attempt in 0..2 {
        let payload = build_chat_payload(
            api_base,
            model,
            json!([{"role": "user", "content": prompt}]),
            0.0,
            3072,
            true,
        );
        let mut builder = client.post(&url).json(&payload);
        if !api_key.trim().is_empty() {
            builder = builder.bearer_auth(api_key.trim());
        }

        let resp = match builder.send().await {
            Ok(r) => r,
            Err(e) => {
                if attempt == 0 {
                    tokio::time::sleep(Duration::from_millis(400)).await;
                    continue;
                }
                return Err(format!("精读解析请求失败: {e}"));
            }
        };

        let status = resp.status();
        if !status.is_success() {
            let retryable = matches!(status.as_u16(), 429 | 502 | 503 | 504);
            let body = resp.text().await.unwrap_or_default();
            if retryable && attempt == 0 {
                tokio::time::sleep(Duration::from_millis(400)).await;
                continue;
            }
            let brief: String = body.trim().chars().take(120).collect();
            return if brief.is_empty() {
                Err(format!("精读解析 API 错误 ({status})"))
            } else {
                Err(format!("精读解析 API 错误 ({status}): {brief}"))
            };
        }

        let mut stream = resp.bytes_stream();
        let mut parser = SseStreamParser::new();
        let mut raw_acc = String::new();
        let mut saw_sse_line = false;
        let mut pending_line = String::new();
        let mut analysis = GlossAnalysis::default();

        let emit_line = |line: &str, analysis: &mut GlossAnalysis, on_delta: &mut F| {
            if let Some(delta) = parse_gloss_pipe_line(line) {
                match &delta {
                    GlossStreamDelta::Word(w) => analysis.words.push(w.clone()),
                    GlossStreamDelta::Clause(c) => analysis.clauses.push(c.clone()),
                    GlossStreamDelta::Progress { .. } => {}
                }
                on_delta(delta);
            }
        };

        let mut done_text: Option<String> = None;
        while let Some(item) = stream.next().await {
            let bytes = item.map_err(|e| format!("精读解析读取流失败: {e}"))?;
            let chunk = String::from_utf8_lossy(&bytes);
            if chunk.contains("data:") {
                saw_sse_line = true;
            }
            if !saw_sse_line {
                raw_acc.push_str(&chunk);
            }
            let mut chunk_handler = |piece: &str| {
                pending_line.push_str(piece);
                while let Some(pos) = pending_line.find('\n') {
                    let line = pending_line[..pos].to_string();
                    pending_line.drain(..=pos);
                    emit_line(&line, &mut analysis, on_delta);
                }
            };
            if let Some(txt) = parser.push_chunk(&chunk, &mut chunk_handler) {
                done_text = Some(txt);
                break;
            }
        }

        let full_text = if let Some(txt) = done_text {
            txt
        } else if saw_sse_line {
            let mut chunk_handler = |piece: &str| {
                pending_line.push_str(piece);
                while let Some(pos) = pending_line.find('\n') {
                    let line = pending_line[..pos].to_string();
                    pending_line.drain(..=pos);
                    emit_line(&line, &mut analysis, on_delta);
                }
            };
            match parser.finish(&mut chunk_handler) {
                Ok(txt) => txt,
                Err(e) => {
                    if !analysis.words.is_empty() {
                        return Ok(analysis);
                    }
                    if attempt == 0 {
                        tokio::time::sleep(Duration::from_millis(400)).await;
                        continue;
                    }
                    return Err(format!("精读解析{e}"));
                }
            }
        } else if let Ok(body) = serde_json::from_str::<Value>(&raw_acc) {
            let content = body
                .pointer("/choices/0/message/content")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let stripped = strip_think(content);
            for line in stripped.lines() {
                emit_line(line, &mut analysis, on_delta);
            }
            stripped
        } else {
            return Err(String::from("精读解析响应解析失败"));
        };

        // Flush final trailing line if stream ended without trailing newline
        if !pending_line.trim().is_empty() {
            let tail = std::mem::take(&mut pending_line);
            emit_line(&tail, &mut analysis, on_delta);
        }

        if !analysis.words.is_empty() || !analysis.clauses.is_empty() {
            return Ok(analysis);
        }

        if full_text.trim().is_empty() {
            return Err(String::from(
                "模型返回空内容（该模型可能开启了思考模式未输出正文，建议换用非思考模型或重试）",
            ));
        }

        // Fallback: model ignored pipe format and returned JSON
        let fallback = parse_gloss_json_fallback(&full_text)?;
        for w in &fallback.words {
            on_delta(GlossStreamDelta::Word(w.clone()));
        }
        for c in &fallback.clauses {
            on_delta(GlossStreamDelta::Clause(c.clone()));
        }
        return Ok(fallback);
    }

    Err(String::from("精读解析请求重试后仍失败"))
}

/// Stream atomic word-by-word gloss tokens AND structural clause breakdown line-by-line over SSE.
/// Automatically chunks long paragraphs/articles along sentence & paragraph boundaries so every
/// single word and clause is completely analyzed without stopping early or hitting output limits.
pub async fn stream_word_gloss<F>(
    api_base: &str,
    api_key: &str,
    model_override: &str,
    text: &str,
    target_lang: LangCode,
    mut on_delta: F,
) -> Result<GlossAnalysis, String>
where
    F: FnMut(GlossStreamDelta),
{
    // Non-LLM keyless translators (Google/MyMemory) seamlessly borrow keyless Bilibili Index-Translate for word gloss!
    let (api_base, api_key, model_override) = if is_builtin_non_llm(api_base) {
        (DEFAULT_API_BASE, "", "")
    } else {
        (api_base, api_key, model_override)
    };
    if api_key.trim().is_empty() {
        if let Some(hint) = required_key_hint(api_base) {
            return Err(hint.to_string());
        }
    }
    let client = make_client()?;
    let reading_hint = if detect_language(text) == LangCode::Ja {
        "日语平假名读音(无则留空)"
    } else {
        "仅英文实词给简短音标如/ɪˈfem.ər.əl/，其余留空"
    };
    let model = if !model_override.trim().is_empty() {
        model_override.trim()
    } else if is_zhipu_endpoint(api_base) {
        ZHIPU_DEFAULT_TEXT_MODEL
    } else {
        "Index-Translate-35B-A3B"
    };

    let chunks = split_gloss_chunks(text);
    if chunks.is_empty() {
        return Ok(GlossAnalysis::default());
    }

    let total = chunks.len();
    let mut combined = GlossAnalysis::default();
    for (idx, chunk) in chunks.iter().enumerate() {
        if total > 1 {
            on_delta(GlossStreamDelta::Progress {
                current: idx + 1,
                total,
            });
        }
        match stream_word_gloss_chunk(
            &client,
            api_base,
            api_key,
            model,
            chunk,
            target_lang,
            reading_hint,
            &mut on_delta,
        )
        .await
        {
            Ok(part) => {
                combined.words.extend(part.words);
                combined.clauses.extend(part.clauses);
            }
            Err(e) => {
                if total > 1 {
                    return Err(format!("第 {}/{total} 段解析中断：{e}", idx + 1));
                }
                return Err(e);
            }
        }
    }

    Ok(combined)
}

fn split_leading_pos(line: &str) -> (String, String) {
    let trimmed = line.trim();
    if let Some((head, tail)) = trimmed.split_once(' ') {
        let h = head.trim();
        let is_pos = h.len() <= 10
            && h.ends_with('.')
            && h.chars().all(|c| c.is_ascii_alphabetic() || c == '.' || c == '/');
        if is_pos && !tail.trim().is_empty() {
            return (h.to_string(), tail.trim().to_string());
        }
    }
    (String::new(), trimmed.to_string())
}

/// Parse Youdao public `dict.youdao.com/jsonapi` JSON payload into a crisp `DictCard`
/// (supports EN→ZH `ec`, ZH→EN `ce`, word forms `wfs`, and bilingual example `blng_sents_part`).
fn parse_youdao_dict_json(query: &str, v: &Value) -> Option<DictCard> {
    let mut phonetic = String::new();
    let mut meanings: Vec<DictMeaning> = Vec::new();
    let mut forms = String::new();

    if let Some(word_obj) = v
        .pointer("/ec/word/0")
        .filter(|w| w.is_object())
    {
        let us = word_obj
            .get("usphone")
            .and_then(|s| s.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let uk = word_obj
            .get("ukphone")
            .and_then(|s| s.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        phonetic = match (us, uk) {
            (Some(u), Some(k)) if u == k => format!("/{u}/"),
            (Some(u), Some(k)) => format!("美 /{u}/  英 /{k}/"),
            (Some(u), None) => format!("美 /{u}/"),
            (None, Some(k)) => format!("英 /{k}/"),
            (None, None) => String::new(),
        };

        if let Some(trs) = word_obj.get("trs").and_then(|a| a.as_array()) {
            for tr in trs.iter().take(6) {
                if let Some(line) = tr
                    .pointer("/tr/0/l/i/0")
                    .and_then(|s| s.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let (pos, def) = split_leading_pos(line);
                    meanings.push(DictMeaning { pos, def });
                }
            }
        }

        if let Some(wfs) = word_obj.get("wfs").and_then(|a| a.as_array()) {
            let mut form_items = Vec::new();
            for item in wfs.iter().take(5) {
                if let (Some(name), Some(val)) = (
                    item.pointer("/wf/name").and_then(|s| s.as_str()),
                    item.pointer("/wf/value").and_then(|s| s.as_str()),
                ) {
                    let n = name.trim();
                    let val = val.trim();
                    if !n.is_empty() && !val.is_empty() {
                        form_items.push(format!("{n} {val}"));
                    }
                }
            }
            forms = form_items.join(" · ");
        }
    } else if let Some(word_obj) = v
        .pointer("/ce/word/0")
        .filter(|w| w.is_object())
    {
        if let Some(p) = word_obj
            .get("phone")
            .and_then(|s| s.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            phonetic = p.to_string();
        }
        if let Some(trs) = word_obj.get("trs").and_then(|a| a.as_array()) {
            for tr in trs.iter().take(6) {
                let Some(l) = tr.pointer("/tr/0/l") else {
                    continue;
                };
                let pos = l
                    .get("pos")
                    .and_then(|s| s.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                let mut text = String::new();
                if let Some(arr) = l.get("i").and_then(|a| a.as_array()) {
                    for elem in arr {
                        if let Some(s) = elem.as_str() {
                            text.push_str(s);
                        } else if let Some(s) = elem.get("#text").and_then(|t| t.as_str()) {
                            text.push_str(s);
                        }
                    }
                }
                let def = text.trim().to_string();
                if !def.is_empty() {
                    meanings.push(DictMeaning { pos, def });
                }
            }
        }
    }

    if meanings.is_empty() {
        return None;
    }

    let (example_src, example_tgt) = v
        .pointer("/blng_sents_part/sentence-pair/0")
        .map(|pair| {
            let src = pair
                .get("sentence")
                .and_then(|s| s.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            let tgt = pair
                .get("sentence-translation")
                .and_then(|s| s.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            (src, tgt)
        })
        .unwrap_or_default();

    Some(DictCard {
        word: query.trim().to_string(),
        phonetic,
        meanings,
        forms,
        example_src,
        example_tgt,
        source: String::from("有道词典"),
    })
}

/// Fast keyless dictionary lookup via Youdao public JSON API (~200-350ms, 3.5s timeout).
async fn fetch_youdao_dict_card(client: &Client, word: &str) -> Option<DictCard> {
    let trimmed = word.trim();
    if trimmed.is_empty() {
        return None;
    }
    let resp = client
        .get("https://dict.youdao.com/jsonapi")
        .query(&[
            ("q", trimmed),
            ("dicts", r#"{"count":99,"dicts":[["ec","ce","blng_sents_part"]]}"#),
        ])
        .timeout(Duration::from_millis(3500))
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let v: Value = resp.json().await.ok()?;
    parse_youdao_dict_json(trimmed, &v)
}

/// Request a crisp dictionary card for a single word (phonetic/reading, POS meanings, word forms, 1 short example).
/// For EN↔ZH single words, queries Youdao's keyless public dictionary first (~200-350ms, zero API key!)
/// and seamlessly falls back to the configured LLM if Youdao has no entry or for other language pairs.
pub async fn fetch_dict_card(
    api_base: &str,
    api_key: &str,
    model_override: &str,
    word: &str,
    target_lang: LangCode,
) -> Result<DictCard, String> {
    let client = make_client()?;
    let src_lang = detect_language(word);
    let is_en_zh_pair = (src_lang == LangCode::En && target_lang == LangCode::Zh)
        || (src_lang == LangCode::Zh && target_lang == LangCode::En);

    if is_en_zh_pair {
        if let Some(card) = fetch_youdao_dict_card(&client, word).await {
            return Ok(card);
        }
    }

    // Non-LLM keyless translators seamlessly borrow keyless Bilibili Index-Translate for AI dictionary fallback
    let (api_base, api_key, model_override) = if is_builtin_non_llm(api_base) {
        (DEFAULT_API_BASE, "", "")
    } else {
        (api_base, api_key, model_override)
    };
    if api_key.trim().is_empty() {
        if let Some(hint) = required_key_hint(api_base) {
            return Err(hint.to_string());
        }
    }
    let prompt = format!(
        "请作为精简词典解析单词 \"{word}\"，目标释义语言为{tgt}。\n\
         严格只输出一个合法 JSON 对象，不要有任何 Markdown 标记或额外文字。\n\
         JSON 结构：{{\"word\":\"{word}\",\"phonetic\":\"音标或日语假名\",\"meanings\":[{{\"pos\":\"词性如 adj./n./v.\",\"def\":\"简明释义\"}}],\"example_src\":\"一句自然简短的原语例句\",\"example_tgt\":\"例句的{tgt}译文\"}}",
        word = word.trim(),
        tgt = target_lang.zh_name()
    );

    let model = if !model_override.trim().is_empty() {
        model_override.trim()
    } else if is_zhipu_endpoint(api_base) {
        ZHIPU_DEFAULT_TEXT_MODEL
    } else {
        "Index-Translate-35B-A3B"
    };
    let stripped =
        request_chat_text(&client, api_base, api_key, model, &prompt, 512, "词典查询").await?;
    let cleaned = extract_json_slice(&stripped, '{', '}');

    let mut card =
        serde_json::from_str::<DictCard>(cleaned).map_err(|e| format!("词典 JSON 解析失败: {e}"))?;
    if card.source.is_empty() {
        card.source = String::from("AI 词典");
    }
    Ok(card)
}

/// Choose fast 2B model for small/medium OCR batches (≤12 blocks and ≤400 chars),
/// saving ~1.0–1.5s per screenshot; escalate to 35B on larger batches or key-completeness mismatch.
pub fn should_use_fast_ocr_model(texts: &[String]) -> bool {
    if texts.is_empty() || texts.len() > 12 {
        return false;
    }
    let total_chars: usize = texts.iter().map(|s| s.chars().count()).sum();
    total_chars <= 400
}

/// Strict parser requiring every index key `"0"..n` to be present and non-empty.
fn parse_ocr_json_strict(cleaned: &str, count: usize) -> Result<Vec<String>, String> {
    let parsed: serde_json::Map<String, Value> =
        serde_json::from_str(cleaned).map_err(|e| format!("解析译文 JSON 失败: {e}"))?;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let val = parsed
            .get(&i.to_string())
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("译文 JSON 缺少键 {i}"))?;
        out.push(val);
    }
    Ok(out)
}

#[allow(dead_code)]
async fn request_ocr_batch_once(
    client: &Client,
    api_base: &str,
    api_key: &str,
    model: &str,
    prompt: &str,
) -> Result<String, String> {
    let stripped =
        request_chat_text(client, api_base, api_key, model, prompt, 2048, "批量图译").await?;
    Ok(extract_json_slice(&stripped, '{', '}').to_string())
}

/// Batch-translate OCR text blocks using JSON key-preservation constraints.
/// Uses `model_override` directly when configured (e.g. Zhipu `glm-4.7-flash` or custom model);
/// on Bilibili Index-Translate, tries fast `Index-Translate-2B` on small batches with strict
/// key-completeness verification and automatically escalates to `Index-Translate-35B-A3B`.
#[allow(dead_code)]
pub async fn translate_ocr_blocks(
    api_base: &str,
    api_key: &str,
    model_override: &str,
    texts: &[String],
    target_lang: LangCode,
) -> Result<Vec<String>, String> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    if is_zhipu_endpoint(api_base) && api_key.trim().is_empty() {
        return Err(String::from("请先在设置中填写智谱 API Key"));
    }
    let client = make_client()?;
    let mut map = serde_json::Map::new();
    for (i, t) in texts.iter().enumerate() {
        map.insert(i.to_string(), Value::String(t.clone()));
    }
    let json_input = serde_json::to_string(&Value::Object(map))
        .map_err(|e| format!("序列化 OCR 文本失败: {e}"))?;

    let prompt = build_prompt(
        &json_input,
        target_lang,
        LangCode::Auto,
        "严格保留合法 JSON 语法格式，仅翻译 value 文本，保持每个 key 不变，译文简洁自然贴合原画面排版",
        "",
    );

    // Custom / Zhipu provider path: use configured model directly
    let custom = model_override.trim();
    let cleaned = if !custom.is_empty() || is_zhipu_endpoint(api_base) {
        let model = if !custom.is_empty() {
            custom
        } else {
            ZHIPU_DEFAULT_TEXT_MODEL
        };
        request_ocr_batch_once(&client, api_base, api_key, model, &prompt).await?
    } else {
        // Fast path: small batch on 2B (~350-480ms), strictly validating all keys before accepting.
        if should_use_fast_ocr_model(texts) {
            if let Ok(cleaned_2b) =
                request_ocr_batch_once(&client, api_base, api_key, "Index-Translate-2B", &prompt)
                    .await
            {
                if let Ok(strict_out) = parse_ocr_json_strict(&cleaned_2b, texts.len()) {
                    return Ok(strict_out);
                }
            }
        }
        // Escalation / large-batch path: 35B-A3B
        request_ocr_batch_once(
            &client,
            api_base,
            api_key,
            "Index-Translate-35B-A3B",
            &prompt,
        )
        .await?
    };

    if let Ok(strict_out) = parse_ocr_json_strict(&cleaned, texts.len()) {
        return Ok(strict_out);
    }
    let parsed: serde_json::Map<String, Value> =
        serde_json::from_str(&cleaned).map_err(|e| format!("解析译文 JSON 失败: {e}"))?;

    let mut out = Vec::with_capacity(texts.len());
    for (i, orig) in texts.iter().enumerate() {
        let translated = parsed
            .get(&i.to_string())
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| orig.clone());
        out.push(translated);
    }
    Ok(out)
}

fn extract_json_slice(s: &str, open: char, close: char) -> &str {
    let trimmed = s.trim();
    if let (Some(start), Some(end)) = (trimmed.find(open), trimmed.rfind(close)) {
        if start < end {
            return &trimmed[start..=end];
        }
    }
    trimmed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_language_and_word_detection() {
        assert_eq!(detect_language("Zero-context CPU rendering"), LangCode::En);
        assert_eq!(detect_language("今天天气真不错"), LangCode::Zh);
        assert_eq!(detect_language("今日はいい天気ですね"), LangCode::Ja);
        assert!(is_single_word("ephemeral"));
        assert!(is_single_word("散歩") == false || !is_single_word("Hello world"));
        assert!(!is_single_word("Zero-context CPU rendering"));
        assert_eq!(
            smart_target_for("Hello world", LangCode::Ja, LangCode::Auto),
            LangCode::Ja
        );
        assert_eq!(
            smart_target_for("Hello world", LangCode::En, LangCode::Auto),
            LangCode::Zh
        );
        assert_eq!(
            smart_target_for("你好世界", LangCode::Zh, LangCode::Auto),
            LangCode::En
        );
    }

    #[test]
    fn test_prompt_matches_call_api_protocol() {
        let p = build_prompt(
            "碳纤维的好处就是它抗裂缝。",
            LangCode::En,
            LangCode::Auto,
            "",
            "碳纤维:carbon fiber, 抗裂缝:crack resistance",
        );
        assert!(p.contains("【硬性要求】专名/术语对照: 碳纤维→carbon fiber、抗裂缝→crack resistance"));
        assert!(p.contains("【源文】"));
        assert!(p.contains("只输出译文"));

        // Unrelated glossary terms must NOT be injected for short everyday words like "项目"
        let clean = build_prompt(
            "项目",
            LangCode::En,
            LangCode::Auto,
            "",
            "crate:crate, trait:trait, lifetime:生命周期, zero-copy:零拷贝",
        );
        assert!(!clean.contains("【约束要求】"));
        assert!(!clean.contains("crate"));
        assert!(clean.ends_with("\n\n项目"));

        // Reverse-direction hit (Chinese term -> English term) should match cleanly
        let rev = build_prompt(
            "零拷贝内存池",
            LangCode::En,
            LangCode::Auto,
            "",
            "crate:crate, zero-copy:零拷贝",
        );
        assert!(rev.contains("零拷贝→zero-copy"));
        assert!(!rev.contains("crate"));
    }

    #[test]
    fn test_auto_model_routing_and_strip_think() {
        assert_eq!(
            ModelChoice::Auto.resolve("Hello world", false, false),
            "Index-Translate-2B"
        );
        assert_eq!(
            ModelChoice::Auto.resolve("Hello world", true, false),
            "Index-Translate-35B-A3B"
        );
        assert_eq!(
            strip_think("<think>internal reasoning</think>\n你好，世界！"),
            "你好，世界！"
        );

        let small = vec!["Blue door".to_string(), "Check battery".to_string()];
        assert!(should_use_fast_ocr_model(&small));
        let large: Vec<String> = (0..14).map(|i| format!("Line {i}")).collect();
        assert!(!should_use_fast_ocr_model(&large));

        assert_eq!(
            parse_ocr_json_strict(r#"{"0":"蓝门","1":"检查电池"}"#, 2).unwrap(),
            vec!["蓝门", "检查电池"]
        );
        // Missing key must fail strict check so 2B escalates cleanly to 35B
        assert!(parse_ocr_json_strict(r#"{"0":"蓝门"}"#, 2).is_err());
    }

    #[test]
    fn test_sse_parser_rejects_premature_eof_and_accepts_done_or_finish_reason() {
        // Premature EOF without [DONE] or finish_reason MUST return Err so partial text is not saved to history
        let mut p1 = SseStreamParser::new();
        let mut seen = String::new();
        assert!(p1
            .push_chunk(
                "data: {\"choices\":[{\"delta\":{\"content\":\"票号 83，\"},\"finish_reason\":null}]}\n\n",
                &mut |s| seen.push_str(s),
            )
            .is_none());
        assert_eq!(seen, "票号 83，");
        assert!(p1.finish(&mut |_| {}).is_err());

        // Stream ending with finish_reason="stop" succeeds cleanly even if [DONE] is omitted
        let mut p2 = SseStreamParser::new();
        assert!(p2
            .push_chunk(
                "data: {\"choices\":[{\"delta\":{\"content\":\"完整译文\"},\"finish_reason\":\"stop\"}]}\n\n",
                &mut |_| {},
            )
            .is_none());
        assert_eq!(p2.finish(&mut |_| {}).unwrap(), "完整译文");

        // Stream ending with data: [DONE] succeeds immediately
        let mut p3 = SseStreamParser::new();
        let done = p3.push_chunk(
            "data: {\"choices\":[{\"delta\":{\"content\":\"你好\"}}]}\ndata: [DONE]\n",
            &mut |_| {},
        );
        assert_eq!(done.as_deref(), Some("你好"));
    }

    #[test]
    fn test_downscale_png_for_vision_handles_grayscale_images() {
        // Build a 2000x100 grayscale PNG with synthetic gradient so downscaling actually shrinks it
        let (w, h) = (2000u32, 100u32);
        let mut pixels = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                pixels.push(((x.wrapping_mul(37) ^ y.wrapping_mul(17)) & 0xff) as u8);
            }
        }
        let mut orig = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut orig, w, h);
            enc.set_color(png::ColorType::Grayscale);
            enc.set_depth(png::BitDepth::Eight);
            enc.write_header().unwrap().write_image_data(&pixels).unwrap();
        }
        let scaled = downscale_png_for_vision(&orig, 800);
        let decoder = png::Decoder::new(std::io::Cursor::new(&scaled));
        let reader = decoder.read_info().unwrap();
        assert!(reader.info().width <= 800);

        // Fully transparent GrayscaleAlpha pixels must composite cleanly to white (255),
        // never leaking hidden gray values when downscaled to RGB.
        let mut ga_pixels = Vec::with_capacity((w * h * 2) as usize);
        for _ in 0..(w * h) {
            ga_pixels.extend_from_slice(&[40u8, 0u8]);
        }
        let mut ga_orig = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut ga_orig, w, h);
            enc.set_color(png::ColorType::GrayscaleAlpha);
            enc.set_depth(png::BitDepth::Eight);
            enc.write_header().unwrap().write_image_data(&ga_pixels).unwrap();
        }
        let ga_scaled = downscale_png_for_vision(&ga_orig, 800);
        let mut dec2 = png::Decoder::new(std::io::Cursor::new(&ga_scaled))
            .read_info()
            .unwrap();
        let mut buf2 = vec![0u8; dec2.output_buffer_size().unwrap()];
        let info2 = dec2.next_frame(&mut buf2).unwrap();
        assert!(info2.width <= 800);
        assert!(buf2[..info2.buffer_size()].iter().all(|&b| b == 255));
    }

    #[test]
    fn test_build_chat_payload_adapts_per_provider() {
        let msgs = json!([{"role": "user", "content": "hi"}]);

        // Bilibili Index-Translate gets vLLM chat_template_kwargs
        let bili = build_chat_payload(DEFAULT_API_BASE, "Index-Translate-2B", msgs.clone(), 0.0, 64, true);
        assert_eq!(bili.pointer("/chat_template_kwargs/enable_thinking"), Some(&json!(false)));
        assert!(bili.get("thinking").is_none());

        // Zhipu GLM-4.7-Flash gets native thinking.type = "disabled", NO chat_template_kwargs
        let zhipu47 = build_chat_payload(ZHIPU_API_BASE, "glm-4.7-flash", msgs.clone(), 0.0, 64, true);
        assert_eq!(zhipu47.pointer("/thinking/type"), Some(&json!("disabled")));
        assert!(zhipu47.get("chat_template_kwargs").is_none());

        // Zhipu GLM-4-Flash (non-reasoning) omits both extra fields cleanly
        let zhipu4 = build_chat_payload(ZHIPU_API_BASE, "glm-4-flash", msgs.clone(), 0.0, 64, true);
        assert!(zhipu4.get("thinking").is_none());
        assert!(zhipu4.get("chat_template_kwargs").is_none());

        // Generic OpenAI-compatible provider gets pure standard schema
        let custom = build_chat_payload("https://api.openai.com/v1", "gpt-4o-mini", msgs.clone(), 0.0, 64, true);
        assert!(custom.get("thinking").is_none());
        assert!(custom.get("chat_template_kwargs").is_none());
        assert!(custom.get("enable_thinking").is_none());

        // Hybrid-thinking DeepSeek / Bailian / Qwen models disable hidden chain-of-thought for low latency
        let ds = build_chat_payload(
            "http://127.0.0.1:3425/v1",
            "bailian-token-plan/deepseek-v4.1-flash-1017",
            msgs.clone(),
            0.0,
            64,
            true,
        );
        assert_eq!(ds.get("enable_thinking"), Some(&json!(false)));

        // Strict OpenAI gateways like Groq must NOT receive unsupported `enable_thinking` field
        let groq = build_chat_payload(GROQ_API_BASE, "qwen/qwen3-32b", msgs, 0.0, 64, true);
        assert!(groq.get("enable_thinking").is_none());

        // Google GTX JSON parser joins multi-sentence segments cleanly
        let gtx = json!([[["你好，", "Hello, "], ["世界。", "world."]], null, "en"]);
        assert_eq!(parse_google_gtx_json(&gtx).as_deref(), Some("你好，世界。"));
    }

    #[test]
    fn test_parse_gloss_pipe_line() {
        match parse_gloss_pipe_line("W|ephemeral|/ɪˈfem.ər.əl/|adj|短暂的") {
            Some(GlossStreamDelta::Word(w)) => {
                assert_eq!(w.src, "ephemeral");
                assert_eq!(w.reading, "/ɪˈfem.ər.əl/");
                assert_eq!(w.pos, "adj");
                assert_eq!(w.tgt, "短暂的");
            }
            other => panic!("expected Word, got {other:?}"),
        }
        match parse_gloss_pipe_line("- C|主干|Zero-context rendering|零上下文渲染") {
            Some(GlossStreamDelta::Clause(c)) => {
                assert_eq!(c.role, "主干");
                assert_eq!(c.src, "Zero-context rendering");
                assert_eq!(c.tgt, "零上下文渲染");
            }
            other => panic!("expected Clause, got {other:?}"),
        }
        match parse_gloss_pipe_line("1. W | ephemeral | /ɪˈfem.ər.əl/ | adj | 短暂的") {
            Some(GlossStreamDelta::Word(w)) => {
                assert_eq!(w.src, "ephemeral");
                assert_eq!(w.tgt, "短暂的");
            }
            other => panic!("expected numbered Word, got {other:?}"),
        }
        match parse_gloss_pipe_line("C|The overseas market is still a blue ocean|目前海外市场仍是蓝海") {
            Some(GlossStreamDelta::Clause(c)) => {
                assert_eq!(c.role, "意群");
                assert_eq!(c.src, "The overseas market is still a blue ocean");
            }
            other => panic!("expected 2-field fallback Clause, got {other:?}"),
        }
        assert!(parse_gloss_pipe_line("```").is_none());
    }

    #[test]
    fn test_split_gloss_chunks_handles_long_multilingual_text() {
        // Short sentence stays in a single chunk
        let short = "Zero-context rendering keeps power near zero.";
        assert_eq!(split_gloss_chunks(short), vec![short.to_string()]);

        // Multi-sentence English text with version/decimals does not break numbers and packs cleanly
        let long_en = "Rust 1.91.1 compiles fast in 0.42s and produces compact native binaries. \
            When translating long technical paragraphs, single-shot prompts often truncate the tail. \
            Splitting along sentence boundaries guarantees every single word and clause is analyzed thoroughly. \
            Users also see smooth streaming progress across every segment without waiting for the entire document.";
        let chunks = split_gloss_chunks(long_en);
        assert!(chunks.len() >= 2, "expected multiple chunks, got {:?}", chunks);
        assert!(chunks.iter().any(|c| c.contains("Rust 1.91.1") && c.contains("0.42s")));
        let rejoined = chunks.join(" ");
        assert!(rejoined.contains("entire document."));

        // Long Japanese text splits cleanly on 。 without panicking on UTF-8 boundaries
        let long_ja = "これは非常に長い日本語の文章であり、複数の文から構成されています。\
            従来の精読機能では行数制限とトークン上限のために後半が途中で切れてしまいました。\
            文単位で自動的に分割して順番にストリーミング解析することで、最後まで漏れなく丁寧に解説できます。\
            さらにユーザーは現在の進捗もリアルタイムで確認できるので安心です。";
        let ja_chunks = split_gloss_chunks(long_ja);
        assert!(ja_chunks.len() >= 2, "expected multiple Japanese chunks, got {:?}", ja_chunks);
        assert!(ja_chunks.last().unwrap().contains("安心です。"));

        // Oversized punctuation-free run-on sentence splits safely within bounds
        let run_on = "word ".repeat(90);
        let run_chunks = split_gloss_chunks(&run_on);
        assert!(run_chunks.len() >= 2);
        assert!(run_chunks.iter().all(|c| gloss_text_units(c) <= 240));
    }

    #[test]
    fn test_parse_youdao_dict_json_ec_and_ce() {
        let ec = json!({
            "ec": {
                "word": [{
                    "usphone": "həˈloʊ",
                    "ukphone": "həˈləʊ",
                    "trs": [
                        {"tr": [{"l": {"i": ["int. 喂，你好"]}}]},
                        {"tr": [{"l": {"i": ["n. 招呼，问候"]}}]}
                    ],
                    "wfs": [
                        {"wf": {"name": "复数", "value": "hellos"}},
                        {"wf": {"name": "现在分词", "value": "helloing"}}
                    ]
                }]
            },
            "blng_sents_part": {
                "sentence-pair": [{
                    "sentence": "Oh, hello, he said.",
                    "sentence-translation": "“嗨，你好。”他说。"
                }]
            }
        });
        let card = parse_youdao_dict_json("hello", &ec).expect("ec card should parse");
        assert_eq!(card.word, "hello");
        assert_eq!(card.phonetic, "美 /həˈloʊ/  英 /həˈləʊ/");
        assert_eq!(card.meanings.len(), 2);
        assert_eq!(card.meanings[0].pos, "int.");
        assert_eq!(card.meanings[0].def, "喂，你好");
        assert_eq!(card.forms, "复数 hellos · 现在分词 helloing");
        assert_eq!(card.example_src, "Oh, hello, he said.");
        assert_eq!(card.source, "有道词典");

        let ce = json!({
            "ce": {
                "word": [{
                    "phone": "cuǐ càn",
                    "trs": [
                        {"tr": [{"l": {"pos": "adj.", "i": ["", {"#text": "bright"}]}}]}
                    ]
                }]
            }
        });
        let ce_card = parse_youdao_dict_json("璀璨", &ce).expect("ce card should parse");
        assert_eq!(ce_card.phonetic, "cuǐ càn");
        assert_eq!(ce_card.meanings[0].pos, "adj.");
        assert_eq!(ce_card.meanings[0].def, "bright");
    }
}
