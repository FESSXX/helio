use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use crate::app::{DisplayMode, TranslateStyle};
use crate::theme::{Density, PaletteId};
use crate::translate::{
    BAILIAN_TOKEN_PLAN_API_BASE, BAILIAN_TOKEN_PLAN_DEFAULT_MODEL, BAILIAN_TOKEN_PLAN_KEYS_URL,
    BAILIAN_TOKEN_PLAN_MODELS, DEFAULT_API_BASE, GEMINI_API_BASE, GEMINI_DEFAULT_MODEL,
    GEMINI_FREE_MODELS, GEMINI_KEYS_URL, GOOGLE_FREE_API_BASE, GROQ_API_BASE, GROQ_DEFAULT_MODEL,
    GROQ_FREE_MODELS, GROQ_KEYS_URL, MODELSCOPE_API_BASE, MODELSCOPE_DEFAULT_MODEL,
    MODELSCOPE_FREE_MODELS, MODELSCOPE_KEYS_URL, MYMEMORY_FREE_API_BASE, ModelChoice,
    OPENROUTER_API_BASE, OPENROUTER_DEFAULT_MODEL, OPENROUTER_FREE_MODELS, OPENROUTER_KEYS_URL,
    SILICONFLOW_API_BASE, SILICONFLOW_DEFAULT_MODEL, SILICONFLOW_FREE_MODELS, SILICONFLOW_KEYS_URL,
    ZHIPU_API_BASE, ZHIPU_API_KEYS_URL, ZHIPU_DEFAULT_TEXT_MODEL, ZHIPU_FREE_MODELS,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum TranslateProvider {
    // --- Free · No API Key Required ---
    #[default]
    BilibiliIndex,
    GoogleFree,
    MyMemoryFree,
    // --- Free Tier / Subscription Plans · Own API Key Required (with quick-jump link) ---
    ZhipuFree,
    SiliconFlowFree,
    ModelScopeFree,
    BailianTokenPlan,
    GroqFree,
    GeminiFree,
    OpenRouterFree,
    // --- Custom OpenAI-Compatible Endpoint ---
    CustomOpenAi,
}

impl TranslateProvider {
    pub const KEYLESS_GROUP: [(TranslateProvider, &'static str); 3] = [
        (TranslateProvider::BilibiliIndex, "B站 Index-Translate"),
        (TranslateProvider::GoogleFree, "Google 翻译"),
        (TranslateProvider::MyMemoryFree, "MyMemory"),
    ];

    pub const FREE_KEY_GROUP: [(TranslateProvider, &'static str); 7] = [
        (TranslateProvider::ZhipuFree, "智谱 BigModel"),
        (TranslateProvider::SiliconFlowFree, "硅基流动"),
        (TranslateProvider::ModelScopeFree, "魔搭 ModelScope"),
        (TranslateProvider::BailianTokenPlan, "百炼 Token Plan"),
        (TranslateProvider::GroqFree, "Groq LPU"),
        (TranslateProvider::GeminiFree, "Google Gemini"),
        (TranslateProvider::OpenRouterFree, "OpenRouter"),
    ];

    pub fn short_name(self) -> &'static str {
        match self {
            Self::BilibiliIndex => "B站 Index-Translate",
            Self::GoogleFree => "Google 翻译",
            Self::MyMemoryFree => "MyMemory",
            Self::ZhipuFree => "智谱 BigModel",
            Self::SiliconFlowFree => "硅基流动 SiliconFlow",
            Self::ModelScopeFree => "魔搭 ModelScope",
            Self::BailianTokenPlan => "百炼 Token Plan",
            Self::GroqFree => "Groq LPU",
            Self::GeminiFree => "Google Gemini",
            Self::OpenRouterFree => "OpenRouter",
            Self::CustomOpenAi => "自定义 OpenAI",
        }
    }

    pub fn storage_key(self) -> &'static str {
        match self {
            Self::BilibiliIndex => "bilibili",
            Self::GoogleFree => "google_free",
            Self::MyMemoryFree => "mymemory_free",
            Self::ZhipuFree => "zhipu",
            Self::SiliconFlowFree => "siliconflow",
            Self::ModelScopeFree => "modelscope",
            Self::BailianTokenPlan => "bailian_token_plan",
            Self::GroqFree => "groq",
            Self::GeminiFree => "gemini",
            Self::OpenRouterFree => "openrouter",
            Self::CustomOpenAi => "custom",
        }
    }

    pub fn is_keyless(self) -> bool {
        matches!(self, Self::BilibiliIndex | Self::GoogleFree | Self::MyMemoryFree)
    }

    pub fn is_free_with_key(self) -> bool {
        matches!(
            self,
            Self::ZhipuFree
                | Self::SiliconFlowFree
                | Self::ModelScopeFree
                | Self::BailianTokenPlan
                | Self::GroqFree
                | Self::GeminiFree
                | Self::OpenRouterFree
        )
    }

    pub fn api_base_url(self) -> &'static str {
        match self {
            Self::BilibiliIndex => DEFAULT_API_BASE,
            Self::GoogleFree => GOOGLE_FREE_API_BASE,
            Self::MyMemoryFree => MYMEMORY_FREE_API_BASE,
            Self::ZhipuFree => ZHIPU_API_BASE,
            Self::SiliconFlowFree => SILICONFLOW_API_BASE,
            Self::ModelScopeFree => MODELSCOPE_API_BASE,
            Self::BailianTokenPlan => BAILIAN_TOKEN_PLAN_API_BASE,
            Self::GroqFree => GROQ_API_BASE,
            Self::GeminiFree => GEMINI_API_BASE,
            Self::OpenRouterFree => OPENROUTER_API_BASE,
            Self::CustomOpenAi => "",
        }
    }

    pub fn default_model(self) -> &'static str {
        match self {
            Self::ZhipuFree => ZHIPU_DEFAULT_TEXT_MODEL,
            Self::SiliconFlowFree => SILICONFLOW_DEFAULT_MODEL,
            Self::ModelScopeFree => MODELSCOPE_DEFAULT_MODEL,
            Self::BailianTokenPlan => BAILIAN_TOKEN_PLAN_DEFAULT_MODEL,
            Self::GroqFree => GROQ_DEFAULT_MODEL,
            Self::GeminiFree => GEMINI_DEFAULT_MODEL,
            Self::OpenRouterFree => OPENROUTER_DEFAULT_MODEL,
            _ => "",
        }
    }

    pub fn preset_models(self) -> &'static [&'static str] {
        match self {
            Self::ZhipuFree => &ZHIPU_FREE_MODELS,
            Self::SiliconFlowFree => &SILICONFLOW_FREE_MODELS,
            Self::ModelScopeFree => &MODELSCOPE_FREE_MODELS,
            Self::BailianTokenPlan => &BAILIAN_TOKEN_PLAN_MODELS,
            Self::GroqFree => &GROQ_FREE_MODELS,
            Self::GeminiFree => &GEMINI_FREE_MODELS,
            Self::OpenRouterFree => &OPENROUTER_FREE_MODELS,
            _ => &[],
        }
    }

    pub fn key_signup_url(self) -> Option<&'static str> {
        match self {
            Self::ZhipuFree => Some(ZHIPU_API_KEYS_URL),
            Self::SiliconFlowFree => Some(SILICONFLOW_KEYS_URL),
            Self::ModelScopeFree => Some(MODELSCOPE_KEYS_URL),
            Self::BailianTokenPlan => Some(BAILIAN_TOKEN_PLAN_KEYS_URL),
            Self::GroqFree => Some(GROQ_KEYS_URL),
            Self::GeminiFree => Some(GEMINI_KEYS_URL),
            Self::OpenRouterFree => Some(OPENROUTER_KEYS_URL),
            _ => None,
        }
    }

    pub fn quota_summary(self) -> &'static str {
        match self {
            Self::BilibiliIndex => {
                "免费 · 免 Key · 开箱即用（B 站开源大模型，全功能支持流式、风格约束与逐词精读）"
            }
            Self::GoogleFree => {
                "免费 · 免 Key · 开箱即用（Google 公开 GTX 接口 + 自动回退，全语种高速；国内可能需代理；逐词精读自动复用免 Key 模型）"
            }
            Self::MyMemoryFree => {
                "免费 · 免 Key · 开箱即用（欧洲开放翻译记忆库，国内可直连，免 Key 每日 5,000 字符；逐词精读自动复用免 Key 模型）"
            }
            Self::ZhipuFree => {
                "免费 · 需自备 Key（智谱官方 Flash 档永久免费不限量，限 1 并发；自动关闭思考提速）"
            }
            Self::SiliconFlowFree => {
                "免费 · 需自备 Key（硅基流动国内直连极快，Qwen2.5-7B / Qwen3-8B / GLM-4-9B 永久免费）"
            }
            Self::ModelScopeFree => {
                "免费 · 需自备 Key（阿里魔搭社区实名后每日约 2,000 次免费调用，可用 Qwen2.5-72B / DeepSeek-V3）"
            }
            Self::BailianTokenPlan => {
                "阿里云百炼 Token Plan 订阅套餐（北京 MaaS 端点，支持 Qwen3.8-Flash / Qwen3.7-Plus / Qwen4-Max；同 Key 可直接复用于 Qwen-TTS）"
            }
            Self::GroqFree => {
                "免费 · 需自备 Key（Groq LPU 超高速 300+ tok/s，无需绑卡，每日最高 14,400 次免费请求）"
            }
            Self::GeminiFree => {
                "免费 · 需自备 Key（Google AI Studio 每日免费配额，Gemini 2.5 Flash 译文自然度极高）"
            }
            Self::OpenRouterFree => {
                "免费 · 需自备 Key（OpenRouter 每日 50 次免费模型池调用，支持一键聚合多款开源大模型）"
            }
            Self::CustomOpenAi => {
                "自定义任意 OpenAI 兼容 /v1 端点（DeepSeek、通义、本地 Ollama、自建中转网关等）"
            }
        }
    }
}

pub const TTS_SUPPORTED_LANGS: [(&str, &str); 6] = [
    ("zh", "中文"),
    ("en", "英语"),
    ("ja", "日语"),
    ("ko", "韩语"),
    ("fr", "法语"),
    ("de", "德语"),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TtsProvider {
    System,
    FishAudio,
    QwenTts,
    OpenAiApi,
    Disabled,
}

impl TtsProvider {
    pub const ALL: [(TtsProvider, &'static str); 5] = [
        (TtsProvider::System, "系统原生离线（macOS / Win / Linux）"),
        (TtsProvider::FishAudio, "Fish Audio（拟真多语种 / 音色克隆）"),
        (TtsProvider::QwenTts, "通义千问 Qwen-TTS（百炼 DashScope）"),
        (TtsProvider::OpenAiApi, "OpenAI 兼容 TTS 接口（跨平台）"),
        (TtsProvider::Disabled, "关闭语音朗读"),
    ];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OcrProvider {
    Auto,
    SystemNative,
    VisionLlm,
}

impl OcrProvider {
    pub const ALL: [(OcrProvider, &'static str); 3] = [
        (OcrProvider::Auto, "自动（原生 OCR 优先 → 视觉模型兜底）"),
        (OcrProvider::SystemNative, "仅系统原生离线 OCR"),
        (OcrProvider::VisionLlm, "多模态视觉大模型（全平台通用）"),
    ];
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub palette: PaletteId,
    pub liquid_glass: bool,
    pub window_opacity: f64,
    pub font_size: f64,
    pub density: Density,
    pub display_mode: DisplayMode,
    pub hotkey_popup_mode: DisplayMode,
    pub auto_selection_icon: bool,
    pub model: ModelChoice,
    pub style: TranslateStyle,
    pub auto_dict_card: bool,
    pub auto_copy_result: bool,
    pub auto_gloss: bool,
    pub tts_provider: TtsProvider,
    pub tts_rate: f64,
    pub tts_api_base: String,
    pub tts_api_key: String,
    pub tts_model: String,
    pub tts_voice: String,
    pub fish_api_base: String,
    pub fish_api_key: String,
    pub fish_model: String,
    pub fish_reference_id: String,
    pub qwen_tts_api_base: String,
    pub qwen_tts_api_key: String,
    pub qwen_tts_model: String,
    pub qwen_tts_voice: String,
    pub tts_cloud_foreign_only: bool,
    pub tts_cloud_langs: Vec<String>,
    pub tts_fallback_offline: bool,
    pub tts_lang_voices: BTreeMap<String, String>,
    pub ocr_provider: OcrProvider,
    pub ocr_api_base: String,
    pub ocr_api_key: String,
    pub ocr_model: String,
    pub hide_on_close: bool,
    pub show_in_dock: bool,
    pub always_on_top: bool,
    pub translate_provider: TranslateProvider,
    pub api_base: String,
    pub api_key: String,
    pub zhipu_api_key: String,
    pub zhipu_model: String,
    pub custom_model: String,
    pub provider_keys: BTreeMap<String, String>,
    pub provider_models: BTreeMap<String, String>,
    pub preset_rust_dev: bool,
    pub preset_ai_paper: bool,
    pub preset_jp_acg: bool,
    pub blacklist_apps: Vec<String>,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            palette: PaletteId::Sky,
            liquid_glass: false,
            window_opacity: 1.0,
            font_size: 14.0,
            density: Density::Standard,
            display_mode: DisplayMode::Editorial,
            hotkey_popup_mode: DisplayMode::Compact,
            auto_selection_icon: true,
            model: ModelChoice::Auto,
            style: TranslateStyle::Natural,
            auto_dict_card: true,
            auto_copy_result: false,
            auto_gloss: false,
            tts_provider: TtsProvider::System,
            tts_rate: 190.0,
            tts_api_base: String::new(),
            tts_api_key: String::new(),
            tts_model: String::from("tts-1"),
            tts_voice: String::from("alloy"),
            fish_api_base: String::new(),
            fish_api_key: String::new(),
            fish_model: String::from("s3-pro"),
            fish_reference_id: String::new(),
            qwen_tts_api_base: String::new(),
            qwen_tts_api_key: String::new(),
            qwen_tts_model: String::from("qwen3-tts-flash"),
            qwen_tts_voice: String::from("Cherry"),
            tts_cloud_foreign_only: false,
            tts_cloud_langs: TTS_SUPPORTED_LANGS
                .iter()
                .map(|(k, _)| (*k).to_string())
                .collect(),
            tts_fallback_offline: true,
            tts_lang_voices: BTreeMap::new(),
            ocr_provider: OcrProvider::Auto,
            ocr_api_base: String::new(),
            ocr_api_key: String::new(),
            ocr_model: String::new(),
            hide_on_close: true,
            show_in_dock: false,
            always_on_top: false,
            translate_provider: TranslateProvider::BilibiliIndex,
            api_base: DEFAULT_API_BASE.to_string(),
            api_key: String::new(),
            zhipu_api_key: String::new(),
            zhipu_model: ZHIPU_DEFAULT_TEXT_MODEL.to_string(),
            custom_model: String::new(),
            provider_keys: BTreeMap::new(),
            provider_models: BTreeMap::new(),
            preset_rust_dev: true,
            preset_ai_paper: false,
            preset_jp_acg: false,
            blacklist_apps: vec![
                String::from("Terminal"),
                String::from("iTerm2"),
                String::from("Figma"),
            ],
        }
    }
}

impl AppConfig {
    pub const KNOWN_BLACKLIST_CANDIDATES: [&'static str; 6] = [
        "Terminal",
        "iTerm2",
        "Visual Studio Code",
        "Xcode",
        "Figma",
        "Warp",
    ];

    fn path() -> Option<PathBuf> {
        let home = std::env::var_os("HOME")?;
        Some(PathBuf::from(home).join(".config").join("helio").join("config.json"))
    }

    pub fn load() -> Self {
        let mut cfg = Self::path()
            .and_then(|p| fs::read_to_string(p).ok())
            .and_then(|raw| serde_json::from_str::<AppConfig>(&raw).ok())
            .unwrap_or_default();
        // Seamless one-time migration from legacy `tts_cloud_foreign_only` switch
        if cfg.tts_cloud_foreign_only {
            cfg.tts_cloud_langs.retain(|k| k != "zh");
            cfg.tts_cloud_foreign_only = false;
        }
        cfg
    }

    pub fn save(&self) {
        let Some(path) = Self::path() else { return };
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let _ = fs::write(path, json);
        }
    }

    pub fn provider_key(&self, p: TranslateProvider) -> String {
        match p {
            TranslateProvider::ZhipuFree => self.zhipu_api_key.trim().to_string(),
            TranslateProvider::CustomOpenAi => self.api_key.trim().to_string(),
            _ if p.is_free_with_key() => self
                .provider_keys
                .get(p.storage_key())
                .map(|s| s.trim().to_string())
                .unwrap_or_default(),
            _ => String::new(),
        }
    }

    pub fn provider_key_mut(&mut self, p: TranslateProvider) -> &mut String {
        match p {
            TranslateProvider::ZhipuFree => &mut self.zhipu_api_key,
            TranslateProvider::CustomOpenAi => &mut self.api_key,
            _ => self
                .provider_keys
                .entry(p.storage_key().to_string())
                .or_default(),
        }
    }

    pub fn provider_model(&self, p: TranslateProvider) -> String {
        let raw = match p {
            TranslateProvider::ZhipuFree => self.zhipu_model.trim(),
            TranslateProvider::CustomOpenAi => self.custom_model.trim(),
            _ if p.is_free_with_key() => self
                .provider_models
                .get(p.storage_key())
                .map(String::as_str)
                .unwrap_or("")
                .trim(),
            _ => "",
        };
        if raw.is_empty() {
            p.default_model().to_string()
        } else {
            raw.to_string()
        }
    }

    pub fn provider_model_mut(&mut self, p: TranslateProvider) -> &mut String {
        match p {
            TranslateProvider::ZhipuFree => &mut self.zhipu_model,
            TranslateProvider::CustomOpenAi => &mut self.custom_model,
            _ => self
                .provider_models
                .entry(p.storage_key().to_string())
                .or_insert_with(|| p.default_model().to_string()),
        }
    }

    pub fn tts_lang_voice(&self, provider_key: &str, lang_key: &str) -> Option<String> {
        let key = format!("{provider_key}:{lang_key}");
        self.tts_lang_voices
            .get(&key)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    }

    pub fn tts_lang_voice_mut(&mut self, provider_key: &str, lang_key: &str) -> &mut String {
        self.tts_lang_voices
            .entry(format!("{provider_key}:{lang_key}"))
            .or_default()
    }

    pub fn is_cloud_tts_lang_enabled(&self, lang_key: &str) -> bool {
        self.tts_cloud_langs.iter().any(|k| k == lang_key)
    }

    pub fn toggle_cloud_tts_lang(&mut self, lang_key: &str) {
        if let Some(pos) = self.tts_cloud_langs.iter().position(|k| k == lang_key) {
            self.tts_cloud_langs.remove(pos);
        } else {
            self.tts_cloud_langs.push(lang_key.to_string());
        }
    }

    pub fn merged_glossary(&self, custom: &str) -> String {
        let mut parts = Vec::new();
        if self.preset_rust_dev {
            parts.push("crate:crate, trait:trait, lifetime:生命周期, borrow checker:借用检查器, zero-copy:零拷贝, GPU context:GPU 上下文, presentation buffer:显示缓冲区");
        }
        if self.preset_ai_paper {
            parts.push("transformer:Transformer, attention:注意力机制, hallucination:幻觉, fine-tuning:微调, token:token, throughput:吞吐量, latency:延迟");
        }
        if self.preset_jp_acg {
            parts.push("先輩:前辈, 異世界:异世界, 攻略:攻略, 推し:本命/推, 尊い:太戳了/尊");
        }
        if !custom.trim().is_empty() {
            parts.push(custom.trim());
        }
        parts.join(", ")
    }

    pub fn add_blacklist(&mut self, app_name: &str) {
        let trimmed = app_name.trim();
        if trimmed.is_empty() {
            return;
        }
        if !self
            .blacklist_apps
            .iter()
            .any(|x| x.eq_ignore_ascii_case(trimmed))
        {
            self.blacklist_apps.push(trimmed.to_string());
            self.save();
        }
    }

    pub fn toggle_blacklist(&mut self, app_name: &str) {
        if let Some(pos) = self
            .blacklist_apps
            .iter()
            .position(|x| x.eq_ignore_ascii_case(app_name))
        {
            self.blacklist_apps.remove(pos);
        } else {
            self.blacklist_apps.push(app_name.to_string());
        }
        self.save();
    }

    pub fn is_blacklisted(&self, app_name: &str) -> bool {
        let low = app_name.trim().to_lowercase();
        if low.is_empty() {
            return false;
        }
        self.blacklist_apps
            .iter()
            .any(|b| low.contains(&b.to_lowercase()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_glossary_presets_and_blacklist() {
        let mut cfg = AppConfig::default();
        assert!(cfg.preset_rust_dev);
        assert!(!cfg.preset_ai_paper);
        let merged = cfg.merged_glossary("Helio:Helio");
        assert!(merged.contains("borrow checker:借用检查器"));
        assert!(merged.contains("Helio:Helio"));
        assert!(!merged.contains("hallucination:幻觉"));

        cfg.preset_ai_paper = true;
        assert!(cfg.merged_glossary("").contains("hallucination:幻觉"));

        assert!(cfg.is_blacklisted("Terminal"));
        assert!(cfg.is_blacklisted("iTerm2"));
        assert!(!cfg.is_blacklisted("Safari"));
    }
}
