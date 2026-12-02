use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;

use crate::app::{DisplayMode, TranslateStyle};
use crate::theme::{Density, PaletteId};
use crate::translate::{
    DEFAULT_API_BASE, ModelChoice, ZHIPU_DEFAULT_TEXT_MODEL,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum TranslateProvider {
    #[default]
    BilibiliIndex,
    ZhipuFree,
    CustomOpenAi,
}

impl TranslateProvider {
    pub const ALL: [(TranslateProvider, &'static str); 3] = [
        (
            TranslateProvider::BilibiliIndex,
            "B 站 Index-Translate（免费免 Key 直连）",
        ),
        (
            TranslateProvider::ZhipuFree,
            "智谱 BigModel 免费 Flash（需免费 API Key）",
        ),
        (
            TranslateProvider::CustomOpenAi,
            "自定义 OpenAI 兼容接口",
        ),
    ];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TtsProvider {
    System,
    OpenAiApi,
    Disabled,
}

impl TtsProvider {
    pub const ALL: [(TtsProvider, &'static str); 3] = [
        (TtsProvider::System, "系统原生离线（macOS / Win / Linux）"),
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
        Self::path()
            .and_then(|p| fs::read_to_string(p).ok())
            .and_then(|raw| serde_json::from_str::<AppConfig>(&raw).ok())
            .unwrap_or_default()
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
