//! Cross-platform pluggable TTS engine for Helio:
//! - `System`: macOS `/usr/bin/say`, Windows built-in SAPI (`System.Speech`), Linux `espeak-ng`/`espeak`/`spd-say`.
//! - `FishAudio`: Fish Audio REST API (`POST https://api.fish.audio/v1/tts`, `model` header, optional `reference_id`).
//! - `QwenTts`: Alibaba Cloud DashScope / 百炼 Qwen-TTS (`qwen3-tts-flash`, `qwen-tts`, Beijing & Singapore regions).
//! - `OpenAiApi`: Cross-platform OpenAI-compatible `/audio/speech` (OpenAI `tts-1`, CosyVoice, Kokoro, Edge-TTS proxy, etc.).
//! - `Disabled`: Silent no-op.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::process::{Child, Command};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use base64::Engine;
use serde_json::{Value, json};
use tokio::runtime::Runtime;

use crate::app::{AsyncEvent, SharedBridge};
use crate::config::{AppConfig, TranslateProvider, TtsProvider};
use crate::translate::{LangCode, detect_language};

pub const FISH_AUDIO_DEFAULT_BASE: &str = "https://api.fish.audio";
pub const FISH_AUDIO_DEFAULT_MODEL: &str = "s3-pro";
pub const FISH_AUDIO_PRESET_MODELS: [&str; 4] = ["s3-pro", "s2-pro", "s1", "s2.1-pro-free"];
pub const FISH_AUDIO_KEYS_URL: &str = "https://fish.audio/go-api/";
pub const FISH_AUDIO_VOICES_URL: &str = "https://fish.audio/discovery/";

pub const QWEN_TTS_DEFAULT_BASE: &str = "https://dashscope.aliyuncs.com";
pub const QWEN_TTS_INTL_BASE: &str = "https://dashscope-intl.aliyuncs.com";
pub const QWEN_TTS_TOKEN_PLAN_CN_BASE: &str = "https://token-plan.cn-beijing.maas.aliyuncs.com";
pub const QWEN_TTS_TOKEN_PLAN_INTL_BASE: &str = "https://token-plan.ap-southeast-1.maas.aliyuncs.com";
pub const QWEN_TTS_DEFAULT_MODEL: &str = "qwen3-tts-flash";
pub const QWEN_TTS_DEFAULT_VOICE: &str = "Cherry";
pub const QWEN_TOKEN_PLAN_DEFAULT_MODEL: &str = "qwen-audio-3.0-tts-plus";
pub const QWEN_TOKEN_PLAN_DEFAULT_VOICE: &str = "longanlingxin";
pub const QWEN_TTS_PRESET_MODELS: [&str; 4] = [
    "qwen3-tts-flash",
    "qwen3-tts-instruct-flash",
    "qwen-tts-latest",
    "qwen-tts",
];
pub const QWEN_TOKEN_PLAN_PRESET_MODELS: [&str; 1] = ["qwen-audio-3.0-tts-plus"];
pub const QWEN_TTS_PRESET_VOICES: [(&str, &str); 7] = [
    ("Cherry", "Cherry · 甜美女声"),
    ("Ethan", "Ethan · 温和男声"),
    ("Serena", "Serena · 温柔女声"),
    ("Chelsie", "Chelsie · 清亮女声"),
    ("Jennifer", "Jennifer · 英文女声"),
    ("Ryan", "Ryan · 英文男声"),
    ("Ono_Anna", "Ono_Anna · 日语女声"),
];
pub const QWEN_TOKEN_PLAN_PRESET_VOICES: [(&str, &str); 3] = [
    ("longanlingxin", "longanlingxin · 温柔女声"),
    ("longanlufeng", "longanlufeng · 稳重男声"),
    ("longanhuan_v3.6", "longanhuan_v3.6 · 元气女声"),
];
pub const QWEN_TTS_KEYS_URL: &str = "https://bailian.console.aliyun.com/?tab=model#/api-key";

static AUDIO_CHILD: OnceLock<Mutex<Option<Child>>> = OnceLock::new();
static TTS_REQ_GEN: AtomicU64 = AtomicU64::new(1);

const TTS_CACHE_TTL: Duration = Duration::from_secs(30 * 60);
const TTS_CACHE_MAX_ENTRIES: usize = 64;
const TTS_CACHE_MAX_BYTES: usize = 32 * 1024 * 1024;
const TTS_CACHE_MAX_ITEM_BYTES: usize = 8 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct TtsCacheKey {
    provider: &'static str,
    endpoint: String,
    model: String,
    voice: String,
    lang_type: &'static str,
    speed_centi: u16,
    text: String,
}

struct TtsCacheEntry {
    key: TtsCacheKey,
    bytes: Arc<Vec<u8>>,
    created_at: Instant,
}

struct TtsAudioCache {
    entries: VecDeque<TtsCacheEntry>,
    total_bytes: usize,
    ttl: Duration,
    max_entries: usize,
    max_bytes: usize,
}

impl TtsAudioCache {
    fn new(ttl: Duration, max_entries: usize, max_bytes: usize) -> Self {
        Self {
            entries: VecDeque::new(),
            total_bytes: 0,
            ttl,
            max_entries,
            max_bytes,
        }
    }

    fn purge_expired(&mut self, now: Instant) {
        let ttl = self.ttl;
        self.entries.retain(|e| {
            let alive = now.saturating_duration_since(e.created_at) < ttl;
            if !alive {
                self.total_bytes = self.total_bytes.saturating_sub(e.bytes.len());
            }
            alive
        });
    }

    fn get(&mut self, key: &TtsCacheKey, now: Instant) -> Option<Arc<Vec<u8>>> {
        self.purge_expired(now);
        let pos = self.entries.iter().position(|e| &e.key == key)?;
        let entry = self.entries.remove(pos)?;
        let bytes = Arc::clone(&entry.bytes);
        self.entries.push_front(entry);
        Some(bytes)
    }

    fn insert(&mut self, key: TtsCacheKey, bytes: Vec<u8>, now: Instant) {
        if bytes.is_empty() || bytes.len() > TTS_CACHE_MAX_ITEM_BYTES {
            return;
        }
        self.purge_expired(now);
        if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            if let Some(old) = self.entries.remove(pos) {
                self.total_bytes = self.total_bytes.saturating_sub(old.bytes.len());
            }
        }
        let len = bytes.len();
        while self.entries.len() >= self.max_entries
            || self.total_bytes.saturating_add(len) > self.max_bytes
        {
            let Some(evicted) = self.entries.pop_back() else {
                break;
            };
            self.total_bytes = self.total_bytes.saturating_sub(evicted.bytes.len());
        }
        self.total_bytes += len;
        self.entries.push_front(TtsCacheEntry {
            key,
            bytes: Arc::new(bytes),
            created_at: now,
        });
    }
}

fn global_tts_cache() -> &'static Mutex<TtsAudioCache> {
    static CACHE: OnceLock<Mutex<TtsAudioCache>> = OnceLock::new();
    CACHE.get_or_init(|| {
        Mutex::new(TtsAudioCache::new(
            TTS_CACHE_TTL,
            TTS_CACHE_MAX_ENTRIES,
            TTS_CACHE_MAX_BYTES,
        ))
    })
}

fn tts_cache_get(key: &TtsCacheKey) -> Option<Arc<Vec<u8>>> {
    global_tts_cache()
        .lock()
        .ok()
        .and_then(|mut c| c.get(key, Instant::now()))
}

fn tts_cache_put(key: TtsCacheKey, bytes: Vec<u8>) {
    if let Ok(mut c) = global_tts_cache().lock() {
        c.insert(key, bytes, Instant::now());
    }
}

fn speed_to_centi(speed: f32) -> u16 {
    (speed.clamp(0.5, 2.0) * 100.0).round() as u16
}

fn tts_http_client() -> Result<reqwest::Client, String> {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    if let Some(c) = CLIENT.get() {
        return Ok(c.clone());
    }
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .pool_idle_timeout(std::time::Duration::from_secs(30))
        .tcp_nodelay(true)
        .build()
        .map_err(|e| format!("客户端初始化失败: {e}"))?;
    let _ = CLIENT.set(client.clone());
    Ok(client)
}

fn next_tts_gen() -> u64 {
    TTS_REQ_GEN.fetch_add(1, Ordering::SeqCst) + 1
}

fn current_tts_gen() -> u64 {
    TTS_REQ_GEN.load(Ordering::SeqCst)
}

fn stop_previous_audio() {
    let lock = AUDIO_CHILD.get_or_init(|| Mutex::new(None));
    if let Ok(mut slot) = lock.lock() {
        if let Some(mut prev) = slot.take() {
            let _ = prev.kill();
            let _ = prev.try_wait();
        }
    }
}

fn store_audio_child(child: Child) {
    let lock = AUDIO_CHILD.get_or_init(|| Mutex::new(None));
    if let Ok(mut slot) = lock.lock() {
        *slot = Some(child);
    }
}

/// Human-readable description of the native offline TTS engine on the current OS.
pub fn system_tts_label() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "macOS 原生离线语音（say）"
    }
    #[cfg(target_os = "windows")]
    {
        "Windows 原生离线语音（System.Speech SAPI）"
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        "Linux 本地语音（espeak-ng / spd-say）"
    }
}

pub(crate) fn tts_lang_key(lang: LangCode) -> &'static str {
    match lang {
        LangCode::Zh => "zh",
        LangCode::Ja => "ja",
        LangCode::Ko => "ko",
        LangCode::Fr => "fr",
        LangCode::De => "de",
        LangCode::En | LangCode::Auto => "en",
    }
}

pub(crate) fn qwen_language_type(lang: LangCode) -> &'static str {
    match lang {
        LangCode::Zh => "Chinese",
        LangCode::En => "English",
        LangCode::Ja => "Japanese",
        LangCode::Ko => "Korean",
        LangCode::Fr => "French",
        LangCode::De => "German",
        LangCode::Auto => "Auto",
    }
}

/// Detect the spoken language of `text` across all 6 supported TTS languages (`zh`/`en`/`ja`/`ko`/`fr`/`de`),
/// honoring an explicit Latin-script `hint` (e.g. `Fr`/`De`/`En`) when CJK/Kana/Hangul script isn't present.
pub(crate) fn detect_tts_language(text: &str, hint: Option<LangCode>) -> LangCode {
    let base = detect_language(text);
    if matches!(base, LangCode::Zh | LangCode::Ja | LangCode::Ko) {
        return base;
    }
    if let Some(h) = hint {
        if matches!(h, LangCode::En | LangCode::Fr | LangCode::De) {
            return h;
        }
    }
    if text
        .chars()
        .any(|c| matches!(c, 'ä' | 'ö' | 'ü' | 'ß' | 'Ä' | 'Ö' | 'Ü'))
    {
        return LangCode::De;
    }
    if text.chars().any(|c| {
        matches!(
            c,
            'é' | 'è' | 'ê' | 'ë' | 'à' | 'â' | 'ç' | 'ù' | 'û' | 'ô' | 'î' | 'ï' | 'œ' | 'æ'
                | 'É' | 'È' | 'Ê' | 'À' | 'Ç'
        )
    }) {
        return LangCode::Fr;
    }
    LangCode::En
}

/// Resolve voice / reference_id for `lang` using per-language override if configured,
/// falling back to the provider's default voice.
pub(crate) fn resolve_voice_for_lang(
    cfg: &AppConfig,
    provider_key: &str,
    default_voice: &str,
    lang: LangCode,
) -> (String, bool) {
    if let Some(custom) = cfg.tts_lang_voice(provider_key, tts_lang_key(lang)) {
        (custom, true)
    } else {
        (default_voice.trim().to_string(), false)
    }
}

pub(crate) fn is_qwen_token_plan_mode(api_base: &str, model: &str) -> bool {
    api_base.to_ascii_lowercase().contains("maas.aliyuncs.com")
        || model.trim().to_ascii_lowercase().starts_with("qwen-audio-")
}

/// Guard Qwen-TTS voices against engine/language mismatches:
/// - Token Plan (`qwen-audio-3.0-tts-plus` / `[cosyvoice:]` SpeechSynthesizer) rejects `qwen3-tts`
///   voices like `Cherry`/`Ethan`/`Ono_Anna` with Engine error [411] -> auto-map to `longanlingxin`.
/// - Standard DashScope (`qwen3-tts-flash`) rejects `long*` CosyVoice voices -> auto-map to `Cherry`,
///   and protects single-language preset voices (`Ono_Anna`, `Jennifer`, `Ryan`, `Sohee`) on other languages.
pub(crate) fn resolve_qwen_voice_for_lang(
    api_base: &str,
    model: &str,
    voice: &str,
    has_lang_override: bool,
    lang: LangCode,
) -> String {
    let trimmed = voice.trim();
    let low = trimmed.to_ascii_lowercase();
    let is_dashscope_qwen3_voice = matches!(
        low.as_str(),
        "cherry" | "ethan" | "serena" | "chelsie" | "jennifer" | "ryan" | "ono_anna" | "sohee"
    );

    if is_qwen_token_plan_mode(api_base, model) {
        if trimmed.is_empty() || is_dashscope_qwen3_voice {
            return QWEN_TOKEN_PLAN_DEFAULT_VOICE.to_string();
        }
        return trimmed.to_string();
    }

    if trimmed.is_empty() || low.starts_with("long") || low.starts_with("loong") {
        return QWEN_TTS_DEFAULT_VOICE.to_string();
    }
    if has_lang_override {
        return trimmed.to_string();
    }
    let mismatched = match low.as_str() {
        "ono_anna" => lang != LangCode::Ja,
        "sohee" => lang != LangCode::Ko,
        "jennifer" | "ryan" => lang != LangCode::En,
        _ => false,
    };
    if mismatched {
        QWEN_TTS_DEFAULT_VOICE.to_string()
    } else {
        trimmed.to_string()
    }
}

/// Dispatch speech playback with an optional explicit language hint (e.g. `target_lang` for 译文).
/// For cloud TTS providers, languages not enabled in `cfg.tts_cloud_langs` either fall back to
/// native offline TTS (with a clear toast notice) or report unavailable when offline speech isn't
/// enabled / installed for that language.
pub fn speak_with_lang(
    text: &str,
    lang_hint: Option<LangCode>,
    cfg: &AppConfig,
    rt: &Arc<Runtime>,
    bridge: &Arc<SharedBridge>,
) {
    let cleaned = text.trim();
    if cleaned.is_empty() {
        return;
    }

    let rate_wpm = cfg.tts_rate.round().clamp(120.0, 300.0) as u32;
    let lang = detect_tts_language(cleaned, lang_hint);
    let lang_key = tts_lang_key(lang);
    let lang_name = lang.short_label();

    // Cloud TTS language routing: languages unchecked in `tts_cloud_langs` fall back to offline or notify unavailable.
    if matches!(
        cfg.tts_provider,
        TtsProvider::FishAudio | TtsProvider::QwenTts | TtsProvider::OpenAiApi
    ) && !cfg.is_cloud_tts_lang_enabled(lang_key)
    {
        let req_gen = next_tts_gen();
        bridge.push(AsyncEvent::TtsState {
            req_gen,
            busy: false,
            label: String::new(),
        });
        stop_previous_audio();
        if cfg.tts_fallback_offline {
            match speak_system_for_lang(cleaned, rate_wpm, lang_key) {
                Ok(()) => {
                    bridge.push(AsyncEvent::ToastMessage(format!(
                        "「{lang_name}」未启用云端 TTS，已改用系统离线朗读"
                    )));
                }
                Err(_) => {
                    bridge.push(AsyncEvent::ToastMessage(format!(
                        "「{lang_name}」未启用云端 TTS，且本机无离线语音，无法朗读"
                    )));
                }
            }
        } else {
            bridge.push(AsyncEvent::ToastMessage(format!(
                "「{lang_name}」未启用云端 TTS（已关闭离线回退），无法朗读"
            )));
        }
        return;
    }

    match cfg.tts_provider {
        TtsProvider::Disabled => {}
        TtsProvider::System => {
            let req_gen = next_tts_gen();
            bridge.push(AsyncEvent::TtsState {
                req_gen,
                busy: false,
                label: String::new(),
            });
            stop_previous_audio();
            if let Err(err) = speak_system_for_lang(cleaned, rate_wpm, lang_key) {
                bridge.push(AsyncEvent::ToastMessage(format!(
                    "「{lang_name}」无法离线朗读：{err}"
                )));
            }
        }
        TtsProvider::FishAudio => {
            let req_gen = next_tts_gen();
            stop_previous_audio();
            let key = cfg.fish_api_key.trim().to_string();
            if key.is_empty() {
                bridge.push(AsyncEvent::TtsState {
                    req_gen,
                    busy: false,
                    label: String::new(),
                });
                bridge.push(AsyncEvent::ToastMessage(String::from(
                    "请先在「设置 → 引擎」中填写 Fish Audio API Key",
                )));
                return;
            }
            let text_owned = cleaned.to_string();
            let base = cfg.fish_api_base.trim().to_string();
            let model = if cfg.fish_model.trim().is_empty() {
                FISH_AUDIO_DEFAULT_MODEL.to_string()
            } else {
                cfg.fish_model.trim().to_string()
            };
            let (raw_ref, _) = resolve_voice_for_lang(cfg, "fish", &cfg.fish_reference_id, lang);
            let reference_id = normalize_fish_reference_id(&raw_ref);
            let speed = ((cfg.tts_rate / 190.0) as f32).clamp(0.5, 2.0);
            let cache_key = TtsCacheKey {
                provider: "fish",
                endpoint: fish_audio_tts_url(&base),
                model: model.clone(),
                voice: reference_id.clone().unwrap_or_default(),
                lang_type: "",
                speed_centi: speed_to_centi(speed),
                text: text_owned.clone(),
            };
            if let Some(cached) = tts_cache_get(&cache_key) {
                bridge.push(AsyncEvent::TtsState {
                    req_gen,
                    busy: false,
                    label: String::new(),
                });
                if let Err(err) = play_audio_bytes(&cached, None) {
                    bridge.push(AsyncEvent::ToastMessage(format!(
                        "Fish Audio 播放失败：{err}"
                    )));
                }
                return;
            }
            bridge.push(AsyncEvent::TtsState {
                req_gen,
                busy: true,
                label: String::from("Fish Audio 合成中…"),
            });
            let bridge = bridge.clone();

            rt.spawn(async move {
                match fetch_fish_audio_tts(
                    &base,
                    &key,
                    &model,
                    reference_id.as_deref(),
                    speed,
                    &text_owned,
                )
                .await
                {
                    Ok(mp3_bytes) => {
                        tts_cache_put(cache_key, mp3_bytes.clone());
                        if req_gen != current_tts_gen() {
                            return;
                        }
                        bridge.push(AsyncEvent::TtsState {
                            req_gen,
                            busy: false,
                            label: String::new(),
                        });
                        if let Err(err) = play_audio_bytes(&mp3_bytes, None) {
                            bridge.push(AsyncEvent::ToastMessage(format!(
                                "Fish Audio 播放失败：{err}"
                            )));
                        }
                    }
                    Err(err) => {
                        if req_gen == current_tts_gen() {
                            bridge.push(AsyncEvent::TtsState {
                                req_gen,
                                busy: false,
                                label: String::new(),
                            });
                            bridge.push(AsyncEvent::ToastMessage(format!(
                                "Fish Audio 接口失败：{err}"
                            )));
                        }
                    }
                }
            });
        }
        TtsProvider::QwenTts => {
            let req_gen = next_tts_gen();
            stop_previous_audio();
            let base = cfg.qwen_tts_api_base.trim().to_string();
            let key = if !cfg.qwen_tts_api_key.trim().is_empty() {
                cfg.qwen_tts_api_key.trim().to_string()
            } else if base.to_ascii_lowercase().contains("maas.aliyuncs.com") {
                cfg.provider_key(TranslateProvider::BailianTokenPlan)
            } else {
                String::new()
            };
            if key.is_empty() {
                bridge.push(AsyncEvent::TtsState {
                    req_gen,
                    busy: false,
                    label: String::new(),
                });
                bridge.push(AsyncEvent::ToastMessage(String::from(
                    "请先在「设置 → 引擎」中填写百炼 DashScope / Token Plan API Key",
                )));
                return;
            }
            let text_owned = cleaned.to_string();
            let model = if cfg.qwen_tts_model.trim().is_empty() {
                if base.to_ascii_lowercase().contains("maas.aliyuncs.com") {
                    QWEN_TOKEN_PLAN_DEFAULT_MODEL.to_string()
                } else {
                    QWEN_TTS_DEFAULT_MODEL.to_string()
                }
            } else {
                cfg.qwen_tts_model.trim().to_string()
            };
            let (picked_voice, has_override) =
                resolve_voice_for_lang(cfg, "qwen", &cfg.qwen_tts_voice, lang);
            let voice = resolve_qwen_voice_for_lang(&base, &model, &picked_voice, has_override, lang);
            let lang_type = qwen_language_type(lang);
            let speed = ((cfg.tts_rate / 190.0) as f32).clamp(0.5, 2.0);
            let playback_rate = if (speed - 1.0).abs() > 0.04 {
                Some(speed)
            } else {
                None
            };
            let cache_key = TtsCacheKey {
                provider: "qwen",
                endpoint: qwen_tts_url(&base, &model),
                model: model.clone(),
                voice: voice.clone(),
                lang_type,
                speed_centi: 100, // Qwen speed is applied locally via playback_rate, so cached audio works at any rate!
                text: text_owned.clone(),
            };
            if let Some(cached) = tts_cache_get(&cache_key) {
                bridge.push(AsyncEvent::TtsState {
                    req_gen,
                    busy: false,
                    label: String::new(),
                });
                if let Err(err) = play_audio_bytes(&cached, playback_rate) {
                    bridge.push(AsyncEvent::ToastMessage(format!(
                        "Qwen-TTS 播放失败：{err}"
                    )));
                }
                return;
            }
            bridge.push(AsyncEvent::TtsState {
                req_gen,
                busy: true,
                label: String::from("Qwen-TTS 合成中…"),
            });
            let bridge = bridge.clone();

            rt.spawn(async move {
                match fetch_qwen_tts_audio(&base, &key, &model, &voice, lang_type, &text_owned)
                    .await
                {
                    Ok(audio_bytes) => {
                        tts_cache_put(cache_key, audio_bytes.clone());
                        if req_gen != current_tts_gen() {
                            return;
                        }
                        bridge.push(AsyncEvent::TtsState {
                            req_gen,
                            busy: false,
                            label: String::new(),
                        });
                        if let Err(err) = play_audio_bytes(&audio_bytes, playback_rate) {
                            bridge.push(AsyncEvent::ToastMessage(format!(
                                "Qwen-TTS 播放失败：{err}"
                            )));
                        }
                    }
                    Err(err) => {
                        if req_gen == current_tts_gen() {
                            bridge.push(AsyncEvent::TtsState {
                                req_gen,
                                busy: false,
                                label: String::new(),
                            });
                            bridge.push(AsyncEvent::ToastMessage(format!(
                                "Qwen-TTS 接口失败：{err}"
                            )));
                        }
                    }
                }
            });
        }
        TtsProvider::OpenAiApi => {
            let req_gen = next_tts_gen();
            stop_previous_audio();
            let text_owned = cleaned.to_string();
            let base = if !cfg.tts_api_base.trim().is_empty() {
                cfg.tts_api_base.trim().to_string()
            } else if !cfg.api_base.trim().is_empty() {
                cfg.api_base.trim().to_string()
            } else {
                String::from("https://api.openai.com/v1")
            };
            let key = if !cfg.tts_api_key.trim().is_empty() {
                cfg.tts_api_key.trim().to_string()
            } else {
                cfg.api_key.trim().to_string()
            };
            let model = if cfg.tts_model.trim().is_empty() {
                String::from("tts-1")
            } else {
                cfg.tts_model.trim().to_string()
            };
            let (raw_voice, has_override) =
                resolve_voice_for_lang(cfg, "openai", &cfg.tts_voice, lang);
            let voice = if raw_voice.is_empty() {
                String::from("alloy")
            } else {
                raw_voice
            };
            let lang_type = qwen_language_type(lang);
            let speed = ((cfg.tts_rate / 190.0) as f32).clamp(0.5, 2.0);
            let bridge = bridge.clone();

            // Convenience: auto-route Fish Audio or DashScope / Bailian Token Plan URLs pasted into OpenAiApi mode!
            let low_base = base.to_ascii_lowercase();
            let is_fish_url = low_base.contains("fish.audio");
            let is_dashscope_url =
                low_base.contains("dashscope") || low_base.contains("maas.aliyuncs.com");
            let (cache_key, playback_rate, wait_label) = if is_fish_url {
                let fish_model = if model == "tts-1" {
                    FISH_AUDIO_DEFAULT_MODEL.to_string()
                } else {
                    model.clone()
                };
                let ref_id = if voice == "alloy" {
                    String::new()
                } else {
                    normalize_fish_reference_id(&voice).unwrap_or_default()
                };
                (
                    TtsCacheKey {
                        provider: "fish",
                        endpoint: fish_audio_tts_url(&base),
                        model: fish_model,
                        voice: ref_id,
                        lang_type: "",
                        speed_centi: speed_to_centi(speed),
                        text: text_owned.clone(),
                    },
                    None,
                    "Fish Audio 合成中…",
                )
            } else if is_dashscope_url {
                let qwen_model = if model == "tts-1" {
                    if low_base.contains("maas.aliyuncs.com") {
                        QWEN_TOKEN_PLAN_DEFAULT_MODEL.to_string()
                    } else {
                        QWEN_TTS_DEFAULT_MODEL.to_string()
                    }
                } else {
                    model.clone()
                };
                let raw_qv = if voice == "alloy" { "" } else { voice.as_str() };
                let qwen_voice =
                    resolve_qwen_voice_for_lang(&base, &qwen_model, raw_qv, has_override, lang);
                let rate = if (speed - 1.0).abs() > 0.04 {
                    Some(speed)
                } else {
                    None
                };
                (
                    TtsCacheKey {
                        provider: "qwen",
                        endpoint: qwen_tts_url(&base, &qwen_model),
                        model: qwen_model,
                        voice: qwen_voice,
                        lang_type,
                        speed_centi: 100,
                        text: text_owned.clone(),
                    },
                    rate,
                    "Qwen-TTS 合成中…",
                )
            } else {
                (
                    TtsCacheKey {
                        provider: "openai",
                        endpoint: format!("{}/audio/speech", base.trim_end_matches('/')),
                        model: model.clone(),
                        voice: voice.clone(),
                        lang_type: "",
                        speed_centi: speed_to_centi(speed),
                        text: text_owned.clone(),
                    },
                    None,
                    "云端语音合成中…",
                )
            };

            if let Some(cached) = tts_cache_get(&cache_key) {
                bridge.push(AsyncEvent::TtsState {
                    req_gen,
                    busy: false,
                    label: String::new(),
                });
                if let Err(err) = play_audio_bytes(&cached, playback_rate) {
                    bridge.push(AsyncEvent::ToastMessage(format!("TTS 播放失败：{err}")));
                }
                return;
            }

            bridge.push(AsyncEvent::TtsState {
                req_gen,
                busy: true,
                label: String::from(wait_label),
            });
            rt.spawn(async move {
                let res = if is_fish_url {
                    let ref_opt = if cache_key.voice.is_empty() {
                        None
                    } else {
                        Some(cache_key.voice.as_str())
                    };
                    fetch_fish_audio_tts(&base, &key, &cache_key.model, ref_opt, speed, &text_owned)
                        .await
                } else if is_dashscope_url {
                    fetch_qwen_tts_audio(
                        &base,
                        &key,
                        &cache_key.model,
                        &cache_key.voice,
                        lang_type,
                        &text_owned,
                    )
                    .await
                } else {
                    fetch_openai_tts_audio(&base, &key, &model, &voice, speed, &text_owned).await
                };
                match res {
                    Ok(audio_bytes) => {
                        tts_cache_put(cache_key, audio_bytes.clone());
                        if req_gen != current_tts_gen() {
                            return;
                        }
                        bridge.push(AsyncEvent::TtsState {
                            req_gen,
                            busy: false,
                            label: String::new(),
                        });
                        if let Err(err) = play_audio_bytes(&audio_bytes, playback_rate) {
                            bridge.push(AsyncEvent::ToastMessage(format!("TTS 播放失败：{err}")));
                        }
                    }
                    Err(err) => {
                        if req_gen == current_tts_gen() {
                            bridge.push(AsyncEvent::TtsState {
                                req_gen,
                                busy: false,
                                label: String::new(),
                            });
                            bridge.push(AsyncEvent::ToastMessage(format!("TTS 接口失败：{err}")));
                        }
                    }
                }
            });
        }
    }
}

fn speak_system_for_lang(text: &str, rate_wpm: u32, lang_key: &str) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        crate::macos::speak_offline_for_lang(text, rate_wpm, lang_key)
    }

    #[cfg(target_os = "windows")]
    {
        let _ = lang_key;
        // Map 120..300 WPM -> SAPI -5..+5 rate scale cleanly and pass text via env var (zero injection).
        let sapi_rate = (((rate_wpm as i32) - 190) / 18).clamp(-6, 6);
        let script = format!(
            "Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.Rate = {sapi_rate}; $s.Speak($env:HELIO_TTS_TEXT)"
        );
        let child = Command::new("powershell")
            .args(["-NoProfile", "-WindowStyle", "Hidden", "-Command", &script])
            .env("HELIO_TTS_TEXT", text)
            .spawn()
            .map_err(|e| format!("无法启动 Windows 语音合成：{e}"))?;
        store_audio_child(child);
        Ok(())
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let _ = lang_key;
        let rate_str = rate_wpm.to_string();
        let child = Command::new("espeak-ng")
            .args(["-s", &rate_str, text])
            .spawn()
            .or_else(|_| Command::new("espeak").args(["-s", &rate_str, text]).spawn())
            .or_else(|_| Command::new("spd-say").arg(text).spawn())
            .map_err(|_| String::from("本机未安装 espeak-ng / spd-say 离线语音引擎"))?;
        store_audio_child(child);
        Ok(())
    }
}

/// Resolve Fish Audio TTS endpoint (`POST /v1/tts`), accepting bare host, `/v1`, or full `/v1/tts` URLs.
pub(crate) fn fish_audio_tts_url(api_base: &str) -> String {
    let trimmed = api_base.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return format!("{FISH_AUDIO_DEFAULT_BASE}/v1/tts");
    }
    if trimmed.ends_with("/v1/tts") {
        trimmed.to_string()
    } else if trimmed.ends_with("/v1") {
        format!("{trimmed}/tts")
    } else {
        format!("{trimmed}/v1/tts")
    }
}

/// Normalize Fish Audio `reference_id`: accepts either a raw voice ID or a full `fish.audio/m/<id>` URL.
pub(crate) fn normalize_fish_reference_id(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let without_query = trimmed
        .split(['?', '#'])
        .next()
        .unwrap_or(trimmed)
        .trim_end_matches('/');
    let id = if without_query.contains("://") || without_query.contains('/') {
        without_query.rsplit('/').next().unwrap_or("").trim()
    } else {
        without_query
    };
    if id.is_empty() {
        None
    } else {
        Some(id.to_string())
    }
}

/// Build Fish Audio `POST /v1/tts` JSON body (`mp3`, 128kbps, balanced latency, clamped prosody speed).
pub(crate) fn build_fish_audio_payload(
    text: &str,
    reference_id: Option<&str>,
    speed: f32,
) -> Value {
    let safe_speed = ((speed.clamp(0.5, 2.0) * 100.0).round() / 100.0) as f64;
    let mut obj = serde_json::Map::new();
    obj.insert("text".into(), json!(text));
    obj.insert("format".into(), json!("mp3"));
    obj.insert("mp3_bitrate".into(), json!(128));
    obj.insert("latency".into(), json!("balanced"));
    obj.insert(
        "prosody".into(),
        json!({
            "speed": safe_speed,
            "volume": 0.0
        }),
    );
    if let Some(ref_id) = reference_id.map(str::trim).filter(|s| !s.is_empty()) {
        obj.insert("reference_id".into(), json!(ref_id));
    }
    Value::Object(obj)
}

async fn fetch_fish_audio_tts(
    api_base: &str,
    api_key: &str,
    model: &str,
    reference_id: Option<&str>,
    speed: f32,
    text: &str,
) -> Result<Vec<u8>, String> {
    let url = fish_audio_tts_url(api_base);
    let client = tts_http_client()?;
    let payload = build_fish_audio_payload(text, reference_id, speed);
    let safe_model = if model.trim().is_empty() {
        FISH_AUDIO_DEFAULT_MODEL
    } else {
        model.trim()
    };

    let mut req = client
        .post(&url)
        .header("model", safe_model)
        .json(&payload);
    if !api_key.trim().is_empty() {
        req = req.bearer_auth(api_key.trim());
    }

    let resp = req.send().await.map_err(|e| format!("网络异常: {e}"))?;
    if !resp.status().is_success() {
        let code = resp.status();
        let body = resp.text().await.unwrap_or_default();
        let brief: String = body.trim().chars().take(120).collect();
        return Err(format!("HTTP {code} {brief}"));
    }

    let bytes = resp
        .bytes()
        .await
        .map_err(|e| format!("读取音频流失败: {e}"))?;
    if bytes.is_empty() {
        return Err(String::from("返回空音频"));
    }
    Ok(bytes.to_vec())
}

/// Resolve Alibaba Cloud DashScope / Bailian Token Plan Qwen-TTS endpoint:
/// - Bailian Token Plan (`*.maas.aliyuncs.com`) or `qwen-audio-*-tts*` models -> `/api/v1/services/audio/tts/SpeechSynthesizer`
/// - Standard DashScope (`dashscope.aliyuncs.com` / `dashscope-intl.aliyuncs.com`) -> `/api/v1/services/aigc/multimodal-generation/generation`
/// Accepts bare host, `/compatible-mode/v1`, `/api/v1`, or full `/services/...` URLs.
pub(crate) fn qwen_tts_url(api_base: &str, model: &str) -> String {
    let trimmed = api_base.trim().trim_end_matches('/');
    if trimmed.contains("/services/") {
        return trimmed.to_string();
    }
    let use_speech_synthesizer = trimmed.to_ascii_lowercase().contains("maas.aliyuncs.com")
        || model.trim().to_ascii_lowercase().starts_with("qwen-audio-");
    let suffix = if use_speech_synthesizer {
        "/api/v1/services/audio/tts/SpeechSynthesizer"
    } else {
        "/api/v1/services/aigc/multimodal-generation/generation"
    };
    if trimmed.is_empty() {
        return format!("{QWEN_TTS_DEFAULT_BASE}{suffix}");
    }
    if let Some(root) = trimmed.strip_suffix("/compatible-mode/v1") {
        return format!("{root}{suffix}");
    }
    if let Some(root) = trimmed.strip_suffix("/api/v1") {
        return format!("{root}{suffix}");
    }
    if let Some(root) = trimmed.strip_suffix("/v1") {
        return format!("{root}{suffix}");
    }
    format!("{trimmed}{suffix}")
}

/// Build DashScope / Bailian Token Plan Qwen-TTS JSON request body.
pub(crate) fn build_qwen_tts_payload(
    url: &str,
    model: &str,
    text: &str,
    voice: &str,
    language_type: &str,
) -> Value {
    let safe_model = if model.trim().is_empty() {
        QWEN_TTS_DEFAULT_MODEL
    } else {
        model.trim()
    };
    let safe_voice = if voice.trim().is_empty() {
        QWEN_TTS_DEFAULT_VOICE
    } else {
        voice.trim()
    };
    if url.contains("SpeechSynthesizer") {
        json!({
            "model": safe_model,
            "input": {
                "text": text,
                "voice": safe_voice,
                "format": "mp3",
                "sample_rate": 24000
            }
        })
    } else {
        let safe_lang = if language_type.trim().is_empty() {
            "Auto"
        } else {
            language_type.trim()
        };
        json!({
            "model": safe_model,
            "input": {
                "text": text,
                "voice": safe_voice,
                "language_type": safe_lang
            }
        })
    }
}

async fn fetch_qwen_tts_audio(
    api_base: &str,
    api_key: &str,
    model: &str,
    voice: &str,
    language_type: &str,
    text: &str,
) -> Result<Vec<u8>, String> {
    let url = qwen_tts_url(api_base, model);
    let client = tts_http_client()?;
    let payload = build_qwen_tts_payload(&url, model, text, voice, language_type);

    let mut req = client.post(&url).json(&payload);
    if !api_key.trim().is_empty() {
        req = req.bearer_auth(api_key.trim());
    }

    let resp = req.send().await.map_err(|e| format!("网络异常: {e}"))?;
    let status = resp.status();
    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();

    if status.is_success()
        && (content_type.starts_with("audio/") || content_type.contains("octet-stream"))
    {
        let bytes = resp
            .bytes()
            .await
            .map_err(|e| format!("读取合成音频失败: {e}"))?;
        if bytes.is_empty() {
            return Err(String::from("返回空音频"));
        }
        return Ok(bytes.to_vec());
    }

    let body_text = resp
        .text()
        .await
        .map_err(|e| format!("读取响应失败: {e}"))?;
    if !status.is_success() {
        if let Ok(v) = serde_json::from_str::<Value>(&body_text) {
            let code = v.get("code").and_then(|s| s.as_str()).unwrap_or("");
            let msg = v.get("message").and_then(|s| s.as_str()).unwrap_or("");
            if !msg.is_empty() {
                return Err(format!("HTTP {status} {code}: {msg}"));
            }
        }
        let brief: String = body_text.trim().chars().take(120).collect();
        return Err(format!("HTTP {status} {brief}"));
    }

    let v: Value =
        serde_json::from_str(&body_text).map_err(|e| format!("解析响应 JSON 失败: {e}"))?;
    if let Some(msg) = v.get("message").and_then(|s| s.as_str()).filter(|s| !s.is_empty()) {
        if v.pointer("/output/audio").is_none() {
            let code = v.get("code").and_then(|s| s.as_str()).unwrap_or("Error");
            return Err(format!("{code}: {msg}"));
        }
    }

    // Prefer inline base64 audio data if present; otherwise fetch the temporary OSS audio URL.
    if let Some(b64) = v
        .pointer("/output/audio/data")
        .and_then(|s| s.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(b64)
            .map_err(|e| format!("解码音频数据失败: {e}"))?;
        if !decoded.is_empty() {
            return Ok(decoded);
        }
    }

    let audio_url = v
        .pointer("/output/audio/url")
        .and_then(|s| s.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| String::from("响应中未包含音频地址"))?;

    let audio_resp = client
        .get(audio_url)
        .send()
        .await
        .map_err(|e| format!("下载合成音频失败: {e}"))?;
    if !audio_resp.status().is_success() {
        return Err(format!("下载合成音频失败 (HTTP {})", audio_resp.status()));
    }
    let bytes = audio_resp
        .bytes()
        .await
        .map_err(|e| format!("读取合成音频失败: {e}"))?;
    if bytes.is_empty() {
        return Err(String::from("返回空音频"));
    }
    Ok(bytes.to_vec())
}

async fn fetch_openai_tts_audio(
    api_base: &str,
    api_key: &str,
    model: &str,
    voice: &str,
    speed: f32,
    input: &str,
) -> Result<Vec<u8>, String> {
    let url = format!("{}/audio/speech", api_base.trim_end_matches('/'));
    let client = tts_http_client()?;

    let payload = json!({
        "model": model,
        "input": input,
        "voice": voice,
        "response_format": "mp3",
        "speed": speed
    });

    let mut req = client.post(&url).json(&payload);
    if !api_key.is_empty() {
        req = req.bearer_auth(api_key);
    }

    let resp = req.send().await.map_err(|e| format!("网络异常: {e}"))?;
    if !resp.status().is_success() {
        let code = resp.status();
        let body = resp.text().await.unwrap_or_default();
        let brief: String = body.chars().take(120).collect();
        return Err(format!("HTTP {code} {brief}"));
    }

    let bytes = resp
        .bytes()
        .await
        .map_err(|e| format!("读取音频流失败: {e}"))?;
    if bytes.is_empty() {
        return Err(String::from("返回空音频"));
    }
    Ok(bytes.to_vec())
}

pub(crate) fn detect_audio_ext(bytes: &[u8]) -> &'static str {
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        "wav"
    } else if bytes.len() >= 4 && &bytes[0..4] == b"OggS" {
        "ogg"
    } else if bytes.len() >= 4 && &bytes[0..4] == b"fLaC" {
        "flac"
    } else {
        "mp3"
    }
}

fn cache_audio_path(ext: &str) -> PathBuf {
    let fname = format!(".tts_last.{ext}");
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        let dir = PathBuf::from(home).join(".config").join("helio");
        let _ = std::fs::create_dir_all(&dir);
        dir.join(fname)
    } else {
        std::env::temp_dir().join(format!("helio_tts_last.{ext}"))
    }
}

fn play_audio_bytes(bytes: &[u8], playback_rate: Option<f32>) -> Result<(), String> {
    let ext = detect_audio_ext(bytes);
    let path = cache_audio_path(ext);
    std::fs::write(&path, bytes).map_err(|e| format!("写入缓存音频失败: {e}"))?;
    stop_previous_audio();

    #[cfg(target_os = "macos")]
    {
        let mut cmd = Command::new("afplay");
        if let Some(rate) = playback_rate {
            cmd.arg("-r").arg(format!("{:.2}", rate.clamp(0.5, 2.0)));
        }
        let child = cmd
            .arg(&path)
            .spawn()
            .map_err(|e| format!("无法启动 afplay: {e}"))?;
        store_audio_child(child);
        Ok(())
    }

    #[cfg(target_os = "windows")]
    {
        let _ = playback_rate;
        let ps = r#"Add-Type -AssemblyName PresentationCore; $p = New-Object System.Windows.Media.MediaPlayer; $p.Open([Uri]$env:HELIO_AUDIO_FILE); $p.Play(); Start-Sleep -Milliseconds 300; while ($p.Position -lt $p.NaturalDuration.TimeSpan) { Start-Sleep -Milliseconds 120 }"#;
        let child = Command::new("powershell")
            .args(["-NoProfile", "-WindowStyle", "Hidden", "-Command", ps])
            .env("HELIO_AUDIO_FILE", &path)
            .spawn()
            .map_err(|e| format!("无法启动音频播放: {e}"))?;
        store_audio_child(child);
        Ok(())
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let _ = playback_rate;
        let child = Command::new("ffplay")
            .args(["-nodisp", "-autoexit", "-loglevel", "quiet"])
            .arg(&path)
            .spawn()
            .or_else(|_| Command::new("mpv").args(["--no-video", "--really-quiet"]).arg(&path).spawn())
            .map_err(|e| format!("请安装 ffplay 或 mpv 播放音频: {e}"))?;
        store_audio_child(child);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fish_audio_url_and_reference_normalization() {
        assert_eq!(fish_audio_tts_url(""), "https://api.fish.audio/v1/tts");
        assert_eq!(
            fish_audio_tts_url("https://api.fish.audio"),
            "https://api.fish.audio/v1/tts"
        );
        assert_eq!(
            fish_audio_tts_url("https://api.fish.audio/v1/"),
            "https://api.fish.audio/v1/tts"
        );
        assert_eq!(
            fish_audio_tts_url("https://proxy.example.com/v1/tts"),
            "https://proxy.example.com/v1/tts"
        );

        assert_eq!(normalize_fish_reference_id("   "), None);
        assert_eq!(
            normalize_fish_reference_id("933563129e564b19a115bedd57b7406a").as_deref(),
            Some("933563129e564b19a115bedd57b7406a")
        );
        assert_eq!(
            normalize_fish_reference_id(
                "https://fish.audio/zh-CN/m/933563129e564b19a115bedd57b7406a/?from=discovery"
            )
            .as_deref(),
            Some("933563129e564b19a115bedd57b7406a")
        );
    }

    #[test]
    fn test_build_fish_audio_payload() {
        let p1 = build_fish_audio_payload("Hello world", None, 1.0);
        assert_eq!(p1["text"], "Hello world");
        assert_eq!(p1["format"], "mp3");
        assert_eq!(p1["mp3_bitrate"], 128);
        assert_eq!(p1["latency"], "balanced");
        assert_eq!(p1["prosody"]["speed"], 1.0);
        assert!(p1.get("reference_id").is_none());

        let p2 = build_fish_audio_payload("你好", Some("abc123"), 3.5);
        assert_eq!(p2["reference_id"], "abc123");
        assert_eq!(p2["prosody"]["speed"], 2.0);
    }

    #[test]
    fn test_qwen_tts_url_payload_and_audio_ext() {
        let u_default = qwen_tts_url("", "qwen3-tts-flash");
        assert_eq!(
            u_default,
            "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
        );
        assert_eq!(
            qwen_tts_url("https://dashscope-intl.aliyuncs.com", "qwen3-tts-flash"),
            "https://dashscope-intl.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
        );
        assert_eq!(
            qwen_tts_url("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen3-tts-flash"),
            "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
        );
        let u_tp = qwen_tts_url(
            "https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
            "qwen-audio-3.1-tts-flash",
        );
        assert_eq!(
            u_tp,
            "https://token-plan.cn-beijing.maas.aliyuncs.com/api/v1/services/audio/tts/SpeechSynthesizer"
        );

        let qp = build_qwen_tts_payload(&u_default, "", "Hello world", "", "Auto");
        assert_eq!(qp["model"], "qwen3-tts-flash");
        assert_eq!(qp["input"]["text"], "Hello world");
        assert_eq!(qp["input"]["voice"], "Cherry");
        assert_eq!(qp["input"]["language_type"], "Auto");

        let tp = build_qwen_tts_payload(&u_tp, "qwen-audio-3.1-tts-flash", "你好", "Cherry", "Chinese");
        assert_eq!(tp["model"], "qwen-audio-3.1-tts-flash");
        assert_eq!(tp["input"]["format"], "mp3");
        assert_eq!(tp["input"]["sample_rate"], 24000);

        assert_eq!(detect_audio_ext(b"RIFF\x24\x00\x00\x00WAVEfmt "), "wav");
        assert_eq!(detect_audio_ext(b"ID3\x03\x00\x00\x00\x00\x00\x00\x00\x00"), "mp3");
    }

    #[test]
    fn test_multilang_voice_routing_and_qwen_guard() {
        let mut cfg = AppConfig::default();
        cfg.fish_reference_id = "default_voice".to_string();
        *cfg.tts_lang_voice_mut("fish", "en") = "en_fish_id".to_string();
        *cfg.tts_lang_voice_mut("fish", "ja") = "ja_fish_id".to_string();
        *cfg.tts_lang_voice_mut("fish", "fr") = "fr_fish_id".to_string();
        *cfg.tts_lang_voice_mut("fish", "de") = "de_fish_id".to_string();

        let l_en = detect_tts_language("Hello world", None);
        let (v_en, ov_en) = resolve_voice_for_lang(&cfg, "fish", &cfg.fish_reference_id, l_en);
        assert_eq!(v_en, "en_fish_id");
        assert_eq!(l_en, LangCode::En);
        assert!(ov_en);

        let l_ja = detect_tts_language("こんにちは", None);
        let (v_ja, ov_ja) = resolve_voice_for_lang(&cfg, "fish", &cfg.fish_reference_id, l_ja);
        assert_eq!(v_ja, "ja_fish_id");
        assert_eq!(l_ja, LangCode::Ja);
        assert!(ov_ja);

        let l_fr = detect_tts_language("Bonjour tout le monde", Some(LangCode::Fr));
        let (v_fr, ov_fr) = resolve_voice_for_lang(&cfg, "fish", &cfg.fish_reference_id, l_fr);
        assert_eq!(l_fr, LangCode::Fr);
        assert_eq!(v_fr, "fr_fish_id");
        assert!(ov_fr);

        let l_de = detect_tts_language("Schöne Grüße", None);
        let (v_de, ov_de) = resolve_voice_for_lang(&cfg, "fish", &cfg.fish_reference_id, l_de);
        assert_eq!(l_de, LangCode::De);
        assert_eq!(v_de, "de_fish_id");
        assert!(ov_de);

        // Unset Chinese override falls back to default voice
        let l_zh = detect_tts_language("你好世界", None);
        let (v_zh, ov_zh) = resolve_voice_for_lang(&cfg, "fish", &cfg.fish_reference_id, l_zh);
        assert_eq!(v_zh, "default_voice");
        assert_eq!(l_zh, LangCode::Zh);
        assert!(!ov_zh);

        // Cloud TTS language toggles cover all 6 languages
        assert!(cfg.is_cloud_tts_lang_enabled("zh"));
        assert!(cfg.is_cloud_tts_lang_enabled("fr"));
        assert!(cfg.is_cloud_tts_lang_enabled("de"));
        cfg.toggle_cloud_tts_lang("zh");
        assert!(!cfg.is_cloud_tts_lang_enabled("zh"));
        cfg.toggle_cloud_tts_lang("zh");
        assert!(cfg.is_cloud_tts_lang_enabled("zh"));

        // Qwen single-language voice guard & Token Plan (CosyVoice) voice compatibility guard
        assert_eq!(
            resolve_qwen_voice_for_lang(QWEN_TTS_DEFAULT_BASE, "qwen3-tts-flash", "Ono_Anna", false, LangCode::Ja),
            "Ono_Anna"
        );
        assert_eq!(
            resolve_qwen_voice_for_lang(QWEN_TTS_DEFAULT_BASE, "qwen3-tts-flash", "Ono_Anna", false, LangCode::Zh),
            "Cherry"
        );
        assert_eq!(
            resolve_qwen_voice_for_lang(QWEN_TTS_DEFAULT_BASE, "qwen3-tts-flash", "Jennifer", false, LangCode::En),
            "Jennifer"
        );
        assert_eq!(
            resolve_qwen_voice_for_lang(QWEN_TTS_DEFAULT_BASE, "qwen3-tts-flash", "Jennifer", false, LangCode::Zh),
            "Cherry"
        );
        assert_eq!(
            resolve_qwen_voice_for_lang(QWEN_TTS_DEFAULT_BASE, "qwen3-tts-flash", "Ono_Anna", true, LangCode::Zh),
            "Ono_Anna"
        );
        // Token Plan qwen-audio-3.0-tts-plus auto-maps incompatible Cherry -> longanlingxin (prevents Error 411!)
        assert_eq!(
            resolve_qwen_voice_for_lang(QWEN_TTS_TOKEN_PLAN_CN_BASE, "qwen-audio-3.0-tts-plus", "Cherry", false, LangCode::En),
            "longanlingxin"
        );
        assert_eq!(
            resolve_qwen_voice_for_lang(QWEN_TTS_TOKEN_PLAN_CN_BASE, "qwen-audio-3.0-tts-plus", "longanhuan_v3.6", false, LangCode::Zh),
            "longanhuan_v3.6"
        );

        assert_eq!(qwen_language_type(LangCode::Zh), "Chinese");
        assert_eq!(qwen_language_type(LangCode::En), "English");
        assert_eq!(qwen_language_type(LangCode::Ja), "Japanese");
        assert_eq!(qwen_language_type(LangCode::Ko), "Korean");
        assert_eq!(qwen_language_type(LangCode::Fr), "French");
        assert_eq!(qwen_language_type(LangCode::De), "German");
    }

    #[test]
    fn test_tts_audio_cache_ttl_lru_and_key_isolation() {
        let mut cache = TtsAudioCache::new(Duration::from_secs(30 * 60), 2, 1024);
        let t0 = Instant::now();
        let k1 = TtsCacheKey {
            provider: "fish",
            endpoint: "https://api.fish.audio/v1/tts".into(),
            model: "s3-pro".into(),
            voice: "voice_a".into(),
            lang_type: "",
            speed_centi: 100,
            text: "Hello world".into(),
        };
        let k2 = TtsCacheKey {
            voice: "voice_b".into(),
            ..k1.clone()
        };
        let k3 = TtsCacheKey {
            text: "Second sentence".into(),
            ..k1.clone()
        };

        cache.insert(k1.clone(), vec![1, 2, 3, 4], t0);
        // Hit within 30 minutes returns exact bytes
        let hit = cache.get(&k1, t0 + Duration::from_secs(29 * 60)).unwrap();
        assert_eq!(&*hit, &[1, 2, 3, 4]);
        // Different voice must not collide
        assert!(cache.get(&k2, t0 + Duration::from_secs(10)).is_none());

        // LRU eviction respects max_entries = 2
        cache.insert(k2.clone(), vec![5, 6], t0 + Duration::from_secs(10));
        let _ = cache.get(&k1, t0 + Duration::from_secs(11)); // refresh k1 as MRU
        cache.insert(k3.clone(), vec![7, 8], t0 + Duration::from_secs(12));
        assert!(cache.get(&k2, t0 + Duration::from_secs(13)).is_none());
        assert!(cache.get(&k1, t0 + Duration::from_secs(13)).is_some());
        assert!(cache.get(&k3, t0 + Duration::from_secs(13)).is_some());

        // Expired after 30 minutes
        assert!(cache.get(&k1, t0 + Duration::from_secs(30 * 60 + 1)).is_none());
    }
}
