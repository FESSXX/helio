//! Cross-platform pluggable TTS engine for Helio:
//! - `System`: macOS `/usr/bin/say`, Windows built-in SAPI (`System.Speech`), Linux `espeak-ng`/`espeak`/`spd-say`.
//! - `OpenAiApi`: Cross-platform OpenAI-compatible `/audio/speech` (OpenAI `tts-1`, CosyVoice, Kokoro, Edge-TTS proxy, etc.).
//! - `Disabled`: Silent no-op.

use std::path::PathBuf;
use std::process::{Child, Command};
use std::sync::{Arc, Mutex, OnceLock};

use serde_json::json;
use tokio::runtime::Runtime;

use crate::app::{AsyncEvent, SharedBridge};
use crate::config::{AppConfig, TtsProvider};

static AUDIO_CHILD: OnceLock<Mutex<Option<Child>>> = OnceLock::new();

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

/// Dispatch speech playback according to the user's configured `TtsProvider`.
pub fn speak(text: &str, cfg: &AppConfig, rt: &Arc<Runtime>, bridge: &Arc<SharedBridge>) {
    let cleaned = text.trim();
    if cleaned.is_empty() {
        return;
    }

    match cfg.tts_provider {
        TtsProvider::Disabled => {}
        TtsProvider::System => {
            stop_previous_audio();
            let rate_wpm = cfg.tts_rate.round().clamp(120.0, 300.0) as u32;
            speak_system(cleaned, rate_wpm);
        }
        TtsProvider::OpenAiApi => {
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
            let voice = if cfg.tts_voice.trim().is_empty() {
                String::from("alloy")
            } else {
                cfg.tts_voice.trim().to_string()
            };
            let speed = ((cfg.tts_rate / 190.0) as f32).clamp(0.5, 2.0);
            let bridge = bridge.clone();

            rt.spawn(async move {
                match fetch_openai_tts_audio(&base, &key, &model, &voice, speed, &text_owned).await
                {
                    Ok(mp3_bytes) => {
                        if let Err(err) = play_audio_bytes(&mp3_bytes) {
                            bridge.push(AsyncEvent::ToastMessage(format!("TTS 播放失败：{err}")));
                        }
                    }
                    Err(err) => {
                        bridge.push(AsyncEvent::ToastMessage(format!("TTS 接口失败：{err}")));
                    }
                }
            });
        }
    }
}

fn speak_system(text: &str, rate_wpm: u32) {
    #[cfg(target_os = "macos")]
    {
        crate::macos::speak_offline_with_rate(text, rate_wpm);
    }

    #[cfg(target_os = "windows")]
    {
        // Map 120..300 WPM -> SAPI -5..+5 rate scale cleanly and pass text via env var (zero injection).
        let sapi_rate = (((rate_wpm as i32) - 190) / 18).clamp(-6, 6);
        let script = format!(
            "Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.Rate = {sapi_rate}; $s.Speak($env:HELIO_TTS_TEXT)"
        );
        if let Ok(child) = Command::new("powershell")
            .args(["-NoProfile", "-WindowStyle", "Hidden", "-Command", &script])
            .env("HELIO_TTS_TEXT", text)
            .spawn()
        {
            store_audio_child(child);
        }
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let rate_str = rate_wpm.to_string();
        if let Ok(child) = Command::new("espeak-ng")
            .args(["-s", &rate_str, text])
            .spawn()
            .or_else(|_| Command::new("espeak").args(["-s", &rate_str, text]).spawn())
            .or_else(|_| Command::new("spd-say").arg(text).spawn())
        {
            store_audio_child(child);
        }
    }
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
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .build()
        .map_err(|e| format!("客户端初始化失败: {e}"))?;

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

fn cache_audio_path() -> PathBuf {
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        let dir = PathBuf::from(home).join(".config").join("helio");
        let _ = std::fs::create_dir_all(&dir);
        dir.join(".tts_last.mp3")
    } else {
        std::env::temp_dir().join("helio_tts_last.mp3")
    }
}

fn play_audio_bytes(bytes: &[u8]) -> Result<(), String> {
    let path = cache_audio_path();
    std::fs::write(&path, bytes).map_err(|e| format!("写入缓存音频失败: {e}"))?;
    stop_previous_audio();

    #[cfg(target_os = "macos")]
    {
        let child = Command::new("afplay")
            .arg(&path)
            .spawn()
            .map_err(|e| format!("无法启动 afplay: {e}"))?;
        store_audio_child(child);
        Ok(())
    }

    #[cfg(target_os = "windows")]
    {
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
