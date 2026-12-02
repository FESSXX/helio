mod app;
mod config;
mod doc;
mod history;
mod macos;
mod ocr;
mod selection_badge;
mod theme;
mod translate;
mod tray;
mod tts;
mod vocab;

use std::sync::Arc;
use std::thread;

use cpui::{Bitmap, Locale, Options};
use global_hotkey::hotkey::{Code, HotKey, Modifiers};
use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};

use app::{AsyncEvent, HelioApp, SharedBridge};
use config::AppConfig;

fn main() -> Result<(), cpui::Error> {
    let rt = Arc::new(
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .max_blocking_threads(4)
            .thread_keep_alive(std::time::Duration::from_secs(5))
            .enable_all()
            .build()
            .expect("failed to start Tokio runtime"),
    );
    let bridge = SharedBridge::new();

    // Register global macOS hotkeys on the main thread before starting the event loop:
    // - Option + D (⌥D): grab currently selected text & translate
    // - Option + S (⌥S): interactive region screenshot & in-place image translation
    let _hotkey_manager = setup_global_hotkeys(bridge.clone());

    let helio = HelioApp::new(rt, bridge);
    let (light, dark) = helio.current_themes();
    let appearance = helio.current_appearance();

    let mut options = Options::new("Helio")
        .size(840, 600)
        .min_size(340, 172)
        .locale(Locale::zh_cn())
        .appearance(appearance)
        .themes(light, dark);

    if let Ok(icon) = Bitmap::from_png(include_bytes!("../assets/icon_256.png")) {
        options = options.icon(icon);
    }

    cpui::run(options, helio)
}

fn setup_global_hotkeys(bridge: Arc<SharedBridge>) -> Option<GlobalHotKeyManager> {
    let manager = match GlobalHotKeyManager::new() {
        Ok(m) => m,
        Err(e) => {
            eprintln!("[Helio] 无法初始化全局快捷键管理器: {e}");
            return None;
        }
    };

    let hk_translate = HotKey::new(Some(Modifiers::ALT), Code::KeyD);
    let hk_replace = HotKey::new(Some(Modifiers::ALT), Code::KeyR);
    let hk_screenshot = HotKey::new(Some(Modifiers::ALT), Code::KeyS);

    if let Err(e) = manager.register(hk_translate) {
        eprintln!("[Helio] 注册 ⌥D 快捷键失败: {e}");
    }
    if let Err(e) = manager.register(hk_replace) {
        eprintln!("[Helio] 注册 ⌥R 快捷键失败: {e}");
    }
    if let Err(e) = manager.register(hk_screenshot) {
        eprintln!("[Helio] 注册 ⌥S 快捷键失败: {e}");
    }

    let id_translate = hk_translate.id();
    let id_replace = hk_replace.id();
    let id_screenshot = hk_screenshot.id();

    thread::spawn(move || {
        let rx = GlobalHotKeyEvent::receiver();
        while let Ok(event) = rx.recv() {
            if event.state != HotKeyState::Pressed {
                continue;
            }
            if event.id == id_translate {
                // Honor user's configured App Blacklist before grabbing selection.
                let cfg = AppConfig::load();
                if let Some(app_name) = macos::frontmost_app_name() {
                    if cfg.is_blacklisted(&app_name) {
                        continue;
                    }
                }
                // Only translate actively selected text — NEVER silently fall back to old clipboard text!
                if let Some(text) = macos::grab_selected_text() {
                    if cfg.hotkey_popup_mode == app::DisplayMode::Compact {
                        macos::snap_floating_near_cursor_async();
                    } else {
                        macos::show_and_activate_window_async();
                    }
                    bridge.push(AsyncEvent::HotkeyGrabbedText(text));
                } else {
                    macos::show_and_activate_window_async();
                    bridge.push(AsyncEvent::ToastMessage(String::from(
                        "未检测到选中文字（如需翻译剪贴板内容，请点击「剪贴板」按钮）",
                    )));
                }
            } else if event.id == id_replace {
                // Silent direct translate & replace (⌥R): NEVER pops up Helio or steals focus!
                let cfg = AppConfig::load();
                if let Some(app_name) = macos::frontmost_app_name() {
                    if cfg.is_blacklisted(&app_name) {
                        continue;
                    }
                }
                if let Some(text) = macos::grab_selected_text() {
                    bridge.push(AsyncEvent::HotkeyDirectReplace(text));
                }
            } else if event.id == id_screenshot {
                // Capture screenshot directly from background thread even if main window is hidden!
                let capture_gen = app::next_screenshot_capture_gen();
                let b = bridge.clone();
                thread::spawn(move || match macos::capture_region_png() {
                    Ok(macos::CaptureOutcome::Captured {
                        png_bytes,
                        fallback_notice,
                    }) => {
                        macos::show_and_activate_window_async();
                        if let Some(msg) = fallback_notice {
                            b.push(AsyncEvent::ToastMessage(msg));
                        }
                        b.push(AsyncEvent::ScreenshotCaptured {
                            capture_gen,
                            png_bytes,
                        });
                    }
                    Ok(macos::CaptureOutcome::CopiedOnly) => {
                        b.push(AsyncEvent::ToastMessage(String::from(
                            "已复制选区原图到剪贴板",
                        )));
                    }
                    Err(msg) => {
                        b.push(AsyncEvent::ScreenshotCancelled {
                            capture_gen,
                            message: msg,
                        });
                    }
                });
            }
        }
    });

    Some(manager)
}
