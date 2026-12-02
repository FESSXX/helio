use std::io::Cursor;
use std::sync::Arc;
use std::thread;

use tray_icon::menu::{Menu, MenuEvent, MenuItem, PredefinedMenuItem};
use tray_icon::{Icon, TrayIcon, TrayIconBuilder};

use crate::app::{AsyncEvent, SharedBridge};

const TRAY_PNG: &[u8] = include_bytes!("../assets/tray_icon.png");

/// Owns the macOS Menu Bar status item for the lifetime of the application.
pub struct HelioTray {
    _icon: TrayIcon,
}

impl HelioTray {
    /// Must be called on the main thread after the windowing event loop / NSApplication is ready.
    pub fn init(bridge: Arc<SharedBridge>) -> Option<Self> {
        let icon = load_tray_icon()?;

        let item_show = MenuItem::new("显示 Helio", true, None);
        let item_compact = MenuItem::new("极简悬浮视图", true, None);
        let item_shot = MenuItem::new("截图原位翻译 (⌥S)", true, None);
        let item_history = MenuItem::new("翻译历史", true, None);
        let item_vocab = MenuItem::new("生词本", true, None);
        let item_settings = MenuItem::new("偏好设置与权限…", true, None);
        let item_quit = MenuItem::new("退出 Helio", true, None);

        let id_show = item_show.id().clone();
        let id_compact = item_compact.id().clone();
        let id_shot = item_shot.id().clone();
        let id_history = item_history.id().clone();
        let id_vocab = item_vocab.id().clone();
        let id_settings = item_settings.id().clone();
        let id_quit = item_quit.id().clone();

        let menu = Menu::new();
        let _ = menu.append_items(&[
            &item_show,
            &item_compact,
            &PredefinedMenuItem::separator(),
            &item_shot,
            &item_history,
            &item_vocab,
            &item_settings,
            &PredefinedMenuItem::separator(),
            &item_quit,
        ]);

        let tray = TrayIconBuilder::new()
            .with_menu(Box::new(menu))
            .with_tooltip("Helio · 划词翻译 (⌥D 划词 / ⌥S 截图)")
            .with_icon(icon)
            .with_icon_as_template(false)
            .build()
            .ok()?;

        thread::spawn(move || {
            let rx = MenuEvent::receiver();
            while let Ok(ev) = rx.recv() {
                if ev.id == id_show {
                    crate::macos::show_and_activate_window_async();
                    bridge.push(AsyncEvent::TrayShowEditorial);
                } else if ev.id == id_compact {
                    crate::macos::show_and_activate_window_async();
                    bridge.push(AsyncEvent::TrayShowCompact);
                } else if ev.id == id_shot {
                    let capture_gen = crate::app::next_screenshot_capture_gen();
                    let b = bridge.clone();
                    thread::spawn(move || match crate::macos::capture_region_png() {
                        Ok(crate::macos::CaptureOutcome::Captured {
                            png_bytes,
                            fallback_notice,
                        }) => {
                            crate::macos::show_and_activate_window_async();
                            if let Some(msg) = fallback_notice {
                                b.push(AsyncEvent::ToastMessage(msg));
                            }
                            b.push(AsyncEvent::ScreenshotCaptured {
                                capture_gen,
                                png_bytes,
                            });
                        }
                        Ok(crate::macos::CaptureOutcome::CopiedOnly) => {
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
                } else if ev.id == id_history {
                    crate::macos::show_and_activate_window_async();
                    bridge.push(AsyncEvent::TrayOpenHistory);
                } else if ev.id == id_vocab {
                    crate::macos::show_and_activate_window_async();
                    bridge.push(AsyncEvent::TrayOpenVocab);
                } else if ev.id == id_settings {
                    crate::macos::show_and_activate_window_async();
                    bridge.push(AsyncEvent::TrayOpenSettings);
                } else if ev.id == id_quit {
                    std::process::exit(0);
                }
            }
        });

        Some(Self { _icon: tray })
    }
}

fn load_tray_icon() -> Option<Icon> {
    let decoder = png::Decoder::new(Cursor::new(TRAY_PNG));
    let mut reader = decoder.read_info().ok()?;
    let mut buf = vec![0; reader.output_buffer_size()?];
    let info = reader.next_frame(&mut buf).ok()?;
    let bytes = &buf[..info.buffer_size()];
    Icon::from_rgba(bytes.to_vec(), info.width, info.height).ok()
}
