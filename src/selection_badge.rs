//! Native macOS cross-app floating selection icon (跨应用划词小图标),
//! modeled on OpenClip's battle-tested macOS selection detection pipeline:
//!
//! 1. **System Chrome & Window Move/Resize Guard**: Ignores gestures starting on menu bar / Dock,
//!    titlebar / toolbar (`AXUIElementCopyElementAtPosition`), or drags that move/resize a window.
//! 2. **Proactive Electron/Chromium AX Hydration**: Sets `AXManualAccessibility = true` on `mouseDown`
//!    so Chromium/Electron apps hydrate their AX tree during the drag (`0ms` AX read on `mouseUp`).
//! 3. **I-Beam Cursor Cue Tracking**: Samples `NSCursor::currentSystemCursor()` at `mouseDown`,
//!    during `mouseDragged`, and at `mouseUp` to distinguish text interactions from UI drags.
//! 4. **AX Selection Locality Gate (`SelectionGestureLocality`)**: Queries `AXSelectedTextRange` →
//!    `AXBoundsForRange` and rejects stale selections far outside the drag/double-click zone.
//! 5. **Verified-Text-Only Presentation**: Never shows the floating badge speculatively; only shows
//!    once real non-empty text is confirmed (via AX in <1ms, or Edit→Copy-gated silent `CGEvent`
//!    clipboard-preserving capture for non-AX web views), guaranteeing `0ms` translation on click.
//! 6. **Drag-Direction-Aware Placement (`PopupPositioner`)**: Places the 30×30pt frosted badge below
//!    cursor for top-to-bottom drags and above cursor otherwise, with automatic screen-edge flipping.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::app::SharedBridge;

static ENABLED: AtomicBool = AtomicBool::new(true);
static CAPTURE_SUPPRESSED: AtomicBool = AtomicBool::new(false);
static CAPTURE_SUPPRESS_UNTIL_MS: AtomicU64 = AtomicU64::new(0);

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Returns true while an interactive screenshot capture overlay is active (or within its brief
/// post-capture cooldown) so cross-app drag-to-select NEVER interferes with dragging a capture box.
pub fn is_capture_suppressed() -> bool {
    CAPTURE_SUPPRESSED.load(Ordering::SeqCst)
        || now_epoch_ms() < CAPTURE_SUPPRESS_UNTIL_MS.load(Ordering::SeqCst)
}

/// Mute cross-app selection monitoring during screenshot capture.
/// Without this, dragging a screenshot region over a non-activating overlay above a browser leaves
/// the browser as `frontmostApplication`, causing `LeftMouseUp` to fire synthetic `⌘C` right into
/// `helio-vision` (aborting capture as "copy only") or pop the floating badge over the toolbar!
pub fn set_capture_suppressed(suppressed: bool) {
    if suppressed {
        CAPTURE_SUPPRESSED.store(true, Ordering::SeqCst);
        #[cfg(target_os = "macos")]
        if let Ok(slot) = HIDE_CB_SLOT.lock() {
            if let Some(cb) = *slot {
                dispatch_on_main(cb);
            }
        }
    } else {
        CAPTURE_SUPPRESS_UNTIL_MS.store(now_epoch_ms().saturating_add(320), Ordering::SeqCst);
        CAPTURE_SUPPRESSED.store(false, Ordering::SeqCst);
    }
}

#[cfg(target_os = "macos")]
static HIDE_CB_SLOT: std::sync::Mutex<Option<extern "C" fn(*mut std::ffi::c_void)>> =
    std::sync::Mutex::new(None);

#[cfg(target_os = "macos")]
fn dispatch_on_main(f: extern "C" fn(*mut std::ffi::c_void)) {
    unsafe extern "C" {
        static _dispatch_main_q: std::ffi::c_void;
        fn dispatch_async_f(
            queue: *const std::ffi::c_void,
            context: *mut std::ffi::c_void,
            work: extern "C" fn(*mut std::ffi::c_void),
        );
    }
    unsafe {
        dispatch_async_f(std::ptr::addr_of!(_dispatch_main_q), std::ptr::null_mut(), f);
    }
}

pub fn set_enabled(enabled: bool) {
    ENABLED.store(enabled, Ordering::Relaxed);
    if !enabled {
        #[cfg(target_os = "macos")]
        if let Ok(slot) = HIDE_CB_SLOT.lock() {
            if let Some(cb) = *slot {
                dispatch_on_main(cb);
            }
        }
    }
}

#[cfg(not(target_os = "macos"))]
pub fn init(_bridge: Arc<SharedBridge>, enabled: bool) {
    ENABLED.store(enabled, Ordering::Relaxed);
}

#[cfg(target_os = "macos")]
pub fn init(bridge: Arc<SharedBridge>, enabled: bool) {
    use block2::RcBlock;
    use objc2::rc::Retained;
    use objc2::runtime::AnyObject;
    use objc2::{AnyThread, MainThreadMarker, MainThreadOnly};
    use objc2_app_kit::{
        NSBackingStoreType, NSColor, NSCursor, NSEvent, NSEventMask, NSEventType, NSImage,
        NSImageScaling, NSImageView, NSPanel, NSPopUpMenuWindowLevel, NSScreen,
        NSVisualEffectBlendingMode, NSVisualEffectMaterial, NSVisualEffectState,
        NSVisualEffectView, NSWindowCollectionBehavior, NSWindowStyleMask,
    };
    use objc2_foundation::{NSData, NSPoint, NSRect, NSSize};
    use std::cell::RefCell;
    use std::ptr::NonNull;
    use std::sync::{Mutex, OnceLock};
    use std::sync::atomic::AtomicU64;
    use std::thread;
    use std::time::{Duration, Instant};

    ENABLED.store(enabled, Ordering::Relaxed);

    static INITIALIZED: AtomicBool = AtomicBool::new(false);
    if INITIALIZED.swap(true, Ordering::SeqCst) {
        return;
    }

    let Some(mtm) = MainThreadMarker::new() else {
        return;
    };

    struct PendingBadge {
        text: String,
        cursor: (f64, f64),
        down_point: Option<(f64, f64)>,
        generation: u64,
    }

    static BRIDGE_SLOT: Mutex<Option<Arc<SharedBridge>>> = Mutex::new(None);
    static PENDING_BADGE: Mutex<Option<PendingBadge>> = Mutex::new(None);
    static SHOW_GEN: AtomicU64 = AtomicU64::new(0);
    static BADGE_VISIBLE: AtomicBool = AtomicBool::new(false);

    if let Ok(mut slot) = BRIDGE_SLOT.lock() {
        *slot = Some(bridge);
    }

    struct MainHandles {
        panel: Retained<NSPanel>,
        _global_monitor: Option<Retained<AnyObject>>,
        _local_monitor: Option<Retained<AnyObject>>,
    }

    thread_local! {
        static MAIN_HANDLES: RefCell<Option<MainHandles>> = const { RefCell::new(None) };
    }

    // Cache I-Beam cursor TIFF bytes once for fast cursor-cue comparison (<0.1ms).
    fn is_ibeam_cursor() -> bool {
        static IBEAM_TIFFS: OnceLock<(Option<Vec<u8>>, Option<Vec<u8>>)> = OnceLock::new();
        let (h_beam, v_beam) = IBEAM_TIFFS.get_or_init(|| {
            let h = NSCursor::IBeamCursor()
                .image()
                .TIFFRepresentation()
                .map(|d| d.to_vec());
            let v = NSCursor::IBeamCursorForVerticalLayout()
                .image()
                .TIFFRepresentation()
                .map(|d| d.to_vec());
            (h, v)
        });
        #[allow(deprecated)]
        let Some(cur) = NSCursor::currentSystemCursor() else {
            return false;
        };
        let Some(cur_tiff) = cur.image().TIFFRepresentation() else {
            return false;
        };
        let bytes = cur_tiff.to_vec();
        h_beam.as_ref().is_some_and(|b| b == &bytes)
            || v_beam.as_ref().is_some_and(|b| b == &bytes)
    }

    /// Screen geometry snapshot in Cocoa screen coordinates (captured on main thread).
    #[derive(Clone)]
    struct ScreenLayout {
        primary_max_y: f64,
        frames: Vec<(f64, f64, f64, f64)>,
    }

    fn capture_screen_layout(mtm: MainThreadMarker) -> ScreenLayout {
        let screens = NSScreen::screens(mtm);
        let mut primary_max_y = 900.0;
        let mut frames = Vec::new();
        for s in screens.iter() {
            let f = s.frame();
            if f.origin.x == 0.0 && f.origin.y == 0.0 {
                primary_max_y = f.origin.y + f.size.height;
            }
            frames.push((f.origin.x, f.origin.y, f.size.width, f.size.height));
        }
        if frames.is_empty() {
            frames.push((0.0, 0.0, 1440.0, 900.0));
        } else if primary_max_y == 900.0 {
            if let Some(first) = frames.first() {
                primary_max_y = first.1 + first.3;
            }
        }
        ScreenLayout {
            primary_max_y,
            frames,
        }
    }

    /// OpenClip system chrome gate: returns true if `point` sits on the macOS menu bar or Dock.
    fn is_system_chrome_location(mtm: MainThreadMarker, point: NSPoint) -> bool {
        for s in NSScreen::screens(mtm).iter() {
            let f = s.frame();
            if point.x >= f.origin.x
                && point.x <= f.origin.x + f.size.width
                && point.y >= f.origin.y
                && point.y <= f.origin.y + f.size.height
            {
                let v = s.visibleFrame();
                let in_visible = point.x >= v.origin.x
                    && point.x <= v.origin.x + v.size.width
                    && point.y >= v.origin.y
                    && point.y <= v.origin.y + v.size.height;
                return !in_visible;
            }
        }
        false
    }

    // Create sleek 30x30 non-activating floating badge panel.
    let badge_size = 30.0_f64;
    let rect = NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(badge_size, badge_size));
    let style = NSWindowStyleMask::Borderless | NSWindowStyleMask::NonactivatingPanel;
    let panel = NSPanel::initWithContentRect_styleMask_backing_defer(
        NSPanel::alloc(mtm),
        rect,
        style,
        NSBackingStoreType::Buffered,
        false,
    );
    panel.setOpaque(false);
    panel.setBackgroundColor(Some(&NSColor::clearColor()));
    panel.setHasShadow(true);
    panel.setLevel(NSPopUpMenuWindowLevel);
    panel.setHidesOnDeactivate(false);
    panel.setFloatingPanel(true);
    panel.setBecomesKeyOnlyIfNeeded(true);
    panel.setIgnoresMouseEvents(false);
    panel.setCollectionBehavior(
        NSWindowCollectionBehavior::CanJoinAllSpaces
            | NSWindowCollectionBehavior::FullScreenAuxiliary
            | NSWindowCollectionBehavior::Stationary
            | NSWindowCollectionBehavior::IgnoresCycle,
    );

    // Content view: native macOS frosted glass halo (`NSVisualEffectView`) + 24x24 chibi icon.
    let content = NSVisualEffectView::initWithFrame(NSVisualEffectView::alloc(mtm), rect);
    content.setMaterial(NSVisualEffectMaterial::Popover);
    content.setBlendingMode(NSVisualEffectBlendingMode::BehindWindow);
    content.setState(NSVisualEffectState::Active);
    content.setWantsLayer(true);
    if let Some(layer) = content.layer() {
        layer.setCornerRadius(9.0);
        layer.setMasksToBounds(true);
    }

    let png_bytes: &[u8] = include_bytes!("../assets/tray_icon.png");
    let ns_data = NSData::with_bytes(png_bytes);
    if let Some(img) = NSImage::initWithData(NSImage::alloc(), &ns_data) {
        let icon_rect = NSRect::new(NSPoint::new(3.0, 3.0), NSSize::new(24.0, 24.0));
        img.setSize(NSSize::new(24.0, 24.0));
        let iv = NSImageView::initWithFrame(NSImageView::alloc(mtm), icon_rect);
        iv.setImage(Some(&img));
        iv.setImageScaling(NSImageScaling::ScaleProportionallyUpOrDown);
        content.addSubview(&iv);
    }

    panel.setContentView(Some(&content));
    panel.orderOut(None);

    /// OpenClip-style `PopupPositioner`: places below cursor when dragging top-to-bottom (never
    /// covers selected lines), otherwise above cursor, flipping smoothly at screen edges.
    fn show_panel_on_main(cursor: (f64, f64), down_point: Option<(f64, f64)>, seq: u64) {
        let Some(mtm) = MainThreadMarker::new() else {
            return;
        };
        if SHOW_GEN.load(Ordering::SeqCst) != seq
            || !ENABLED.load(Ordering::Relaxed)
            || is_capture_suppressed()
        {
            return;
        }
        MAIN_HANDLES.with(|cell| {
            let borrow = cell.borrow();
            let Some(handles) = borrow.as_ref() else {
                return;
            };
            let w = 30.0;
            let h = 30.0;
            let visible = NSScreen::screens(mtm)
                .iter()
                .find(|s| {
                    let f = s.frame();
                    cursor.0 >= f.origin.x
                        && cursor.0 <= f.origin.x + f.size.width
                        && cursor.1 >= f.origin.y
                        && cursor.1 <= f.origin.y + f.size.height
                })
                .or_else(|| NSScreen::mainScreen(mtm))
                .map(|s| s.visibleFrame())
                .unwrap_or(NSRect::new(
                    NSPoint::new(0.0, 0.0),
                    NSSize::new(1440.0, 900.0),
                ));

            let dragged_downward = down_point.is_some_and(|(_, dy0)| dy0 > cursor.1 + 12.0);
            let gap = 14.0;
            let min_x = visible.origin.x + 8.0;
            let max_x = visible.origin.x + visible.size.width - w - 8.0;
            let min_y = visible.origin.y + 8.0;
            let max_y = visible.origin.y + visible.size.height - h - 8.0;

            let x = (cursor.0 - w / 2.0).clamp(min_x, max_x.max(min_x));
            let y = if dragged_downward {
                let below = cursor.1 - h - gap;
                if below >= min_y {
                    below
                } else {
                    (cursor.1 + gap).min(max_y.max(min_y))
                }
            } else {
                let above = cursor.1 + gap;
                if above <= max_y {
                    above
                } else {
                    (cursor.1 - h - gap).max(min_y)
                }
            }
            .clamp(min_y, max_y.max(min_y));

            handles.panel.setFrame_display(
                NSRect::new(NSPoint::new(x, y), NSSize::new(w, h)),
                true,
            );
            handles.panel.orderFrontRegardless();
            BADGE_VISIBLE.store(true, Ordering::SeqCst);
        });
    }

    fn hide_panel_on_main() {
        SHOW_GEN.fetch_add(1, Ordering::SeqCst);
        BADGE_VISIBLE.store(false, Ordering::SeqCst);
        if let Ok(mut pending) = PENDING_BADGE.lock() {
            *pending = None;
        }
        MAIN_HANDLES.with(|cell| {
            let borrow = cell.borrow();
            if let Some(handles) = borrow.as_ref() {
                handles.panel.orderOut(None);
            }
        });
    }

    fn is_cursor_inside_badge() -> bool {
        if !BADGE_VISIBLE.load(Ordering::SeqCst) {
            return false;
        }
        let loc = NSEvent::mouseLocation();
        MAIN_HANDLES.with(|cell| {
            let borrow = cell.borrow();
            let Some(handles) = borrow.as_ref() else {
                return false;
            };
            let f = handles.panel.frame();
            let pad = 4.0;
            loc.x >= f.origin.x - pad
                && loc.x <= f.origin.x + f.size.width + pad
                && loc.y >= f.origin.y - pad
                && loc.y <= f.origin.y + f.size.height + pad
        })
    }

    fn is_event_for_badge(ev: &NSEvent) -> bool {
        if !BADGE_VISIBLE.load(Ordering::SeqCst) {
            return false;
        }
        if is_cursor_inside_badge() {
            return true;
        }
        let Some(mtm) = MainThreadMarker::new() else {
            return false;
        };
        let Some(ev_win) = ev.window(mtm) else {
            return false;
        };
        let ev_num = ev_win.windowNumber();
        MAIN_HANDLES.with(|cell| {
            let borrow = cell.borrow();
            borrow
                .as_ref()
                .map(|h| h.panel.windowNumber() == ev_num)
                .unwrap_or(false)
        })
    }

    /// Click handler: because we NEVER show the badge without verified text already captured,
    /// clicking the badge ALWAYS translates in 0ms!
    fn trigger_badge_click() {
        if !BADGE_VISIBLE.swap(false, Ordering::SeqCst) {
            return;
        }
        SHOW_GEN.fetch_add(1, Ordering::SeqCst);
        let text_opt = PENDING_BADGE
            .lock()
            .ok()
            .and_then(|mut g| g.take().map(|p| p.text));
        MAIN_HANDLES.with(|cell| {
            let borrow = cell.borrow();
            if let Some(handles) = borrow.as_ref() {
                handles.panel.orderOut(None);
            }
        });

        let Some(text) = text_opt else {
            return;
        };
        crate::macos::record_frontmost_target_app();
        let bridge_opt = BRIDGE_SLOT.lock().ok().and_then(|g| g.clone());
        if let Some(bridge) = bridge_opt {
            let cfg = crate::config::AppConfig::load();
            if cfg.hotkey_popup_mode == crate::app::DisplayMode::Compact {
                crate::macos::snap_floating_near_cursor_async();
            } else {
                crate::macos::show_and_activate_window_async();
            }
            bridge.push(crate::app::AsyncEvent::HotkeyGrabbedText(text));
        }
    }

    extern "C" fn main_show_cb(_: *mut std::ffi::c_void) {
        let info = PENDING_BADGE
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|p| (p.cursor, p.down_point, p.generation)));
        if let Some((cursor, down_point, seq)) = info {
            show_panel_on_main(cursor, down_point, seq);
        }
    }

    extern "C" fn main_hide_cb(_: *mut std::ffi::c_void) {
        hide_panel_on_main();
    }

    struct GestureState {
        down_at: Option<(f64, f64, Instant)>,
        down_was_chrome: bool,
        down_is_beam: bool,
        drag_saw_beam: bool,
        drag_events: u32,
        down_win_frame: Option<(f64, f64, f64, f64)>,
    }
    static GESTURE: Mutex<GestureState> = Mutex::new(GestureState {
        down_at: None,
        down_was_chrome: false,
        down_is_beam: false,
        drag_saw_beam: false,
        drag_events: 0,
        down_win_frame: None,
    });

    // Local monitor: catches clicks directly on our non-activating floating badge panel.
    let local_block = RcBlock::new(move |ev_ptr: NonNull<NSEvent>| -> *mut NSEvent {
        let ev: &NSEvent = unsafe { ev_ptr.as_ref() };
        if ev.r#type() == NSEventType::LeftMouseDown && is_event_for_badge(ev) {
            trigger_badge_click();
            return std::ptr::null_mut();
        }
        ev_ptr.as_ptr()
    });
    let local_monitor = unsafe {
        NSEvent::addLocalMonitorForEventsMatchingMask_handler(
            NSEventMask::LeftMouseDown,
            &local_block,
        )
    };

    // Global monitor: OpenClip-grade gesture tracking across all macOS apps.
    let global_block = RcBlock::new(move |ev_ptr: NonNull<NSEvent>| {
        let ev: &NSEvent = unsafe { ev_ptr.as_ref() };
        let ty = ev.r#type();

        match ty {
            NSEventType::LeftMouseDown => {
                if BADGE_VISIBLE.load(Ordering::SeqCst) {
                    if is_cursor_inside_badge() {
                        trigger_badge_click();
                        return;
                    }
                    hide_panel_on_main();
                }
                if crate::macos::should_auto_dismiss_compact() {
                    crate::macos::hide_windows_to_background();
                }
                if !ENABLED.load(Ordering::Relaxed) || is_capture_suppressed() {
                    if let Ok(mut st) = GESTURE.lock() {
                        st.down_at = None;
                        st.down_was_chrome = false;
                        st.down_is_beam = false;
                        st.drag_saw_beam = false;
                        st.drag_events = 0;
                        st.down_win_frame = None;
                    }
                    return;
                }
                let loc = NSEvent::mouseLocation();
                let was_chrome = MainThreadMarker::new()
                    .map(|mtm| is_system_chrome_location(mtm, loc))
                    .unwrap_or(false);
                let beam = is_ibeam_cursor();
                // Proactively hydrate Chromium/Electron AX tree on mouseDown + snapshot window frame!
                let win_frame = if !was_chrome {
                    hydrate_focused_app_ax_and_window_frame()
                } else {
                    None
                };
                if let Ok(mut st) = GESTURE.lock() {
                    st.down_was_chrome = was_chrome;
                    st.down_at = if was_chrome {
                        None
                    } else {
                        Some((loc.x, loc.y, Instant::now()))
                    };
                    st.down_is_beam = beam;
                    st.drag_saw_beam = false;
                    st.drag_events = 0;
                    st.down_win_frame = win_frame;
                }
            }
            NSEventType::LeftMouseDragged => {
                if is_capture_suppressed() {
                    return;
                }
                if let Ok(mut st) = GESTURE.lock() {
                    if st.down_at.is_some() {
                        st.drag_events = st.drag_events.saturating_add(1);
                        if !st.drag_saw_beam && is_ibeam_cursor() {
                            st.drag_saw_beam = true;
                        }
                    }
                }
            }
            NSEventType::RightMouseDown => {
                if BADGE_VISIBLE.load(Ordering::SeqCst) {
                    hide_panel_on_main();
                }
                if crate::macos::should_auto_dismiss_compact() {
                    crate::macos::hide_windows_to_background();
                }
            }
            NSEventType::ScrollWheel | NSEventType::KeyDown => {
                if BADGE_VISIBLE.load(Ordering::SeqCst) {
                    hide_panel_on_main();
                }
            }
            NSEventType::LeftMouseUp => {
                if !ENABLED.load(Ordering::Relaxed) || is_capture_suppressed() {
                    if let Ok(mut st) = GESTURE.lock() {
                        st.down_at = None;
                        st.down_was_chrome = false;
                        st.down_is_beam = false;
                        st.drag_saw_beam = false;
                        st.drag_events = 0;
                        st.down_win_frame = None;
                    }
                    return;
                }
                let loc = NSEvent::mouseLocation();
                let click_count = ev.clickCount();
                let release_is_beam = is_ibeam_cursor();
                let screens = MainThreadMarker::new().map(capture_screen_layout);

                let (down, was_chrome, down_is_beam, drag_saw_beam, drag_events, down_win_frame) =
                    GESTURE
                        .lock()
                        .ok()
                        .map(|mut s| {
                            let d = s.down_at.take();
                            let c = s.down_was_chrome;
                            let b = s.down_is_beam;
                            let db = s.drag_saw_beam;
                            let de = s.drag_events;
                            let wf = s.down_win_frame.take();
                            s.down_was_chrome = false;
                            s.down_is_beam = false;
                            s.drag_saw_beam = false;
                            s.drag_events = 0;
                            (d, c, b, db, de, wf)
                        })
                        .unwrap_or((None, false, false, false, 0, None));

                if was_chrome {
                    return;
                }

                // Gesture qualification (OpenClip): require either real drag (>6pt & >=1 drag event)
                // or multi-click (clickCount >= 2). Plain single clicks NEVER proceed!
                let down_point = down.map(|(x, y, _)| (x, y));
                let is_drag = down.is_some_and(|(dx0, dy0, t0)| {
                    let dx = loc.x - dx0;
                    let dy = loc.y - dy0;
                    drag_events >= 1
                        && (dx * dx + dy * dy) > 36.0
                        && t0.elapsed() < Duration::from_millis(3000)
                });
                let is_multi_click = click_count >= 2;
                if !is_drag && !is_multi_click {
                    return;
                }

                // Skip Helio itself and user-blacklisted apps.
                let front_app = crate::macos::frontmost_app_name();
                if let Some(ref app_name) = front_app {
                    if app_name.eq_ignore_ascii_case("Helio") {
                        return;
                    }
                    let cfg = crate::config::AppConfig::load();
                    if cfg.is_blacklisted(app_name) {
                        return;
                    }
                }

                // Without Accessibility permission, we cannot read AX selection or verify text.
                if !crate::macos::is_accessibility_granted() {
                    return;
                }

                let has_text_cue = down_is_beam || drag_saw_beam || release_is_beam;
                let is_browser = front_app.as_deref().is_some_and(is_known_browser_name);
                let seq = SHOW_GEN.fetch_add(1, Ordering::SeqCst) + 1;
                let cursor = (loc.x, loc.y);

                thread::spawn(move || {
                    // OpenClip timing: 0ms delay on drag end (instant!), 50ms settle on multi-click
                    // so AppKit finishes any titlebar double-click zoom before checking window frame.
                    if is_multi_click {
                        thread::sleep(Duration::from_millis(50));
                    }
                    if SHOW_GEN.load(Ordering::SeqCst) != seq
                        || !ENABLED.load(Ordering::Relaxed)
                        || is_capture_suppressed()
                    {
                        return;
                    }

                    // 1. Window move / resize / titlebar zoom guard (OpenClip)
                    if let Some(before_wf) = down_win_frame {
                        if let Some(after_wf) = current_focused_window_frame() {
                            let moved = (before_wf.0 - after_wf.0).abs() > 1.0
                                || (before_wf.1 - after_wf.1).abs() > 1.0
                                || (before_wf.2 - after_wf.2).abs() > 1.0
                                || (before_wf.3 - after_wf.3).abs() > 1.0;
                            if moved {
                                return;
                            }
                        }
                    }

                    // 2. Window chrome hit-test at mouseDown point (`AXTitleBar` / `AXToolbar`)
                    if let (Some((dx0, dy0)), Some(layout)) = (down_point, &screens) {
                        let ax_y = layout.primary_max_y - dy0;
                        if is_point_on_window_chrome(dx0, ax_y) {
                            return;
                        }
                    }

                    // 3. Primary retrieval: Native AXSelectedText + AXBoundsForRange locality check (<1ms)
                    let confirmed_text: Option<String> = match read_ax_selection_with_bounds() {
                        AxSelection::Text {
                            text,
                            bounds_ax,
                            is_single_line_input,
                        } => {
                            let looks_like_url = text.starts_with("http://")
                                || text.starts_with("https://")
                                || text.starts_with("www.");
                            if is_single_line_input && (!is_drag || looks_like_url) {
                                None
                            } else if let (Some(ax_rect), Some(layout)) = (bounds_ax, &screens) {
                                // OpenClip SelectionGestureLocality: reject stale selections elsewhere!
                                let admitted = if click_count >= 3 {
                                    true // Triple-click paragraph bounds can be offset in Chromium
                                } else {
                                    selection_bounds_admits_gesture(
                                        ax_rect,
                                        is_drag,
                                        down_point,
                                        cursor,
                                        layout,
                                    )
                                };
                                if admitted { Some(text) } else { None }
                            } else {
                                Some(text)
                            }
                        }
                        AxSelection::Empty => None,
                        AxSelection::UnsupportedOrNonText { skip_fallback } => {
                            // 4. Verified Copy Fallback (OpenClip rule):
                            // Only run when AX didn't expose selection, element isn't a non-text
                            // control or empty input, pointer had an I-Beam cue (or is a browser),
                            // AND Edit -> Copy is actually enabled — then verify we got real text!
                            let eligible = !skip_fallback
                                && !is_capture_suppressed()
                                && (has_text_cue || is_browser)
                                && (is_drag || is_multi_click)
                                && is_edit_copy_menu_enabled();
                            if eligible {
                                crate::macos::grab_selected_text().filter(|t| {
                                    let tr = t.trim();
                                    !tr.is_empty() && tr.chars().count() <= 4000
                                })
                            } else {
                                None
                            }
                        }
                    };

                    let Some(text) = confirmed_text else {
                        return;
                    };
                    if SHOW_GEN.load(Ordering::SeqCst) != seq
                        || !ENABLED.load(Ordering::Relaxed)
                        || is_capture_suppressed()
                    {
                        return;
                    }

                    if let Ok(mut pending) = PENDING_BADGE.lock() {
                        *pending = Some(PendingBadge {
                            text,
                            cursor,
                            down_point,
                            generation: seq,
                        });
                    }
                    dispatch_on_main(main_show_cb);

                    // Auto-hide after 4.5 seconds if the user ignores the floating icon.
                    thread::sleep(Duration::from_millis(4500));
                    if SHOW_GEN.load(Ordering::SeqCst) == seq && BADGE_VISIBLE.load(Ordering::SeqCst)
                    {
                        dispatch_on_main(main_hide_cb);
                    }
                });
            }
            _ => {}
        }
    });

    let global_mask = NSEventMask::LeftMouseDown
        | NSEventMask::LeftMouseDragged
        | NSEventMask::LeftMouseUp
        | NSEventMask::RightMouseDown
        | NSEventMask::ScrollWheel
        | NSEventMask::KeyDown;
    let global_monitor =
        NSEvent::addGlobalMonitorForEventsMatchingMask_handler(global_mask, &global_block);

    MAIN_HANDLES.with(|cell| {
        *cell.borrow_mut() = Some(MainHandles {
            panel,
            _global_monitor: global_monitor,
            _local_monitor: local_monitor,
        });
    });

    if let Ok(mut h) = HIDE_CB_SLOT.lock() {
        *h = Some(main_hide_cb);
    }

    /// OpenClip `SelectionGestureLocality.admits`: flips AX top-left rect to Cocoa bottom-left and
    /// checks intersection against the user's drag or double-click zone.
    fn selection_bounds_admits_gesture(
        ax_rect: (f64, f64, f64, f64), // (x, y, w, h) in AX top-left coords
        is_drag: bool,
        down_point: Option<(f64, f64)>,
        cursor: (f64, f64),
        layout: &ScreenLayout,
    ) -> bool {
        let (ax_x, ax_y, ax_w, ax_h) = ax_rect;
        if !ax_w.is_finite() || !ax_h.is_finite() || ax_w < 2.0 || ax_h < 2.0 {
            return true; // Chromium 1x1 sentinel bounds fail open
        }
        // Flip top-left AX rect into Cocoa bottom-left screen coordinates.
        let b_min_x = ax_x;
        let b_max_x = ax_x + ax_w;
        let b_max_y = layout.primary_max_y - ax_y;
        let b_min_y = b_max_y - ax_h;

        // If AX bounds map nowhere on any display, fail open.
        let on_any_screen = layout.frames.iter().any(|&(sx, sy, sw, sh)| {
            b_max_x >= sx && b_min_x <= sx + sw && b_max_y >= sy && b_min_y <= sy + sh
        });
        if !on_any_screen {
            return true;
        }

        let (z_min_x, z_max_x, z_min_y, z_max_y) = if is_drag {
            if let Some((dx0, dy0)) = down_point {
                (
                    dx0.min(cursor.0) - 12.0,
                    dx0.max(cursor.0) + 12.0,
                    dy0.min(cursor.1) - 48.0,
                    dy0.max(cursor.1) + 48.0,
                )
            } else {
                (cursor.0 - 12.0, cursor.0 + 12.0, cursor.1 - 48.0, cursor.1 + 48.0)
            }
        } else {
            (cursor.0 - 12.0, cursor.0 + 12.0, cursor.1 - 12.0, cursor.1 + 12.0)
        };

        b_max_x >= z_min_x && b_min_x <= z_max_x && b_max_y >= z_min_y && b_min_y <= z_max_y
    }
}

#[cfg(target_os = "macos")]
fn is_known_browser_name(name: &str) -> bool {
    let lower = name.to_lowercase();
    lower.contains("chrome")
        || lower.contains("safari")
        || lower.contains("arc")
        || lower.contains("edge")
        || lower.contains("brave")
        || lower.contains("firefox")
        || lower.contains("zen")
        || lower.contains("dia")
        || lower.contains("opera")
        || lower.contains("vivaldi")
        || lower.contains("chromium")
        || lower.contains("orion")
}

#[cfg(target_os = "macos")]
enum AxSelection {
    Text {
        text: String,
        bounds_ax: Option<(f64, f64, f64, f64)>,
        is_single_line_input: bool,
    },
    Empty,
    UnsupportedOrNonText {
        skip_fallback: bool,
    },
}

// =============================================================================
// NATIVE MACOS ACCESSIBILITY (ApplicationServices + CoreFoundation) HELPERS
// =============================================================================
#[cfg(target_os = "macos")]
mod ax {
    use std::ffi::{CString, c_void};
    use std::ptr;

    pub type AXUIElementRef = *const c_void;
    pub type CFTypeRef = *const c_void;
    pub type CFStringRef = *const c_void;
    pub type CFArrayRef = *const c_void;

    pub const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
    pub const K_AX_ERROR_SUCCESS: i32 = 0;
    pub const K_AX_VALUE_CGPOINT: u32 = 1;
    pub const K_AX_VALUE_CGSIZE: u32 = 2;
    pub const K_AX_VALUE_CGRECT: u32 = 3;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct AxPoint {
        pub x: f64,
        pub y: f64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct AxSize {
        pub w: f64,
        pub h: f64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct AxRect {
        pub origin: AxPoint,
        pub size: AxSize,
    }

    #[link(name = "ApplicationServices", kind = "framework")]
    unsafe extern "C" {
        pub fn AXUIElementCreateSystemWide() -> AXUIElementRef;
        pub fn AXUIElementCopyAttributeValue(
            element: AXUIElementRef,
            attribute: CFStringRef,
            value: *mut CFTypeRef,
        ) -> i32;
        pub fn AXUIElementCopyParameterizedAttributeValue(
            element: AXUIElementRef,
            parameterized_attribute: CFStringRef,
            parameter: CFTypeRef,
            result: *mut CFTypeRef,
        ) -> i32;
        pub fn AXUIElementSetAttributeValue(
            element: AXUIElementRef,
            attribute: CFStringRef,
            value: CFTypeRef,
        ) -> i32;
        pub fn AXUIElementCopyElementAtPosition(
            application: AXUIElementRef,
            x: f32,
            y: f32,
            element: *mut AXUIElementRef,
        ) -> i32;
        pub fn AXUIElementSetMessagingTimeout(element: AXUIElementRef, timeout_sec: f32) -> i32;
        pub fn AXValueGetValue(value: CFTypeRef, value_type: u32, value_ptr: *mut c_void) -> u8;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        pub static kCFBooleanTrue: CFTypeRef;
        pub fn CFRelease(cf: CFTypeRef);
        pub fn CFStringCreateWithCString(
            alloc: CFTypeRef,
            c_str: *const i8,
            encoding: u32,
        ) -> CFStringRef;
        pub fn CFGetTypeID(cf: CFTypeRef) -> usize;
        pub fn CFStringGetTypeID() -> usize;
        pub fn CFBooleanGetTypeID() -> usize;
        pub fn CFBooleanGetValue(b: CFTypeRef) -> u8;
        pub fn CFArrayGetTypeID() -> usize;
        pub fn CFArrayGetCount(arr: CFArrayRef) -> isize;
        pub fn CFArrayGetValueAtIndex(arr: CFArrayRef, idx: isize) -> CFTypeRef;
        pub fn CFStringGetLength(s: CFStringRef) -> isize;
        pub fn CFStringGetMaximumSizeForEncoding(length: isize, encoding: u32) -> isize;
        pub fn CFStringGetCString(
            s: CFStringRef,
            buffer: *mut u8,
            buffer_size: isize,
            encoding: u32,
        ) -> u8;
    }

    pub unsafe fn make_cf_str(s: &str) -> CFStringRef {
        let cs = CString::new(s).unwrap();
        unsafe { CFStringCreateWithCString(ptr::null(), cs.as_ptr(), K_CF_STRING_ENCODING_UTF8) }
    }

    pub unsafe fn copy_attr(el: AXUIElementRef, name: &str) -> Option<CFTypeRef> {
        let attr = unsafe { make_cf_str(name) };
        let mut val: CFTypeRef = ptr::null();
        let err = unsafe { AXUIElementCopyAttributeValue(el, attr, &mut val) };
        unsafe { CFRelease(attr) };
        if err == K_AX_ERROR_SUCCESS && !val.is_null() {
            Some(val)
        } else {
            None
        }
    }

    pub unsafe fn cf_string_to_rust(cf: CFTypeRef) -> Option<String> {
        if cf.is_null() {
            return None;
        }
        unsafe {
            if CFGetTypeID(cf) != CFStringGetTypeID() {
                return None;
            }
            let len = CFStringGetLength(cf);
            if len <= 0 {
                return Some(String::new());
            }
            let max_size = CFStringGetMaximumSizeForEncoding(len, K_CF_STRING_ENCODING_UTF8) + 1;
            if max_size <= 0 || max_size > 1_000_000 {
                return None;
            }
            let mut buf = vec![0u8; max_size as usize];
            if CFStringGetCString(cf, buf.as_mut_ptr(), max_size, K_CF_STRING_ENCODING_UTF8) != 0 {
                let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
                buf.truncate(nul);
                String::from_utf8(buf).ok()
            } else {
                None
            }
        }
    }

    pub unsafe fn copy_string_attr(el: AXUIElementRef, name: &str) -> Option<String> {
        let val = unsafe { copy_attr(el, name)? };
        let s = unsafe { cf_string_to_rust(val) };
        unsafe { CFRelease(val) };
        s
    }

    pub unsafe fn copy_bool_attr(el: AXUIElementRef, name: &str) -> Option<bool> {
        let val = unsafe { copy_attr(el, name)? };
        let res = if unsafe { CFGetTypeID(val) == CFBooleanGetTypeID() } {
            Some(unsafe { CFBooleanGetValue(val) != 0 })
        } else {
            None
        };
        unsafe { CFRelease(val) };
        res
    }

    pub unsafe fn window_frame_of(win: AXUIElementRef) -> Option<(f64, f64, f64, f64)> {
        let pos_val = unsafe { copy_attr(win, "AXPosition")? };
        let size_val = unsafe { copy_attr(win, "AXSize") };
        let mut pt = AxPoint::default();
        let ok_p = unsafe {
            AXValueGetValue(pos_val, K_AX_VALUE_CGPOINT, (&mut pt as *mut AxPoint).cast()) != 0
        };
        unsafe { CFRelease(pos_val) };
        let Some(size_val) = size_val else {
            return None;
        };
        let mut sz = AxSize::default();
        let ok_s = unsafe {
            AXValueGetValue(size_val, K_AX_VALUE_CGSIZE, (&mut sz as *mut AxSize).cast()) != 0
        };
        unsafe { CFRelease(size_val) };
        if ok_p && ok_s {
            Some((pt.x, pt.y, sz.w, sz.h))
        } else {
            None
        }
    }
}

/// Proactively enables `AXManualAccessibility = true` on the frontmost app at `mouseDown`
/// and captures its focused window frame to detect window moves/resizes on `mouseUp`.
#[cfg(target_os = "macos")]
fn hydrate_focused_app_ax_and_window_frame() -> Option<(f64, f64, f64, f64)> {
    unsafe {
        let sys = ax::AXUIElementCreateSystemWide();
        if sys.is_null() {
            return None;
        }
        let app = ax::copy_attr(sys, "AXFocusedApplication");
        ax::CFRelease(sys);
        let app = app?;
        let _ = ax::AXUIElementSetMessagingTimeout(app, 0.08);
        let attr_manual = ax::make_cf_str("AXManualAccessibility");
        let _ = ax::AXUIElementSetAttributeValue(app, attr_manual, ax::kCFBooleanTrue);
        ax::CFRelease(attr_manual);

        let frame = ax::copy_attr(app, "AXFocusedWindow").and_then(|win| {
            let f = ax::window_frame_of(win);
            ax::CFRelease(win);
            f
        });
        ax::CFRelease(app);
        frame
    }
}

#[cfg(target_os = "macos")]
fn current_focused_window_frame() -> Option<(f64, f64, f64, f64)> {
    unsafe {
        let sys = ax::AXUIElementCreateSystemWide();
        if sys.is_null() {
            return None;
        }
        let app = ax::copy_attr(sys, "AXFocusedApplication");
        ax::CFRelease(sys);
        let app = app?;
        let _ = ax::AXUIElementSetMessagingTimeout(app, 0.08);
        let frame = ax::copy_attr(app, "AXFocusedWindow").and_then(|win| {
            let f = ax::window_frame_of(win);
            ax::CFRelease(win);
            f
        });
        ax::CFRelease(app);
        frame
    }
}

/// OpenClip `SelectionGestureTargetProbe.isWindowChrome`: walks up AXParent chain (max 8 hops)
/// from the hit element at `(ax_x, ax_y)` and returns true only if positively inside titlebar/toolbar.
#[cfg(target_os = "macos")]
fn is_point_on_window_chrome(ax_x: f64, ax_y: f64) -> bool {
    unsafe {
        let sys = ax::AXUIElementCreateSystemWide();
        if sys.is_null() {
            return false;
        }
        let mut hit: ax::AXUIElementRef = std::ptr::null();
        let err = ax::AXUIElementCopyElementAtPosition(sys, ax_x as f32, ax_y as f32, &mut hit);
        ax::CFRelease(sys);
        if err != ax::K_AX_ERROR_SUCCESS || hit.is_null() {
            return false;
        }

        let mut cur = hit;
        for _ in 0..8 {
            let _ = ax::AXUIElementSetMessagingTimeout(cur, 0.08);
            let role = ax::copy_string_attr(cur, "AXRole");
            let subrole = ax::copy_string_attr(cur, "AXSubrole");
            if let Some(ref r) = role {
                if matches!(
                    r.as_str(),
                    "AXTextField" | "AXTextArea" | "AXSearchField" | "AXComboBox" | "AXWebArea"
                ) {
                    ax::CFRelease(cur);
                    return false;
                }
                if r == "AXToolbar"
                    || r == "AXTitleBar"
                    || subrole.as_deref() == Some("AXTitleBar")
                {
                    ax::CFRelease(cur);
                    return true;
                }
                if r == "AXWindow" {
                    ax::CFRelease(cur);
                    return false;
                }
            } else {
                ax::CFRelease(cur);
                return false;
            }
            let next = ax::copy_attr(cur, "AXParent");
            ax::CFRelease(cur);
            match next {
                Some(p) => cur = p,
                None => return false,
            }
        }
        ax::CFRelease(cur);
        false
    }
}

/// Checks if the frontmost application's Edit → Copy menu item (`⌘C`) is currently enabled.
/// Prevents blind synthetic `⌘C` beeps when nothing is actually copyable.
#[cfg(target_os = "macos")]
fn is_edit_copy_menu_enabled() -> bool {
    unsafe {
        let sys = ax::AXUIElementCreateSystemWide();
        if sys.is_null() {
            return false;
        }
        let app = ax::copy_attr(sys, "AXFocusedApplication");
        ax::CFRelease(sys);
        let Some(app) = app else { return false };
        let _ = ax::AXUIElementSetMessagingTimeout(app, 0.08);
        let menubar = ax::copy_attr(app, "AXMenuBar");
        ax::CFRelease(app);
        let Some(menubar) = menubar else {
            return true; // Fail open for apps without standard AXMenuBar
        };

        let mut found_copy_item = false;
        let mut copy_enabled = false;

        if let Some(top_children) = ax::copy_attr(menubar, "AXChildren") {
            if ax::CFGetTypeID(top_children) == ax::CFArrayGetTypeID() {
                let top_count = ax::CFArrayGetCount(top_children).min(8);
                'outer: for i in 0..top_count {
                    let mb_item = ax::CFArrayGetValueAtIndex(top_children, i);
                    if mb_item.is_null() {
                        continue;
                    }
                    // Each menu bar item has one AXMenu child containing its menu items.
                    let Some(mb_sub) = ax::copy_attr(mb_item, "AXChildren") else {
                        continue;
                    };
                    if ax::CFGetTypeID(mb_sub) == ax::CFArrayGetTypeID()
                        && ax::CFArrayGetCount(mb_sub) > 0
                    {
                        let menu = ax::CFArrayGetValueAtIndex(mb_sub, 0);
                        if let Some(items) = ax::copy_attr(menu, "AXChildren") {
                            if ax::CFGetTypeID(items) == ax::CFArrayGetTypeID() {
                                let n = ax::CFArrayGetCount(items).min(40);
                                for j in 0..n {
                                    let mi = ax::CFArrayGetValueAtIndex(items, j);
                                    if mi.is_null() {
                                        continue;
                                    }
                                    // Match Copy by command key "C" with no extra modifiers (standard ⌘C)
                                    let cmd_char = ax::copy_string_attr(mi, "AXMenuItemCmdChar");
                                    if cmd_char
                                        .as_deref()
                                        .is_some_and(|c| c.eq_ignore_ascii_case("c"))
                                    {
                                        // Check title isn't Copy Style / Copy Link if possible, or check standard Copy
                                        let title =
                                            ax::copy_string_attr(mi, "AXTitle").unwrap_or_default();
                                        let is_plain_copy = title.eq_ignore_ascii_case("Copy")
                                            || title == "拷贝"
                                            || title == "复制";
                                        if is_plain_copy {
                                            found_copy_item = true;
                                            copy_enabled =
                                                ax::copy_bool_attr(mi, "AXEnabled").unwrap_or(false);
                                            ax::CFRelease(items);
                                            ax::CFRelease(mb_sub);
                                            break 'outer;
                                        }
                                    }
                                }
                            }
                            ax::CFRelease(items);
                        }
                    }
                    ax::CFRelease(mb_sub);
                }
            }
            ax::CFRelease(top_children);
        }
        ax::CFRelease(menubar);

        if found_copy_item {
            copy_enabled
        } else {
            true
        }
    }
}

/// Fast (<1ms) non-invasive AX selection read for `⌥D` hotkey — never touches the clipboard.
#[cfg(target_os = "macos")]
pub fn read_ax_selected_text_quick() -> Option<String> {
    if !crate::macos::is_accessibility_granted() {
        return None;
    }
    let _ = hydrate_focused_app_ax_and_window_frame();
    match read_ax_selection_with_bounds() {
        AxSelection::Text { text, .. } if !text.trim().is_empty() => Some(text),
        _ => None,
    }
}

#[cfg(not(target_os = "macos"))]
pub fn read_ax_selected_text_quick() -> Option<String> {
    None
}

/// Read `AXSelectedText` AND its screen bounding box (`AXSelectedTextRange` → `AXBoundsForRange`)
/// from the focused UI element in <1ms without modifying the clipboard.
#[cfg(target_os = "macos")]
fn read_ax_selection_with_bounds() -> AxSelection {
    unsafe {
        let sys = ax::AXUIElementCreateSystemWide();
        if sys.is_null() {
            return AxSelection::UnsupportedOrNonText {
                skip_fallback: false,
            };
        }

        let focused = ax::copy_attr(sys, "AXFocusedUIElement");
        ax::CFRelease(sys);

        let Some(focused) = focused else {
            return AxSelection::UnsupportedOrNonText {
                skip_fallback: false,
            };
        };
        let _ = ax::AXUIElementSetMessagingTimeout(focused, 0.12);

        let role = ax::copy_string_attr(focused, "AXRole").unwrap_or_default();
        let is_non_text = matches!(
            role.as_str(),
            "AXButton"
                | "AXCheckBox"
                | "AXColorWell"
                | "AXDateField"
                | "AXDisclosureTriangle"
                | "AXMenu"
                | "AXMenuBar"
                | "AXMenuBarItem"
                | "AXMenuButton"
                | "AXMenuItem"
                | "AXPopUpButton"
                | "AXRadioButton"
                | "AXScrollBar"
                | "AXSlider"
                | "AXTimeField"
                | "AXToolbar"
                | "AXValueIndicator"
                | "AXSplitter"
                | "AXTabGroup"
                | "AXGrowArea"
        );
        let is_single_line_input =
            matches!(role.as_str(), "AXTextField" | "AXComboBox" | "AXSearchField");
        let is_any_editable = is_single_line_input || role == "AXTextArea";

        if is_non_text {
            ax::CFRelease(focused);
            return AxSelection::UnsupportedOrNonText {
                skip_fallback: true,
            };
        }

        let sel_attr = ax::make_cf_str("AXSelectedText");
        let mut sel_val: ax::CFTypeRef = std::ptr::null();
        let err_sel = ax::AXUIElementCopyAttributeValue(focused, sel_attr, &mut sel_val);
        ax::CFRelease(sel_attr);

        if err_sel == ax::K_AX_ERROR_SUCCESS && !sel_val.is_null() {
            let text_opt = ax::cf_string_to_rust(sel_val);
            ax::CFRelease(sel_val);
            if let Some(raw) = text_opt {
                let trimmed = raw.trim();
                if !trimmed.is_empty() && trimmed.chars().count() <= 4000 {
                    // Query AXSelectedTextRange -> AXBoundsForRange for SelectionGestureLocality!
                    let bounds_ax = ax::copy_attr(focused, "AXSelectedTextRange").and_then(|rng| {
                        let attr_bfr = ax::make_cf_str("AXBoundsForRange");
                        let mut b_val: ax::CFTypeRef = std::ptr::null();
                        let ok = ax::AXUIElementCopyParameterizedAttributeValue(
                            focused,
                            attr_bfr,
                            rng,
                            &mut b_val,
                        ) == ax::K_AX_ERROR_SUCCESS
                            && !b_val.is_null();
                        ax::CFRelease(attr_bfr);
                        ax::CFRelease(rng);
                        if !ok {
                            return None;
                        }
                        let mut rect = ax::AxRect::default();
                        let unpacked = ax::AXValueGetValue(
                            b_val,
                            ax::K_AX_VALUE_CGRECT,
                            (&mut rect as *mut ax::AxRect).cast(),
                        ) != 0;
                        ax::CFRelease(b_val);
                        if unpacked {
                            Some((rect.origin.x, rect.origin.y, rect.size.w, rect.size.h))
                        } else {
                            None
                        }
                    });
                    ax::CFRelease(focused);
                    return AxSelection::Text {
                        text: trimmed.to_string(),
                        bounds_ax,
                        is_single_line_input,
                    };
                }
                ax::CFRelease(focused);
                return AxSelection::Empty;
            }
        }

        ax::CFRelease(focused);
        AxSelection::UnsupportedOrNonText {
            skip_fallback: is_any_editable,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capture_suppression_stays_active_during_and_briefly_after_capture() {
        CAPTURE_SUPPRESS_UNTIL_MS.store(0, Ordering::SeqCst);
        CAPTURE_SUPPRESSED.store(false, Ordering::SeqCst);
        assert!(!is_capture_suppressed());

        set_capture_suppressed(true);
        assert!(is_capture_suppressed());

        // Releasing suppression keeps a brief post-capture cooldown so trailing mouseUp never leaks.
        set_capture_suppressed(false);
        assert!(is_capture_suppressed());

        // Clearing cooldown restores normal selection badge operation.
        CAPTURE_SUPPRESS_UNTIL_MS.store(0, Ordering::SeqCst);
        assert!(!is_capture_suppressed());
    }
}
