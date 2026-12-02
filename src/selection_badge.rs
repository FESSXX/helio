//! Native macOS cross-app floating selection icon (跨应用划词小图标).
//!
//! Monitors global mouse drag-selections and double-clicks across macOS apps without stealing focus:
//! - Queries macOS Accessibility (`AXUIElement` `AXSelectedText`) in <1ms without touching the clipboard.
//! - Pops up a crisp 34×34pt non-activating `NSPanel` showing Helio's chibi mascot right beside the cursor.
//! - Clicking the floating icon translates the selected text immediately (using AX text directly, or
//!   falling back to clipboard-preserving `⌘C` for non-AX apps like Canvas/WeChat).
//! - Auto-dismisses on any outside click, scroll, key press, or 5-second inactivity timeout.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::app::SharedBridge;

static ENABLED: AtomicBool = AtomicBool::new(true);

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
        NSBackingStoreType, NSColor, NSEvent, NSEventMask, NSEventType, NSImage, NSImageScaling,
        NSImageView, NSPanel, NSPopUpMenuWindowLevel, NSScreen, NSVisualEffectBlendingMode,
        NSVisualEffectMaterial, NSVisualEffectState, NSVisualEffectView,
        NSWindowCollectionBehavior, NSWindowStyleMask,
    };
    use objc2_foundation::{NSData, NSPoint, NSRect, NSSize};
    use std::cell::RefCell;
    use std::ptr::NonNull;
    use std::sync::Mutex;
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

    // Global state shared safely between main-thread monitors and background selection check.
    struct PendingBadge {
        text: Option<String>,
        cursor: (f64, f64),
        generation: u64,
    }

    static BRIDGE_SLOT: Mutex<Option<Arc<SharedBridge>>> = Mutex::new(None);
    static PENDING_BADGE: Mutex<Option<PendingBadge>> = Mutex::new(None);
    static SHOW_GEN: AtomicU64 = AtomicU64::new(0);
    static BADGE_VISIBLE: AtomicBool = AtomicBool::new(false);

    if let Ok(mut slot) = BRIDGE_SLOT.lock() {
        *slot = Some(bridge);
    }

    // Main-thread-only handles (NSPanel + event monitors kept alive for process lifetime).
    struct MainHandles {
        panel: Retained<NSPanel>,
        _global_monitor: Option<Retained<AnyObject>>,
        _local_monitor: Option<Retained<AnyObject>>,
    }

    thread_local! {
        static MAIN_HANDLES: RefCell<Option<MainHandles>> = const { RefCell::new(None) };
    }

    // Create the sleek 30x30 non-activating floating badge panel.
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

    // Helpers invoked on the main queue via dispatch_async_f.
    fn show_panel_on_main(cursor: (f64, f64), seq: u64) {
        let Some(mtm) = MainThreadMarker::new() else {
            return;
        };
        if SHOW_GEN.load(Ordering::SeqCst) != seq || !ENABLED.load(Ordering::Relaxed) {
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

            // Place snugly just above-right of cursor (+8pt right, +8pt up) so mouse travel is minimal
            // and it never blocks the next line being read; flip below/left automatically near edges.
            let mut x = cursor.0 + 8.0;
            let mut y = cursor.1 + 8.0;
            let min_x = visible.origin.x + 8.0;
            let max_x = visible.origin.x + visible.size.width - w - 8.0;
            let min_y = visible.origin.y + 8.0;
            let max_y = visible.origin.y + visible.size.height - h - 8.0;
            if x > max_x {
                x = (cursor.0 - w - 8.0).max(min_x);
            }
            if y > max_y {
                y = (cursor.1 - h - 10.0).max(min_y);
            }
            x = x.clamp(min_x, max_x.max(min_x));
            y = y.clamp(min_y, max_y.max(min_y));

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

    /// Dynamically checks if current mouse location is inside the visible floating badge panel
    /// (with a generous 3pt grace margin), avoiding stale `windowNumber() == -1` before first show.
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
            let pad = 3.0;
            loc.x >= f.origin.x - pad
                && loc.x <= f.origin.x + f.size.width + pad
                && loc.y >= f.origin.y - pad
                && loc.y <= f.origin.y + f.size.height + pad
        })
    }

    /// Dynamically checks if an NSEvent targets our floating badge panel.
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

    /// Atomically handles a click on the floating badge (guaranteed to run at most once per show,
    /// whether macOS delivers the click via localMonitor or globalMonitor).
    fn trigger_badge_click() {
        if !BADGE_VISIBLE.swap(false, Ordering::SeqCst) {
            return;
        }
        SHOW_GEN.fetch_add(1, Ordering::SeqCst);
        let cached = PENDING_BADGE
            .lock()
            .ok()
            .and_then(|mut g| g.take().and_then(|p| p.text));
        MAIN_HANDLES.with(|cell| {
            let borrow = cell.borrow();
            if let Some(handles) = borrow.as_ref() {
                handles.panel.orderOut(None);
            }
        });

        let bridge_opt = BRIDGE_SLOT.lock().ok().and_then(|g| g.clone());
        if let Some(bridge) = bridge_opt {
            thread::spawn(move || {
                // 1. Use AX text already captured at mouse-up (0ms)
                // 2. Retry AXSelectedText once more (in case browser AX finished hydrating)
                // 3. Fall back to instant native CGEvent Cmd+C after mouse-up settles (70ms)
                let text = cached
                    .or_else(|| match read_ax_selected_text() {
                        AxSelection::Text { text, .. } => Some(text),
                        _ => None,
                    })
                    .or_else(|| {
                        thread::sleep(Duration::from_millis(70));
                        crate::macos::grab_selected_text()
                    });

                if let Some(t) = text {
                    let cfg = crate::config::AppConfig::load();
                    if cfg.hotkey_popup_mode == crate::app::DisplayMode::Compact {
                        crate::macos::snap_floating_near_cursor_async();
                    } else {
                        crate::macos::show_and_activate_window_async();
                    }
                    bridge.push(crate::app::AsyncEvent::HotkeyGrabbedText(t));
                } else if !crate::macos::is_accessibility_granted() {
                    let _ = crate::macos::prompt_accessibility_permission();
                    crate::macos::show_and_activate_window_async();
                    bridge.push(crate::app::AsyncEvent::SelectionBadgeNeedsPermission);
                } else {
                    crate::macos::show_and_activate_window_async();
                    bridge.push(crate::app::AsyncEvent::SelectionBadgeEmpty);
                }
            });
        }
    }

    extern "C" fn main_show_cb(_: *mut std::ffi::c_void) {
        let info = PENDING_BADGE
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|p| (p.cursor, p.generation)));
        if let Some((cursor, seq)) = info {
            show_panel_on_main(cursor, seq);
        }
    }

    extern "C" fn main_hide_cb(_: *mut std::ffi::c_void) {
        hide_panel_on_main();
    }

    fn dispatch_main(f: extern "C" fn(*mut std::ffi::c_void)) {
        dispatch_on_main(f);
    }

    // Track left mouse down position, drag count & timestamp to distinguish intentional text
    // selections from casual clicks or hand-jitter inside input boxes.
    struct DragState {
        down_at: Option<(f64, f64, Instant)>,
        drag_events: u32,
    }
    static DRAG_STATE: Mutex<DragState> = Mutex::new(DragState {
        down_at: None,
        drag_events: 0,
    });

    // Local monitor: catches clicks directly on our non-activating floating badge panel!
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

    // Global monitor: detects text selections across all other apps & auto-dismisses on outside activity.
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
                if !ENABLED.load(Ordering::Relaxed) {
                    return;
                }
                let loc = NSEvent::mouseLocation();
                if let Ok(mut st) = DRAG_STATE.lock() {
                    st.down_at = Some((loc.x, loc.y, Instant::now()));
                    st.drag_events = 0;
                }
            }
            NSEventType::LeftMouseDragged => {
                if let Ok(mut st) = DRAG_STATE.lock() {
                    if st.down_at.is_some() {
                        st.drag_events = st.drag_events.saturating_add(1);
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
                if !ENABLED.load(Ordering::Relaxed) {
                    return;
                }
                let loc = NSEvent::mouseLocation();
                let click_count = ev.clickCount();
                let (down, drag_events) = DRAG_STATE
                    .lock()
                    .ok()
                    .map(|mut s| {
                        let d = s.down_at.take();
                        let c = s.drag_events;
                        s.drag_events = 0;
                        (d, c)
                    })
                    .unwrap_or((None, 0));

                let mut is_real_drag = false;
                let mut is_strict_fallback_drag = false;
                if let Some((dx0, dy0, t0)) = down {
                    let dx = (loc.x - dx0).abs();
                    let dy = (loc.y - dy0).abs();
                    let dist = (dx * dx + dy * dy).sqrt();
                    let elapsed = t0.elapsed();
                    // Require actual drag motion (>=2 drag events, >=16pt, >=60ms) so casual clicks
                    // with tiny hand movement NEVER trigger the floating icon!
                    if drag_events >= 2
                        && dist >= 16.0
                        && elapsed >= Duration::from_millis(60)
                        && elapsed < Duration::from_millis(2800)
                    {
                        is_real_drag = true;
                        // Even stricter horizontal drag requirement when an app doesn't expose AX text
                        if drag_events >= 3
                            && dx >= 28.0
                            && dy <= 55.0
                            && dx >= dy * 1.5
                            && elapsed >= Duration::from_millis(90)
                            && elapsed < Duration::from_millis(2000)
                        {
                            is_strict_fallback_drag = true;
                        }
                    }
                }
                let is_double_click = click_count == 2 && drag_events <= 1;

                if !is_real_drag && !is_double_click {
                    return;
                }

                // Skip Helio itself and user-blacklisted apps.
                if let Some(app_name) = crate::macos::frontmost_app_name() {
                    if app_name.eq_ignore_ascii_case("Helio") {
                        return;
                    }
                    let cfg = crate::config::AppConfig::load();
                    if cfg.is_blacklisted(&app_name) {
                        return;
                    }
                }

                let seq = SHOW_GEN.fetch_add(1, Ordering::SeqCst) + 1;
                let cursor = (loc.x, loc.y);

                // Probe AXSelectedText off-thread after a 40ms settle delay.
                thread::spawn(move || {
                    thread::sleep(Duration::from_millis(40));
                    if SHOW_GEN.load(Ordering::SeqCst) != seq || !ENABLED.load(Ordering::Relaxed) {
                        return;
                    }

                    let show_payload: Option<Option<String>> = match read_ax_selected_text() {
                        AxSelection::Text {
                            text,
                            is_single_line_input,
                        } => {
                            // Never pop up when simply clicking/double-clicking an address bar or
                            // search input (which often auto-selects a URL or existing text).
                            let looks_like_url = text.starts_with("http://")
                                || text.starts_with("https://")
                                || text.starts_with("www.");
                            if is_single_line_input && (!is_real_drag || looks_like_url) {
                                None
                            } else {
                                Some(Some(text))
                            }
                        }
                        AxSelection::Empty => None,
                        AxSelection::UnsupportedOrNonText {
                            skip_fallback,
                        } => {
                            // NEVER show blind fallback on single/double clicks or inside input boxes!
                            // Only allow fallback on a deliberate horizontal text-selection drag.
                            if !skip_fallback && is_strict_fallback_drag {
                                Some(None)
                            } else {
                                None
                            }
                        }
                    };

                    let Some(cached_text) = show_payload else {
                        return;
                    };

                    if SHOW_GEN.load(Ordering::SeqCst) != seq {
                        return;
                    }
                    if let Ok(mut pending) = PENDING_BADGE.lock() {
                        *pending = Some(PendingBadge {
                            text: cached_text,
                            cursor,
                            generation: seq,
                        });
                    }
                    dispatch_main(main_show_cb);

                    // Auto-hide after 4.5 seconds if the user ignores the floating icon.
                    thread::sleep(Duration::from_millis(4500));
                    if SHOW_GEN.load(Ordering::SeqCst) == seq && BADGE_VISIBLE.load(Ordering::SeqCst)
                    {
                        dispatch_main(main_hide_cb);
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

    // Save hide dispatcher for `set_enabled(false)`.
    if let Ok(mut h) = HIDE_CB_SLOT.lock() {
        *h = Some(main_hide_cb);
    }
}

#[cfg(target_os = "macos")]
enum AxSelection {
    Text {
        text: String,
        is_single_line_input: bool,
    },
    Empty,
    /// `skip_fallback` is true when focused element is a non-text UI widget or editable input box
    /// where blind fallback must never trigger.
    UnsupportedOrNonText { skip_fallback: bool },
}

/// Read currently selected text directly via macOS Accessibility API (`AXUIElement`) in <1ms,
/// without modifying the user's clipboard or triggering any beep.
#[cfg(target_os = "macos")]
fn read_ax_selected_text() -> AxSelection {
    use std::ffi::{CString, c_void};
    use std::ptr;

    type AXUIElementRef = *const c_void;
    type CFTypeRef = *const c_void;
    type CFStringRef = *const c_void;
    const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
    const K_AX_ERROR_SUCCESS: i32 = 0;

    #[link(name = "ApplicationServices", kind = "framework")]
    unsafe extern "C" {
        fn AXUIElementCreateSystemWide() -> AXUIElementRef;
        fn AXUIElementCopyAttributeValue(
            element: AXUIElementRef,
            attribute: CFStringRef,
            value: *mut CFTypeRef,
        ) -> i32;
        fn AXUIElementSetAttributeValue(
            element: AXUIElementRef,
            attribute: CFStringRef,
            value: CFTypeRef,
        ) -> i32;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        static kCFBooleanTrue: CFTypeRef;
        fn CFRelease(cf: CFTypeRef);
        fn CFStringCreateWithCString(
            alloc: CFTypeRef,
            c_str: *const i8,
            encoding: u32,
        ) -> CFStringRef;
        fn CFGetTypeID(cf: CFTypeRef) -> usize;
        fn CFStringGetTypeID() -> usize;
        fn CFStringGetLength(s: CFStringRef) -> isize;
        fn CFStringGetMaximumSizeForEncoding(length: isize, encoding: u32) -> isize;
        fn CFStringGetCString(
            s: CFStringRef,
            buffer: *mut u8,
            buffer_size: isize,
            encoding: u32,
        ) -> u8;
    }

    unsafe fn make_cf_str(s: &str) -> CFStringRef {
        let cs = CString::new(s).unwrap();
        unsafe { CFStringCreateWithCString(ptr::null(), cs.as_ptr(), K_CF_STRING_ENCODING_UTF8) }
    }

    unsafe fn cf_string_to_rust(cf: CFTypeRef) -> Option<String> {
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

    unsafe {
        let sys = AXUIElementCreateSystemWide();
        if sys.is_null() {
            return AxSelection::UnsupportedOrNonText {
                skip_fallback: false,
            };
        }

        // Politely enable AXManualAccessibility on focused Chromium/Electron app if needed.
        let attr_app = make_cf_str("AXFocusedApplication");
        let mut app_ref: CFTypeRef = ptr::null();
        if AXUIElementCopyAttributeValue(sys, attr_app, &mut app_ref) == K_AX_ERROR_SUCCESS
            && !app_ref.is_null()
        {
            let attr_manual = make_cf_str("AXManualAccessibility");
            let _ = AXUIElementSetAttributeValue(app_ref, attr_manual, kCFBooleanTrue);
            CFRelease(attr_manual);
            CFRelease(app_ref);
        }
        CFRelease(attr_app);

        let attr_focused = make_cf_str("AXFocusedUIElement");
        let mut focused: CFTypeRef = ptr::null();
        let err_focus = AXUIElementCopyAttributeValue(sys, attr_focused, &mut focused);
        CFRelease(attr_focused);
        CFRelease(sys);

        if err_focus != K_AX_ERROR_SUCCESS || focused.is_null() {
            return AxSelection::UnsupportedOrNonText {
                skip_fallback: false,
            };
        }

        // Check AXRole to skip non-text UI controls and treat editable input fields strictly.
        let attr_role = make_cf_str("AXRole");
        let mut role_val: CFTypeRef = ptr::null();
        let mut is_non_text = false;
        let mut is_single_line_input = false;
        let mut is_any_editable_input = false;
        if AXUIElementCopyAttributeValue(focused, attr_role, &mut role_val) == K_AX_ERROR_SUCCESS
            && !role_val.is_null()
        {
            if let Some(role) = cf_string_to_rust(role_val) {
                is_non_text = matches!(
                    role.as_str(),
                    "AXScrollBar"
                        | "AXButton"
                        | "AXSlider"
                        | "AXMenuItem"
                        | "AXMenuBarItem"
                        | "AXSplitter"
                        | "AXCheckBox"
                        | "AXRadioButton"
                        | "AXPopUpButton"
                        | "AXTabGroup"
                        | "AXToolbar"
                        | "AXGrowArea"
                        | "AXLink"
                        | "AXImage"
                );
                is_single_line_input = matches!(
                    role.as_str(),
                    "AXTextField" | "AXComboBox" | "AXSearchField"
                );
                is_any_editable_input = is_single_line_input || role == "AXTextArea";
            }
            CFRelease(role_val);
        }
        CFRelease(attr_role);

        if is_non_text {
            CFRelease(focused);
            return AxSelection::UnsupportedOrNonText {
                skip_fallback: true,
            };
        }

        let attr_sel = make_cf_str("AXSelectedText");
        let mut sel_val: CFTypeRef = ptr::null();
        let err_sel = AXUIElementCopyAttributeValue(focused, attr_sel, &mut sel_val);
        CFRelease(attr_sel);
        CFRelease(focused);

        if err_sel == K_AX_ERROR_SUCCESS && !sel_val.is_null() {
            let text_opt = cf_string_to_rust(sel_val);
            CFRelease(sel_val);
            if let Some(raw) = text_opt {
                let trimmed = raw.trim();
                if !trimmed.is_empty() && trimmed.chars().count() <= 4000 {
                    return AxSelection::Text {
                        text: trimmed.to_string(),
                        is_single_line_input,
                    };
                }
                return AxSelection::Empty;
            }
        }

        AxSelection::UnsupportedOrNonText {
            skip_fallback: is_any_editable_input,
        }
    }
}
