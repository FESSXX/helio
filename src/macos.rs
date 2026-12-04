use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::process::{Child, Command};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

static COMPACT_AUTO_DISMISS: AtomicBool = AtomicBool::new(false);
static COMPACT_SHOWN_AT_MS: AtomicU64 = AtomicU64::new(0);
static FORCE_DOCK_ICON: AtomicBool = AtomicBool::new(false);
static IN_COMPACT_CHROME: AtomicBool = AtomicBool::new(false);

/// Configure whether the user forced Helio to stay in the Dock even while in Compact bubble / background.
pub fn set_force_dock_icon(always_show: bool) {
    FORCE_DOCK_ICON.store(always_show, Ordering::Relaxed);
    let should_show = always_show || (!IN_COMPACT_CHROME.load(Ordering::Relaxed) && is_any_window_visible());
    set_dock_icon_visible(should_show);
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Enable/disable click-outside auto-hide for the unpinned Compact floating translation bubble.
pub fn set_compact_auto_dismiss(enabled: bool) {
    COMPACT_AUTO_DISMISS.store(enabled, Ordering::Relaxed);
}

/// Record the timestamp when the Compact bubble was popped open so the opening click itself
/// never accidentally auto-dismisses it within the 400ms grace period.
pub fn mark_compact_shown() {
    COMPACT_SHOWN_AT_MS.store(now_epoch_ms(), Ordering::Relaxed);
}

/// Returns true when an outside click should auto-hide Helio's unpinned Compact floating bubble.
pub fn should_auto_dismiss_compact() -> bool {
    if !COMPACT_AUTO_DISMISS.load(Ordering::Relaxed) {
        return false;
    }
    let shown_at = COMPACT_SHOWN_AT_MS.load(Ordering::Relaxed);
    if now_epoch_ms().saturating_sub(shown_at) < 420 {
        return false;
    }
    is_any_window_visible()
}

/// Toggle lightweight popover chrome for Compact mode (hide red/yellow/green traffic lights,
/// allow dragging anywhere on empty card background, and float across all Spaces & Full-Screen
/// apps without switching Spaces or stealing Dock activation) vs. full Editorial window chrome.
#[cfg(target_os = "macos")]
pub const EDITORIAL_MIN_WIDTH: f64 = 580.0;
pub const EDITORIAL_MIN_HEIGHT: f64 = 440.0;
pub const COMPACT_MIN_WIDTH: f64 = 360.0;
pub const COMPACT_MIN_HEIGHT: f64 = 188.0;

pub fn set_compact_window_chrome(compact: bool) {
    use objc2::MainThreadMarker;
    use objc2_app_kit::{
        NSApplication, NSWindowButton, NSWindowCollectionBehavior, NSWindowStyleMask,
    };
    use objc2_foundation::{NSPoint, NSRect, NSSize};

    IN_COMPACT_CHROME.store(compact, Ordering::Relaxed);
    // Smart Dynamic Dock: hide from Dock in Compact bubble (unless user forced always-show),
    // show in Dock when entering the full Editorial studio window!
    if compact {
        set_dock_icon_visible(FORCE_DOCK_ICON.load(Ordering::Relaxed));
    } else if is_any_window_visible() {
        set_dock_icon_visible(true);
    }

    let Some(mtm) = MainThreadMarker::new() else {
        return;
    };
    let (min_w, min_h) = if compact {
        (COMPACT_MIN_WIDTH, COMPACT_MIN_HEIGHT)
    } else {
        (EDITORIAL_MIN_WIDTH, EDITORIAL_MIN_HEIGHT)
    };
    let min_size = NSSize::new(min_w, min_h);
    let app = NSApplication::sharedApplication(mtm);
    for win in app.windows().iter() {
        if !win.styleMask().contains(NSWindowStyleMask::Titled) {
            continue;
        }
        for btn_kind in [
            NSWindowButton::CloseButton,
            NSWindowButton::MiniaturizeButton,
            NSWindowButton::ZoomButton,
        ] {
            if let Some(btn) = win.standardWindowButton(btn_kind) {
                btn.setHidden(compact);
            }
        }
        win.setMovableByWindowBackground(compact);
        win.setContentMinSize(min_size);
        win.setMinSize(min_size);
        let cur = win.frame();
        if cur.size.width < min_w || cur.size.height < min_h {
            let new_w = cur.size.width.max(min_w);
            let new_h = cur.size.height.max(min_h);
            let new_y = (cur.origin.y + cur.size.height - new_h).max(40.0);
            let rect = NSRect::new(NSPoint::new(cur.origin.x, new_y), NSSize::new(new_w, new_h));
            win.setFrame_display_animate(rect, true, false);
        }
        if compact {
            win.setCollectionBehavior(
                NSWindowCollectionBehavior::CanJoinAllSpaces
                    | NSWindowCollectionBehavior::FullScreenAuxiliary
                    | NSWindowCollectionBehavior::IgnoresCycle,
            );
        } else {
            win.setCollectionBehavior(NSWindowCollectionBehavior::Default);
        }
    }
}

#[cfg(not(target_os = "macos"))]
pub fn set_compact_window_chrome(_compact: bool) {}

/// Turn every Helio NSWindow into a clean transparent-titlebar Full-Size Content View window.
/// Deliberately avoids attaching a dummy empty `NSToolbar` (which on macOS 26/27 expands the system
/// titlebar hit-test region to ~52pt) AND explicitly triggers a real `NSWindow` frame resize on the
/// next main-queue tick so `winit` emits `WindowEvent::Resized` and CPUI's `CALayer` / `IOSurface`
/// align 1:1 with `WinitView` pointer coordinates (preventing a 28pt vertical click offset!).
#[cfg(target_os = "macos")]
pub fn apply_unified_titlebar() {
    use objc2::MainThreadMarker;
    use objc2_app_kit::{NSApplication, NSWindowStyleMask, NSWindowTitleVisibility};
    use std::ffi::c_void;

    unsafe extern "C" {
        static _dispatch_main_q: c_void;
        fn dispatch_async_f(
            queue: *const c_void,
            context: *mut c_void,
            work: extern "C" fn(*mut c_void),
        );
    }

    extern "C" fn sync_window_size(_: *mut c_void) {
        let Some(mtm) = MainThreadMarker::new() else {
            return;
        };
        let app = NSApplication::sharedApplication(mtm);
        for win in app.windows().iter() {
            if !win.styleMask().contains(NSWindowStyleMask::Titled) {
                continue;
            }
            let mut f = win.frame();
            f.size.height += 1.0;
            win.setFrame_display_animate(f, false, false);
            f.size.height -= 1.0;
            win.setFrame_display_animate(f, true, false);
        }
    }

    let Some(mtm) = MainThreadMarker::new() else {
        return;
    };
    let app = NSApplication::sharedApplication(mtm);
    let mut modified = false;
    for win in app.windows().iter() {
        let mask = win.styleMask();
        if !mask.contains(NSWindowStyleMask::Titled) {
            continue;
        }
        if !mask.contains(NSWindowStyleMask::FullSizeContentView) {
            let before_frame = win.frame();
            let before_content = win.contentRectForFrameRect(before_frame);
            let titlebar_h = (before_frame.size.height - before_content.size.height).max(0.0);

            win.setStyleMask(mask | NSWindowStyleMask::FullSizeContentView);
            win.setTitlebarAppearsTransparent(true);
            win.setTitleVisibility(NSWindowTitleVisibility::Hidden);
            // Shrink outer frame by exact OS titlebar height so contentView keeps its exact
            // logical size and CPUI's CALayer aligns 1:1 with pointer coordinates immediately.
            if titlebar_h > 0.5 && before_frame.size.height > titlebar_h + 100.0 {
                let mut f = before_frame;
                f.size.height -= titlebar_h;
                f.origin.y += titlebar_h;
                win.setFrame_display_animate(f, true, false);
            }
            modified = true;
        }
    }
    if modified {
        // Run once more on the next run-loop tick after `winit` finishes showing the window
        // so `WindowEvent::Resized` is 100% guaranteed to sync CPUI's CALayer bounds.
        unsafe {
            dispatch_async_f(
                std::ptr::addr_of!(_dispatch_main_q),
                std::ptr::null_mut(),
                sync_window_size,
            );
        }
    }
    install_native_quit_and_reopen_handlers();
}

/// Replace CPUI's `applicationShouldTerminate:` on the AppDelegate so **Dock → Quit** and **`⌘Q`**
/// ALWAYS terminate Helio immediately (while clicking the red `🔴` Close button / `⌘W` still routes
/// through `windowShouldClose:` → `close_requested()` to hide to the menu bar). Also hooks
/// `applicationShouldHandleReopen:hasVisibleWindows:` so clicking the Dock icon reopens Helio!
#[cfg(target_os = "macos")]
fn install_native_quit_and_reopen_handlers() {
    use objc2::ffi;
    use objc2::runtime::{AnyObject, Bool, Imp, Sel};
    use objc2::{class, msg_send, sel};
    use std::ffi::c_char;
    use std::sync::atomic::AtomicBool;

    static INSTALLED: AtomicBool = AtomicBool::new(false);
    if INSTALLED.swap(true, Ordering::SeqCst) {
        return;
    }

    const NS_TERMINATE_NOW: usize = 1;

    extern "C-unwind" fn helio_should_terminate(
        _: *mut AnyObject,
        _: Sel,
        _: *mut AnyObject,
    ) -> usize {
        NS_TERMINATE_NOW
    }

    extern "C-unwind" fn helio_should_handle_reopen(
        _: *mut AnyObject,
        _: Sel,
        _: *mut AnyObject,
        has_visible: Bool,
    ) -> Bool {
        if !has_visible.as_bool() || !is_any_window_visible() {
            show_and_activate_window();
        }
        Bool::YES
    }

    unsafe {
        let app: *mut AnyObject = msg_send![class!(NSApplication), sharedApplication];
        let delegate: *mut AnyObject = msg_send![app, delegate];
        if delegate.is_null() {
            return;
        }
        let cls = ffi::object_getClass(delegate).cast_mut();

        let term_imp: Imp = std::mem::transmute::<
            extern "C-unwind" fn(*mut AnyObject, Sel, *mut AnyObject) -> usize,
            Imp,
        >(helio_should_terminate);
        let term_types = c"Q@:@".as_ptr().cast::<c_char>();
        let _ = ffi::class_replaceMethod(
            cls,
            sel!(applicationShouldTerminate:),
            term_imp,
            term_types,
        );

        let reopen_imp: Imp = std::mem::transmute::<
            extern "C-unwind" fn(*mut AnyObject, Sel, *mut AnyObject, Bool) -> Bool,
            Imp,
        >(helio_should_handle_reopen);
        let reopen_types = c"B@:@B".as_ptr().cast::<c_char>();
        let _ = ffi::class_replaceMethod(
            cls,
            sel!(applicationShouldHandleReopen:hasVisibleWindows:),
            reopen_imp,
            reopen_types,
        );

        // Ensure WinitView always accepts first mouse so buttons inside the non-activating
        // Compact floating bubble respond on the very first click without stealing Dock focus!
        if let Some(mtm) = objc2::MainThreadMarker::new() {
            let ns_app = objc2_app_kit::NSApplication::sharedApplication(mtm);
            for win in ns_app.windows().iter() {
                if !win
                    .styleMask()
                    .contains(objc2_app_kit::NSWindowStyleMask::Titled)
                {
                    continue;
                }
                if let Some(cv) = win.contentView() {
                    extern "C-unwind" fn always_accept_first_mouse(
                        _: *mut AnyObject,
                        _: Sel,
                        _: *mut AnyObject,
                    ) -> Bool {
                        Bool::YES
                    }
                    let cv_ptr: *const AnyObject = (&*cv as *const objc2_app_kit::NSView).cast();
                    let cv_cls = ffi::object_getClass(cv_ptr).cast_mut();
                    let afm_imp: Imp = std::mem::transmute::<
                        extern "C-unwind" fn(*mut AnyObject, Sel, *mut AnyObject) -> Bool,
                        Imp,
                    >(always_accept_first_mouse);
                    let afm_types = c"B@:@".as_ptr().cast::<c_char>();
                    let _ = ffi::class_replaceMethod(
                        cv_cls,
                        sel!(acceptsFirstMouse:),
                        afm_imp,
                        afm_types,
                    );
                }
            }
        }
    }
}

#[cfg(not(target_os = "macos"))]
pub fn apply_unified_titlebar() {}

/// Show or hide Helio's macOS Dock icon dynamically (`Accessory` = pure menu-bar app like Bob,
/// `Regular` = standard Dock application).
#[cfg(target_os = "macos")]
pub fn set_dock_icon_visible(visible: bool) {
    use objc2::MainThreadMarker;
    use objc2_app_kit::{NSApplication, NSApplicationActivationPolicy};

    let Some(mtm) = MainThreadMarker::new() else {
        return;
    };
    let app = NSApplication::sharedApplication(mtm);
    let policy = if visible {
        NSApplicationActivationPolicy::Regular
    } else {
        NSApplicationActivationPolicy::Accessory
    };
    let _ = app.setActivationPolicy(policy);
}

#[cfg(not(target_os = "macos"))]
pub fn set_dock_icon_visible(_visible: bool) {}

/// Set real-time macOS window opacity (`0.65..=1.0`) via native `NSWindow::setAlphaValue`.
#[cfg(target_os = "macos")]
pub fn set_window_opacity(opacity: f64) {
    use objc2::MainThreadMarker;
    use objc2_app_kit::{NSApplication, NSWindowStyleMask};

    let Some(mtm) = MainThreadMarker::new() else {
        return;
    };
    let alpha = opacity.clamp(0.65, 1.0);
    let app = NSApplication::sharedApplication(mtm);
    for win in app.windows().iter() {
        if !win.styleMask().contains(NSWindowStyleMask::Titled) {
            continue;
        }
        win.setAlphaValue(alpha);
    }
}

#[cfg(not(target_os = "macos"))]
pub fn set_window_opacity(_opacity: f64) {}

/// Open `~/.config/helio` in macOS Finder for easy backup/inspection of config, history & vocab.
pub fn open_config_dir() {
    if let Some(home) = std::env::var_os("HOME") {
        let dir = PathBuf::from(home).join(".config").join("helio");
        let _ = std::fs::create_dir_all(&dir);
        let _ = Command::new("open").arg(dir).spawn();
    }
}

/// Restore crisp 100% opaque window presentation so CPUI text & buttons stay razor-sharp.
#[cfg(target_os = "macos")]
pub fn apply_native_liquid_glass(_enabled: bool, _dark: bool) {
    use objc2::MainThreadMarker;
    use objc2_app_kit::{
        NSAppearanceCustomization, NSApplication, NSUserInterfaceItemIdentification,
        NSWindowStyleMask,
    };

    let Some(mtm) = MainThreadMarker::new() else {
        return;
    };
    let app = NSApplication::sharedApplication(mtm);
    for win in app.windows().iter() {
        if !win.styleMask().contains(NSWindowStyleMask::Titled) {
            continue;
        }
        win.setOpaque(true);
        win.setAppearance(None);
        if let Some(content_view) = win.contentView() {
            if let Some(superview) = unsafe { content_view.superview() } {
                for sub in superview.subviews().iter() {
                    if sub
                        .identifier()
                        .map(|id| id.to_string() == "helio.liquid-glass")
                        .unwrap_or(false)
                    {
                        sub.setHidden(true);
                    }
                }
            }
            if let Some(root_layer) = content_view.layer() {
                root_layer.setOpaque(true);
                if let Some(sublayers) = unsafe { root_layer.sublayers() } {
                    for sub in sublayers.iter() {
                        sub.setOpaque(true);
                        sub.setOpacity(1.0);
                    }
                }
            }
        }
    }
}

#[cfg(not(target_os = "macos"))]
pub fn apply_native_liquid_glass(_enabled: bool, _dark: bool) {}

/// Ask macOS libmalloc to release unused freed magazine pages back to the OS (`madvise(MADV_FREE)`).
#[cfg(target_os = "macos")]
pub fn trim_idle_memory() {
    use std::ffi::c_void;
    unsafe extern "C" {
        fn malloc_zone_pressure_relief(zone: *mut c_void, goal: usize) -> usize;
    }
    unsafe {
        let _ = malloc_zone_pressure_relief(std::ptr::null_mut(), 0);
    }
}

#[cfg(not(target_os = "macos"))]
pub fn trim_idle_memory() {}

/// One-shot delayed memory trim after initial icon/UI startup allocations settle.
pub fn schedule_startup_memory_trim() {
    static SCHEDULED: AtomicBool = AtomicBool::new(false);
    if SCHEDULED.swap(true, Ordering::SeqCst) {
        return;
    }
    #[cfg(target_os = "macos")]
    thread::spawn(|| {
        thread::sleep(Duration::from_secs(2));
        trim_idle_memory();
    });
}

/// Hide all Helio windows to the background without quitting (keeps menu bar icon & hotkeys alive).
#[cfg(target_os = "macos")]
pub fn hide_windows_to_background() {
    use objc2::MainThreadMarker;
    use objc2_app_kit::{NSApplication, NSWindowStyleMask};

    let Some(mtm) = MainThreadMarker::new() else {
        return;
    };
    let app = NSApplication::sharedApplication(mtm);
    for win in app.windows().iter() {
        if !win.styleMask().contains(NSWindowStyleMask::Titled) {
            continue;
        }
        win.orderOut(None);
    }
    // Hidden in menu-bar background -> automatically vanish from Dock unless forced always-show.
    if !FORCE_DOCK_ICON.load(Ordering::Relaxed) {
        set_dock_icon_visible(false);
    }
    // Reclaim freed malloc magazine pages right after hiding to keep background footprint minimal.
    trim_idle_memory();
    thread::spawn(|| {
        thread::sleep(Duration::from_millis(350));
        trim_idle_memory();
    });
}

#[cfg(not(target_os = "macos"))]
pub fn hide_windows_to_background() {}

/// Bring Helio's main window back to the front and focus it (works even after hiding to background).
#[cfg(target_os = "macos")]
pub fn show_and_activate_window() {
    use objc2::MainThreadMarker;
    use objc2_app_kit::{NSApplication, NSWindowStyleMask};

    let Some(mtm) = MainThreadMarker::new() else {
        return;
    };
    // Showing full Editorial window -> dynamically restore Dock icon & Cmd+Tab presence!
    if !IN_COMPACT_CHROME.load(Ordering::Relaxed) {
        set_dock_icon_visible(true);
    }
    let app = NSApplication::sharedApplication(mtm);
    for win in app.windows().iter() {
        if !win.styleMask().contains(NSWindowStyleMask::Titled) {
            continue;
        }
        win.makeKeyAndOrderFront(None);
    }
    #[allow(deprecated)]
    app.activateIgnoringOtherApps(true);
}

#[cfg(not(target_os = "macos"))]
pub fn show_and_activate_window() {}

/// Thread-safe helper: dispatch `show_and_activate_window()` onto macOS's main queue
/// so a window hidden via `orderOut` pops back immediately even before CPUI redraws!
#[cfg(target_os = "macos")]
pub fn show_and_activate_window_async() {
    use std::ffi::c_void;

    unsafe extern "C" {
        static _dispatch_main_q: c_void;
        fn dispatch_async_f(
            queue: *const c_void,
            context: *mut c_void,
            work: extern "C" fn(*mut c_void),
        );
    }

    extern "C" fn work(_: *mut c_void) {
        show_and_activate_window();
    }

    unsafe {
        dispatch_async_f(std::ptr::addr_of!(_dispatch_main_q), std::ptr::null_mut(), work);
    }
}

#[cfg(not(target_os = "macos"))]
pub fn show_and_activate_window_async() {}

/// Toggle macOS window floating level (`NSFloatingWindowLevel` = 3 vs normal = 0).
#[cfg(target_os = "macos")]
pub fn set_window_floating(floating: bool) {
    use objc2::MainThreadMarker;
    use objc2_app_kit::{
        NSApplication, NSFloatingWindowLevel, NSNormalWindowLevel, NSWindowStyleMask,
    };

    let Some(mtm) = MainThreadMarker::new() else {
        return;
    };
    let app = NSApplication::sharedApplication(mtm);
    let level = if floating {
        NSFloatingWindowLevel
    } else {
        NSNormalWindowLevel
    };
    for win in app.windows().iter() {
        if !win.styleMask().contains(NSWindowStyleMask::Titled) {
            continue;
        }
        win.setLevel(level);
    }
}

#[cfg(not(target_os = "macos"))]
pub fn set_window_floating(_floating: bool) {}

/// Resize and position Helio cleanly below the current mouse cursor (clamped inside screen visible frame)
/// for true floating popover selection translation!
#[cfg(target_os = "macos")]
pub fn snap_floating_near_cursor(width: f64, height: f64) {
    use objc2::MainThreadMarker;
    use objc2_app_kit::{
        NSApplication, NSEvent, NSFloatingWindowLevel, NSScreen, NSWindowStyleMask,
    };
    use objc2_foundation::{NSPoint, NSRect, NSSize};

    let Some(mtm) = MainThreadMarker::new() else {
        return;
    };
    let mouse = NSEvent::mouseLocation();
    let app = NSApplication::sharedApplication(mtm);

    // Find the screen containing the mouse cursor, or fall back to mainScreen.
    let visible = NSScreen::screens(mtm)
        .iter()
        .find(|s| {
            let f = s.frame();
            mouse.x >= f.origin.x
                && mouse.x <= f.origin.x + f.size.width
                && mouse.y >= f.origin.y
                && mouse.y <= f.origin.y + f.size.height
        })
        .or_else(|| NSScreen::mainScreen(mtm))
        .map(|s| s.visibleFrame())
        .unwrap_or(NSRect::new(
            NSPoint::new(0.0, 0.0),
            NSSize::new(1440.0, 900.0),
        ));

    // macOS screen coordinates have bottom-left origin: place popover 14pt below cursor without occluding selection!
    let mut x = mouse.x - width * 0.25;
    let mut y = mouse.y - height - 16.0;

    let min_x = visible.origin.x + 12.0;
    let max_x = visible.origin.x + visible.size.width - width - 12.0;
    if max_x >= min_x {
        x = x.clamp(min_x, max_x);
    }
    let min_y = visible.origin.y + 12.0;
    let max_y = visible.origin.y + visible.size.height - height - 12.0;
    if y < min_y {
        // Flip above cursor if near bottom edge of screen
        y = (mouse.y + 18.0).min(max_y.max(min_y));
    }

    let rect = NSRect::new(NSPoint::new(x, y), NSSize::new(width, height));
    set_compact_window_chrome(true);
    mark_compact_shown();
    for win in app.windows().iter() {
        if !win.styleMask().contains(NSWindowStyleMask::Titled) {
            continue;
        }
        win.setLevel(NSFloatingWindowLevel);
        win.setFrame_display_animate(rect, true, false);
        // Float cleanly above the active app / full-screen Space WITHOUT activating Helio's
        // Dock app or stealing the macOS menu bar & Spaces focus!
        win.orderFrontRegardless();
    }
}

#[cfg(not(target_os = "macos"))]
pub fn snap_floating_near_cursor(_width: f64, _height: f64) {}

/// Thread-safe helper: dispatch `snap_floating_near_cursor(380, 198)` onto macOS's main queue
/// so a background-hidden Helio pops right beside the cursor on `⌥D` or floating-icon click!
#[cfg(target_os = "macos")]
pub fn snap_floating_near_cursor_async() {
    use std::ffi::c_void;

    unsafe extern "C" {
        static _dispatch_main_q: c_void;
        fn dispatch_async_f(
            queue: *const c_void,
            context: *mut c_void,
            work: extern "C" fn(*mut c_void),
        );
    }

    extern "C" fn work(_: *mut c_void) {
        snap_floating_near_cursor(396.0, 188.0);
    }

    unsafe {
        dispatch_async_f(std::ptr::addr_of!(_dispatch_main_q), std::ptr::null_mut(), work);
    }
}

#[cfg(not(target_os = "macos"))]
pub fn snap_floating_near_cursor_async() {}

static CAPTURE_HIDDEN_WAS_VISIBLE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Temporarily hide Helio's own windows on the main thread before freezing the screen for capture
/// so Helio never blocks the content underneath the user wants to screenshot.
#[cfg(target_os = "macos")]
pub fn hide_windows_for_capture_async() {
    use std::ffi::c_void;

    unsafe extern "C" {
        static _dispatch_main_q: c_void;
        fn dispatch_async_f(
            queue: *const c_void,
            context: *mut c_void,
            work: extern "C" fn(*mut c_void),
        );
    }

    extern "C" fn work(_: *mut c_void) {
        use objc2::MainThreadMarker;
        use objc2_app_kit::{NSApplication, NSWindowStyleMask};

        let Some(mtm) = MainThreadMarker::new() else {
            return;
        };
        let app = NSApplication::sharedApplication(mtm);
        let was_frontmost = app.isActive();
        let mut any_visible = false;
        for win in app.windows().iter() {
            if !win.styleMask().contains(NSWindowStyleMask::Titled) {
                continue;
            }
            if win.isVisible() {
                any_visible = true;
                win.orderOut(None);
            }
        }
        // Only restore Helio on cancel if Helio itself was the active foreground app before capture!
        // When triggered via ⌥S from another app, pressing Esc stays 100% silent and never pops up Helio.
        CAPTURE_HIDDEN_WAS_VISIBLE.store(
            was_frontmost && any_visible,
            std::sync::atomic::Ordering::SeqCst,
        );
    }

    unsafe {
        dispatch_async_f(std::ptr::addr_of!(_dispatch_main_q), std::ptr::null_mut(), work);
    }
}

#[cfg(not(target_os = "macos"))]
pub fn hide_windows_for_capture_async() {}

/// Restore Helio's window if it was visible before capture and the user cancelled or only copied the crop.
#[cfg(target_os = "macos")]
pub fn restore_windows_after_capture_cancel_async() {
    if CAPTURE_HIDDEN_WAS_VISIBLE.swap(false, std::sync::atomic::Ordering::SeqCst) {
        show_and_activate_window_async();
    }
}

#[cfg(not(target_os = "macos"))]
pub fn restore_windows_after_capture_cancel_async() {}

/// Write PNG bytes directly to the system clipboard (for 1-click "复制译图").
#[allow(dead_code)]
#[cfg(target_os = "macos")]
pub fn write_clipboard_png(png_bytes: &[u8]) -> Result<(), String> {
    use objc2_app_kit::{NSPasteboard, NSPasteboardTypePNG};
    use objc2_foundation::NSData;

    if png_bytes.is_empty() {
        return Err("没有可复制的图片内容".to_string());
    }
    let pb = NSPasteboard::generalPasteboard();
    pb.clearContents();
    let data = NSData::with_bytes(png_bytes);
    let ok = unsafe { pb.setData_forType(Some(&data), NSPasteboardTypePNG) };
    if ok {
        Ok(())
    } else {
        Err("写入图片到剪贴板失败".to_string())
    }
}

#[cfg(not(target_os = "macos"))]
pub fn write_clipboard_png(_png_bytes: &[u8]) -> Result<(), String> {
    Err("当前平台暂不支持直接复制 PNG 到剪贴板".to_string())
}

/// Smoothly resize Helio to full editorial dimensions without losing position on screen.
#[cfg(target_os = "macos")]
pub fn resize_window_to(width: f64, height: f64, floating: bool) {
    use objc2::MainThreadMarker;
    use objc2_app_kit::{
        NSApplication, NSFloatingWindowLevel, NSNormalWindowLevel, NSWindowStyleMask,
    };
    use objc2_foundation::{NSPoint, NSRect, NSSize};

    let Some(mtm) = MainThreadMarker::new() else {
        return;
    };
    let app = NSApplication::sharedApplication(mtm);
    let level = if floating {
        NSFloatingWindowLevel
    } else {
        NSNormalWindowLevel
    };
    let (min_w, min_h) = if IN_COMPACT_CHROME.load(Ordering::Relaxed) {
        (COMPACT_MIN_WIDTH, COMPACT_MIN_HEIGHT)
    } else {
        (EDITORIAL_MIN_WIDTH, EDITORIAL_MIN_HEIGHT)
    };
    let width = width.max(min_w);
    let height = height.max(min_h);
    for win in app.windows().iter() {
        if !win.styleMask().contains(NSWindowStyleMask::Titled) {
            continue;
        }
        let cur = win.frame();
        // Keep top-left anchored so resizing feels natural on macOS
        let new_y = (cur.origin.y + cur.size.height - height).max(40.0);
        let rect = NSRect::new(NSPoint::new(cur.origin.x, new_y), NSSize::new(width, height));
        win.setLevel(level);
        win.setFrame_display_animate(rect, true, false);
    }
}

#[cfg(not(target_os = "macos"))]
pub fn resize_window_to(_width: f64, _height: f64, _floating: bool) {}

/// Return the frontmost macOS application name natively via `NSWorkspace` (<0.5ms, zero subprocess).
#[cfg(target_os = "macos")]
pub fn frontmost_app_name() -> Option<String> {
    use objc2_app_kit::NSWorkspace;

    let ws = NSWorkspace::sharedWorkspace();
    let app = ws.frontmostApplication()?;
    let name = app.localizedName()?.to_string();
    if name.trim().is_empty() {
        None
    } else {
        Some(name)
    }
}

#[cfg(not(target_os = "macos"))]
pub fn frontmost_app_name() -> Option<String> {
    None
}

static LAST_TARGET_APP_PID: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

/// Remember the frontmost non-Helio application PID so "替换原文" can reliably re-activate it
/// before pasting the translated text back into the exact input box.
#[cfg(target_os = "macos")]
pub fn record_frontmost_target_app() {
    use objc2_app_kit::NSWorkspace;
    let my_pid = std::process::id() as i32;
    if let Some(app) = NSWorkspace::sharedWorkspace().frontmostApplication() {
        let pid = app.processIdentifier();
        if pid > 0 && pid != my_pid {
            LAST_TARGET_APP_PID.store(pid, Ordering::Relaxed);
        }
    }
}

#[cfg(not(target_os = "macos"))]
pub fn record_frontmost_target_app() {}

#[cfg(target_os = "macos")]
fn activate_target_app_by_pid(pid: i32) {
    use objc2_app_kit::{NSApplicationActivationOptions, NSRunningApplication};
    if pid <= 0 {
        return;
    }
    if let Some(app) = NSRunningApplication::runningApplicationWithProcessIdentifier(pid) {
        #[allow(deprecated)]
        let _ = app.activateWithOptions(NSApplicationActivationOptions::ActivateIgnoringOtherApps);
    }
}

/// Synthesize a fast native `⌘V` keystroke via CoreGraphics `CGEventPost` (<2ms, needs only Accessibility).
#[cfg(target_os = "macos")]
fn post_cmd_v_cgevent() {
    use std::ffi::c_void;
    const K_VK_ANSI_V: u16 = 9;
    const K_CG_EVENT_FLAG_MASK_COMMAND: u64 = 0x0010_0000;
    const K_CG_HID_EVENT_TAP: u32 = 0;

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGEventCreateKeyboardEvent(
            source: *const c_void,
            virtual_key: u16,
            key_down: bool,
        ) -> *mut c_void;
        fn CGEventSetFlags(event: *mut c_void, flags: u64);
        fn CGEventPost(tap: u32, event: *mut c_void);
    }
    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFRelease(cf: *const c_void);
    }

    unsafe {
        let down = CGEventCreateKeyboardEvent(std::ptr::null(), K_VK_ANSI_V, true);
        if !down.is_null() {
            CGEventSetFlags(down, K_CG_EVENT_FLAG_MASK_COMMAND);
            CGEventPost(K_CG_HID_EVENT_TAP, down);
            CFRelease(down);
        }
        thread::sleep(Duration::from_millis(8));
        let up = CGEventCreateKeyboardEvent(std::ptr::null(), K_VK_ANSI_V, false);
        if !up.is_null() {
            CGEventSetFlags(up, K_CG_EVENT_FLAG_MASK_COMMAND);
            CGEventPost(K_CG_HID_EVENT_TAP, up);
            CFRelease(up);
        }
    }
}

#[cfg(target_os = "macos")]
fn set_transient_pasteboard_text(text: &str) {
    use objc2_app_kit::NSPasteboard;
    use objc2_foundation::{NSData, NSString};

    let pb = NSPasteboard::generalPasteboard();
    pb.clearContents();
    let str_ty = NSString::from_str("public.utf8-plain-text");
    let str_val = NSString::from_str(text);
    let _ = pb.setString_forType(&str_val, &str_ty);
    // Standard macOS pasteboard markers honored by Kitty Tools, Raycast, Paste, Maccy & Alfred
    // so temporary paste operations NEVER pollute the user's clipboard history!
    let empty = NSData::new();
    let _ = pb.setData_forType(Some(&empty), &NSString::from_str("org.nspasteboard.TransientType"));
    let _ = pb.setData_forType(
        Some(&empty),
        &NSString::from_str("org.nspasteboard.AutoGeneratedType"),
    );
}

/// Replace the selected text in the previously active macOS app with `text`:
/// snapshots the user's clipboard, writes `text` with TransientType markers, hides Helio,
/// explicitly re-activates the target app, sends native CoreGraphics `⌘V`, and restores the clipboard.
pub fn replace_selection_with_text(text: &str) {
    let cleaned = text.trim().to_string();
    if cleaned.is_empty() {
        return;
    }

    #[cfg(target_os = "macos")]
    {
        let target_pid = LAST_TARGET_APP_PID.load(Ordering::Relaxed);
        let pb_snap = snapshot_pasteboard();
        set_transient_pasteboard_text(&cleaned);
        let count_after_write = pasteboard_change_count();
        hide_windows_to_background();

        thread::spawn(move || {
            activate_target_app_by_pid(target_pid);
            thread::sleep(Duration::from_millis(100));
            post_cmd_v_cgevent();
            // Restore original clipboard after target app has consumed the paste event
            thread::sleep(Duration::from_millis(260));
            restore_pasteboard(&pb_snap, count_after_write);
        });
    }

    #[cfg(not(target_os = "macos"))]
    {
        if let Ok(mut cb) = arboard::Clipboard::new() {
            let _ = cb.set_text(&cleaned);
        }
        hide_windows_to_background();
    }
}

/// Silently paste `text` directly into the currently focused target app (used by `⌥R` direct
/// translate-and-replace without ever popping up Helio's window), preserving & restoring clipboard.
pub fn paste_text_into_active_app(text: &str) {
    let cleaned = text.trim().to_string();
    if cleaned.is_empty() {
        return;
    }

    #[cfg(target_os = "macos")]
    {
        let target_pid = LAST_TARGET_APP_PID.load(Ordering::Relaxed);
        thread::spawn(move || {
            let pb_snap = snapshot_pasteboard();
            set_transient_pasteboard_text(&cleaned);
            let count_after_write = pasteboard_change_count();
            // Ensure focus is on the target app where ⌥R was pressed (no-op if already frontmost)
            activate_target_app_by_pid(target_pid);
            thread::sleep(Duration::from_millis(45));
            post_cmd_v_cgevent();
            thread::sleep(Duration::from_millis(260));
            restore_pasteboard(&pb_snap, count_after_write);
        });
    }

    #[cfg(not(target_os = "macos"))]
    {
        if let Ok(mut cb) = arboard::Clipboard::new() {
            let _ = cb.set_text(&cleaned);
        }
    }
}

/// Check whether any Helio window is currently visible on screen.
/// Check whether Helio's main titled window is currently visible (ignoring NSStatusBarWindow & badge NSPanel).
#[cfg(target_os = "macos")]
pub fn is_any_window_visible() -> bool {
    use objc2::MainThreadMarker;
    use objc2_app_kit::{NSApplication, NSWindowStyleMask};

    let Some(mtm) = MainThreadMarker::new() else {
        return true;
    };
    let app = NSApplication::sharedApplication(mtm);
    app.windows()
        .iter()
        .any(|w| w.styleMask().contains(NSWindowStyleMask::Titled) && w.isVisible())
}

#[cfg(not(target_os = "macos"))]
pub fn is_any_window_visible() -> bool {
    true
}

/// Real-time macOS Accessibility permission check (`AXIsProcessTrusted`).
#[cfg(target_os = "macos")]
pub fn is_accessibility_granted() -> bool {
    #[link(name = "ApplicationServices", kind = "framework")]
    unsafe extern "C" {
        fn AXIsProcessTrusted() -> bool;
    }
    unsafe { AXIsProcessTrusted() }
}

/// Ask macOS to show its native Accessibility authorization prompt (also registers the current binary).
#[cfg(target_os = "macos")]
pub fn prompt_accessibility_permission() -> bool {
    use std::ffi::c_void;
    #[link(name = "ApplicationServices", kind = "framework")]
    unsafe extern "C" {
        static kAXTrustedCheckOptionPrompt: *const c_void;
        fn AXIsProcessTrustedWithOptions(options: *const c_void) -> bool;
    }
    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        static kCFBooleanTrue: *const c_void;
        static kCFTypeDictionaryKeyCallBacks: c_void;
        static kCFTypeDictionaryValueCallBacks: c_void;
        fn CFDictionaryCreate(
            allocator: *const c_void,
            keys: *const *const c_void,
            values: *const *const c_void,
            num_values: isize,
            key_callbacks: *const c_void,
            value_callbacks: *const c_void,
        ) -> *const c_void;
        fn CFRelease(cf: *const c_void);
    }
    unsafe {
        let keys = [kAXTrustedCheckOptionPrompt];
        let values = [kCFBooleanTrue];
        let dict = CFDictionaryCreate(
            std::ptr::null(),
            keys.as_ptr(),
            values.as_ptr(),
            1,
            &kCFTypeDictionaryKeyCallBacks,
            &kCFTypeDictionaryValueCallBacks,
        );
        let trusted = AXIsProcessTrustedWithOptions(dict);
        if !dict.is_null() {
            CFRelease(dict);
        }
        trusted
    }
}

#[cfg(not(target_os = "macos"))]
pub fn is_accessibility_granted() -> bool {
    true
}

#[cfg(not(target_os = "macos"))]
pub fn prompt_accessibility_permission() -> bool {
    true
}

/// Real-time macOS Screen Recording check.
/// Note: `CGPreflightScreenCaptureAccess()` caches `false` for the process lifetime on macOS,
/// so after toggling Screen Recording ON in System Settings, restarting Helio is required.
#[cfg(target_os = "macos")]
pub fn is_screen_recording_granted() -> bool {
    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGPreflightScreenCaptureAccess() -> bool;
    }
    unsafe { CGPreflightScreenCaptureAccess() }
}

/// Relaunch the current Helio.app bundle cleanly so newly toggled macOS TCC permissions take effect.
pub fn relaunch_self() {
    if let Ok(exe) = std::env::current_exe() {
        // Walk up from `Helio.app/Contents/MacOS/helio` to `Helio.app` if running from a bundle.
        let bundle = exe
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.parent())
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("app"));

        if let Some(app_path) = bundle {
            let _ = Command::new("sh")
                .args([
                    "-c",
                    &format!("sleep 0.35 && open -n {:?}", app_path.to_string_lossy()),
                ])
                .spawn();
            std::process::exit(0);
        }
    }
}

#[cfg(not(target_os = "macos"))]
pub fn is_screen_recording_granted() -> bool {
    true
}

#[derive(Debug, Clone, Copy)]
pub enum PrivacyPane {
    Accessibility,
    ScreenCapture,
    Automation,
}

/// Jump directly to the exact macOS System Settings -> Privacy & Security pane.
pub fn open_privacy_settings(pane: PrivacyPane) {
    let url = match pane {
        PrivacyPane::Accessibility => {
            "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
        }
        PrivacyPane::ScreenCapture => {
            "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture"
        }
        PrivacyPane::Automation => {
            "x-apple.systempreferences:com.apple.preference.security?Privacy_Automation"
        }
    };
    let _ = Command::new("open").arg(url).spawn();
}

/// Trigger macOS native Screen Capture permission prompt if not yet granted.
#[cfg(target_os = "macos")]
pub fn request_screen_recording_prompt() {
    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGRequestScreenCaptureAccess() -> bool;
    }
    unsafe {
        let _ = CGRequestScreenCaptureAccess();
    }
}

#[cfg(not(target_os = "macos"))]
pub fn request_screen_recording_prompt() {}

/// Trigger macOS System Events Automation consent dialog on demand.
pub fn trigger_automation_prompt() {
    let _ = Command::new("osascript")
        .args(["-e", "tell application \"System Events\" to get name of first process"])
        .spawn();
}

/// Grab currently selected text in the frontmost macOS app by:
/// 1. Backing up clipboard text
/// 2. Sending Cmd+C via macOS System Events (requires Accessibility permission for cross-app grab)
/// 3. Reading the newly copied text
/// 4. Restoring the original clipboard
/// Synthesize a fast native `⌘C` keystroke via CoreGraphics `CGEventPost` (<2ms, no osascript).
#[cfg(target_os = "macos")]
fn post_cmd_c_cgevent() {
    use std::ffi::c_void;
    const K_VK_ANSI_C: u16 = 8;
    const K_CG_EVENT_FLAG_MASK_COMMAND: u64 = 0x0010_0000;
    const K_CG_HID_EVENT_TAP: u32 = 0;

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGEventCreateKeyboardEvent(
            source: *const c_void,
            virtual_key: u16,
            key_down: bool,
        ) -> *mut c_void;
        fn CGEventSetFlags(event: *mut c_void, flags: u64);
        fn CGEventPost(tap: u32, event: *mut c_void);
    }
    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFRelease(cf: *const c_void);
    }

    unsafe {
        let down = CGEventCreateKeyboardEvent(std::ptr::null(), K_VK_ANSI_C, true);
        if !down.is_null() {
            CGEventSetFlags(down, K_CG_EVENT_FLAG_MASK_COMMAND);
            CGEventPost(K_CG_HID_EVENT_TAP, down);
            CFRelease(down);
        }
        thread::sleep(Duration::from_millis(8));
        let up = CGEventCreateKeyboardEvent(std::ptr::null(), K_VK_ANSI_C, false);
        if !up.is_null() {
            CGEventSetFlags(up, K_CG_EVENT_FLAG_MASK_COMMAND);
            CGEventPost(K_CG_HID_EVENT_TAP, up);
            CFRelease(up);
        }
    }
}

/// Full macOS NSPasteboard snapshot (preserving PNG/TIFF images, RTF, HTML, text, and custom UTI types)
/// so synthetic `⌘C` selection grabs NEVER destroy a user's copied screenshot or rich clipboard data!
#[cfg(target_os = "macos")]
struct PasteboardSnapshot {
    entries: Vec<(String, Vec<u8>)>,
    complete: bool,
}

#[cfg(target_os = "macos")]
fn snapshot_pasteboard() -> PasteboardSnapshot {
    use objc2_app_kit::NSPasteboard;

    const MAX_ITEM_BYTES: usize = 256 * 1024 * 1024;
    const MAX_TOTAL_BYTES: usize = 512 * 1024 * 1024;

    let pb = NSPasteboard::generalPasteboard();
    let mut entries = Vec::new();
    let mut total_bytes: usize = 0;
    let mut complete = true;
    if let Some(types) = pb.types() {
        for ty in types.iter() {
            // Skip transient/lazy promise types; preserve all real concrete payloads (PNG/TIFF/text/RTF/etc.)
            let name = ty.to_string();
            if name.contains("Promise") || name.contains("Transient") {
                continue;
            }
            if let Some(data) = pb.dataForType(&ty) {
                let len = data.len();
                if len == 0 {
                    continue;
                }
                if len > MAX_ITEM_BYTES || total_bytes.saturating_add(len) > MAX_TOTAL_BYTES {
                    complete = false;
                    continue;
                }
                let bytes = data.to_vec();
                total_bytes = total_bytes.saturating_add(bytes.len());
                entries.push((name, bytes));
            }
        }
    }
    PasteboardSnapshot { entries, complete }
}

#[cfg(target_os = "macos")]
fn restore_pasteboard(snap: &PasteboardSnapshot, expected_change_count: isize) {
    use objc2_app_kit::NSPasteboard;
    use objc2_foundation::{NSData, NSString};

    if !snap.complete {
        return;
    }
    let pb = NSPasteboard::generalPasteboard();
    // Never overwrite if the user manually copied something new in the meantime.
    if pb.changeCount() != expected_change_count {
        return;
    }
    pb.clearContents();
    for (ty_name, bytes) in &snap.entries {
        let ty = NSString::from_str(ty_name);
        let data = NSData::with_bytes(bytes);
        let _ = pb.setData_forType(Some(&data), &ty);
    }
    // Mark restoration itself as transient/auto-generated so clipboard managers never record a duplicate!
    let empty = NSData::new();
    let _ = pb.setData_forType(Some(&empty), &NSString::from_str("org.nspasteboard.TransientType"));
    let _ = pb.setData_forType(
        Some(&empty),
        &NSString::from_str("org.nspasteboard.AutoGeneratedType"),
    );
}

#[cfg(target_os = "macos")]
fn pasteboard_change_count() -> isize {
    objc2_app_kit::NSPasteboard::generalPasteboard().changeCount()
}

pub fn grab_selected_text() -> Option<String> {
    // Remember which app the user is currently in so "替换原文" can reliably return focus & paste!
    record_frontmost_target_app();

    // 1. Primary zero-clipboard path (<1ms): read selection natively via macOS Accessibility API!
    if let Some(ax_text) = crate::selection_badge::read_ax_selected_text_quick() {
        return Some(ax_text);
    }

    // 2. macOS non-destructive Cmd+C fallback:
    // Observe NSPasteboard.changeCount() directly WITHOUT overwriting the clipboard with a sentinel!
    // When there is NO selection, changeCount stays untouched and the user's clipboard (even 100MB+
    // PNG/TIFF images or promise items) is NEVER mutated at all.
    #[cfg(target_os = "macos")]
    {
        let before_count = pasteboard_change_count();
        let pb_snap = snapshot_pasteboard();
        // If clipboard holds an oversized (>256 MiB / >512 MiB total) payload that we could not
        // safely snapshot in full, NEVER risk overwriting it with synthetic Cmd+C!
        if !pb_snap.complete {
            return None;
        }

        // Primary synthetic copy: instant native CoreGraphics Cmd+C (<2ms).
        post_cmd_c_cgevent();

        let mut changed = false;
        for _ in 0..8 {
            thread::sleep(Duration::from_millis(20));
            if pasteboard_change_count() != before_count {
                changed = true;
                break;
            }
        }

        // Secondary fallback: AppleScript System Events if CGEvent was blocked.
        if !changed {
            let _ = Command::new("osascript")
                .args([
                    "-e",
                    "tell application \"System Events\" to keystroke \"c\" using command down",
                ])
                .output();
            for _ in 0..6 {
                thread::sleep(Duration::from_millis(25));
                if pasteboard_change_count() != before_count {
                    changed = true;
                    break;
                }
            }
        }

        // Nothing was copied (empty selection): leave the pasteboard 100% untouched!
        if !changed {
            return None;
        }

        let count_after_copy = pasteboard_change_count();
        let grabbed = read_clipboard_text();
        restore_pasteboard(&pb_snap, count_after_copy);
        return grabbed;
    }

    #[cfg(not(target_os = "macos"))]
    {
        let mut clipboard = arboard::Clipboard::new().ok()?;
        let previous = clipboard.get_text().ok();

        let sentinel = format!(
            "__helio_grab_{}__",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        let _ = clipboard.set_text(&sentinel);

        let mut grabbed = None;
        for _ in 0..6 {
            thread::sleep(Duration::from_millis(25));
            if let Ok(cur) = clipboard.get_text() {
                if cur != sentinel && !cur.trim().is_empty() {
                    grabbed = Some(cur);
                    break;
                }
            }
        }

        if let Some(prev) = previous {
            let _ = clipboard.set_text(prev);
        }
        grabbed
    }
}

/// Read current clipboard text directly (fallback if Accessibility permission isn't granted yet).
pub fn read_clipboard_text() -> Option<String> {
    let mut clipboard = arboard::Clipboard::new().ok()?;
    let text = clipboard.get_text().ok()?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

#[derive(Debug)]
pub enum ClipboardContent {
    Text(String),
    ImagePng(Vec<u8>),
}

/// Smartly read either an image (PNG/TIFF screenshot) or plain text from the system clipboard:
/// - Real PNG images (or image-only TIFF without text) -> `ImagePng` (for instant OCR)
/// - Rich/plain text -> `Text` (avoids misclassifying Word/RTF text that carries a TIFF preview)
pub fn read_clipboard_smart() -> Option<ClipboardContent> {
    #[cfg(target_os = "macos")]
    {
        use objc2_app_kit::NSPasteboard;
        let pb = NSPasteboard::generalPasteboard();
        let mut has_png = false;
        let mut has_tiff = false;
        let mut has_text = false;
        if let Some(types) = pb.types() {
            for ty in types.iter() {
                let s = ty.to_string();
                if s == "public.png" {
                    has_png = true;
                } else if s == "public.tiff" {
                    has_tiff = true;
                } else if s == "public.utf8-plain-text" || s == "NSStringPboardType" {
                    has_text = true;
                }
            }
        }
        if has_png || (has_tiff && !has_text) {
            if let Ok(png) = read_clipboard_png() {
                return Some(ClipboardContent::ImagePng(png));
            }
        }
        if let Some(txt) = read_clipboard_text() {
            return Some(ClipboardContent::Text(txt));
        }
        if let Ok(png) = read_clipboard_png() {
            return Some(ClipboardContent::ImagePng(png));
        }
        None
    }

    #[cfg(not(target_os = "macos"))]
    {
        if let Ok(png) = read_clipboard_png() {
            return Some(ClipboardContent::ImagePng(png));
        }
        read_clipboard_text().map(ClipboardContent::Text)
    }
}

/// Read an image currently stored on the system clipboard and encode it to PNG bytes for Vision OCR.
pub fn read_clipboard_png() -> Result<Vec<u8>, String> {
    let mut clipboard =
        arboard::Clipboard::new().map_err(|e| format!("无法访问剪贴板: {e}"))?;
    let img = clipboard
        .get_image()
        .map_err(|_| "剪贴板中暂无图片（可先用 ⌃⌘⇧4 截图到剪贴板）".to_string())?;
    let mut png_bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut png_bytes, img.width as u32, img.height as u32);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder
            .write_header()
            .map_err(|e| format!("PNG 编码头失败: {e}"))?;
        writer
            .write_image_data(&img.bytes)
            .map_err(|e| format!("PNG 编码像素失败: {e}"))?;
    }
    Ok(png_bytes)
}

/// Speak text using macOS built-in offline TTS (`/usr/bin/say`) with configurable speech rate (WPM).
/// Discover installed macOS offline `say` voices once and map each 2-letter language code
/// (`zh`, `en`, `ja`, `ko`, `fr`, `de`) to the best available system voice name.
fn installed_say_voices() -> &'static std::collections::HashMap<String, String> {
    static VOICES: OnceLock<std::collections::HashMap<String, String>> = OnceLock::new();
    VOICES.get_or_init(|| {
        let mut map = std::collections::HashMap::new();
        let preferred = [
            ("zh", "Tingting"),
            ("en", "Samantha"),
            ("ja", "Kyoko"),
            ("ko", "Yuna"),
            ("fr", "Thomas"),
            ("de", "Anna"),
        ];
        let Ok(out) = Command::new("say").args(["-v", "?"]).output() else {
            return map;
        };
        if !out.status.success() {
            return map;
        }
        let text = String::from_utf8_lossy(&out.stdout);
        for line in text.lines() {
            let left = line.split('#').next().unwrap_or("").trim();
            if left.is_empty() {
                continue;
            }
            let Some((raw_name, raw_locale)) = left.rsplit_once(char::is_whitespace) else {
                continue;
            };
            let voice = raw_name.trim();
            let locale = raw_locale.trim();
            if voice.is_empty() || locale.len() < 2 {
                continue;
            }
            let lang_prefix = locale
                .split(['_', '-'])
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();
            if !matches!(lang_prefix.as_str(), "zh" | "en" | "ja" | "ko" | "fr" | "de") {
                continue;
            }
            let is_preferred = preferred
                .iter()
                .any(|&(k, p)| k == lang_prefix && voice.eq_ignore_ascii_case(p));
            if is_preferred || !map.contains_key(&lang_prefix) {
                map.insert(lang_prefix, voice.to_string());
            }
        }
        map
    })
}

/// Return the installed macOS offline voice for `lang_key` (`zh`/`en`/`ja`/`ko`/`fr`/`de`), or `None`
/// if this Mac does not have an offline voice installed for that language.
pub fn offline_voice_for_lang(lang_key: &str) -> Option<&'static str> {
    installed_say_voices().get(lang_key).map(String::as_str)
}

/// Speak using macOS offline `/usr/bin/say` for the exact language `lang_key`.
/// Returns `Err` if no offline voice for `lang_key` is installed on this Mac.
pub fn speak_offline_for_lang(text: &str, rate_wpm: u32, lang_key: &str) -> Result<(), String> {
    static SAY_CHILD: OnceLock<Mutex<Option<Child>>> = OnceLock::new();
    let cleaned = text.trim();
    if cleaned.is_empty() {
        return Ok(());
    }

    let Some(voice) = offline_voice_for_lang(lang_key) else {
        return Err(String::from("本机未安装该语种的离线语音包"));
    };

    let lock = SAY_CHILD.get_or_init(|| Mutex::new(None));
    if let Ok(mut slot) = lock.lock() {
        if let Some(mut prev) = slot.take() {
            let _ = prev.kill();
            let _ = prev.try_wait();
        }
    }

    let rate = rate_wpm.clamp(120, 300).to_string();
    let child = Command::new("say")
        .args(["-v", voice, "-r", &rate, cleaned])
        .spawn()
        .map_err(|e| format!("无法启动系统离线语音：{e}"))?;
    if let Ok(mut slot) = lock.lock() {
        *slot = Some(child);
    }
    Ok(())
}

/// Tracks only Helio's own child process so rapid clicks cancel cleanly with zero UI-thread stall.
#[allow(dead_code)]
pub fn speak_offline_with_rate(text: &str, rate_wpm: u32) {
    let cleaned = text.trim();
    let lang_key = if cleaned
        .chars()
        .any(|c| (0x3040..=0x30FF).contains(&(c as u32)))
    {
        "ja"
    } else if cleaned
        .chars()
        .any(|c| (0xAC00..=0xD7AF).contains(&(c as u32)))
    {
        "ko"
    } else if cleaned
        .chars()
        .any(|c| (0x4E00..=0x9FFF).contains(&(c as u32)))
    {
        "zh"
    } else {
        "en"
    };
    let _ = speak_offline_for_lang(cleaned, rate_wpm, lang_key);
}

#[derive(Debug)]
pub enum CaptureOutcome {
    Captured {
        png_bytes: Vec<u8>,
        fallback_notice: Option<String>,
    },
    CopiedOnly,
}

/// Interactive region screenshot: auto-hides Helio's own window, launches our Bob/Snipaste-style
/// native fullscreen overlay (`helio-vision capture`) when Screen Recording TCC is granted;
/// if Screen Recording isn't granted yet (e.g. right after an ad-hoc rebuild), immediately uses
/// Apple's privileged `screencapture -i -x` so real app windows & in-place OCR ALWAYS work!
pub fn capture_region_png() -> Result<CaptureOutcome, String> {
    struct CaptureBadgeSuppressGuard;
    impl Drop for CaptureBadgeSuppressGuard {
        fn drop(&mut self) {
            crate::selection_badge::set_capture_suppressed(false);
        }
    }
    crate::selection_badge::set_capture_suppressed(true);
    let _badge_guard = CaptureBadgeSuppressGuard;

    hide_windows_for_capture_async();
    // Wait briefly so macOS WindowServer removes Helio's own window before capture.
    thread::sleep(Duration::from_millis(140));

    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let path = std::env::temp_dir().join(format!("helio_shot_{ts}.png"));

    let has_screen_perm = is_screen_recording_granted();
    if has_screen_perm {
        if let Some(helper) = find_vision_helper() {
            if let Ok(status) = Command::new(&helper).arg("capture").arg(&path).status() {
                match status.code() {
                    Some(0) if path.exists() => {
                        let bytes =
                            std::fs::read(&path).map_err(|e| format!("读取截图失败: {e}"))?;
                        let _ = std::fs::remove_file(&path);
                        if bytes.is_empty() {
                            restore_windows_after_capture_cancel_async();
                            return Err("未捕获到截图内容".to_string());
                        }
                        CAPTURE_HIDDEN_WAS_VISIBLE
                            .store(false, std::sync::atomic::Ordering::SeqCst);
                        return Ok(CaptureOutcome::Captured {
                            png_bytes: bytes,
                            fallback_notice: None,
                        });
                    }
                    Some(2) => {
                        let _ = std::fs::remove_file(&path);
                        restore_windows_after_capture_cancel_async();
                        return Ok(CaptureOutcome::CopiedOnly);
                    }
                    Some(1) => {
                        let _ = std::fs::remove_file(&path);
                        restore_windows_after_capture_cancel_async();
                        return Err("已取消截图".to_string());
                    }
                    _ => {
                        // Code 3 or unexpected failure -> fall back seamlessly to macOS screencapture -i
                        let _ = std::fs::remove_file(&path);
                    }
                }
            }
        }
    }

    let status = Command::new("screencapture")
        .args(["-i", "-x"])
        .arg(&path)
        .status()
        .map_err(|e| {
            restore_windows_after_capture_cancel_async();
            format!("无法启动 macOS screencapture: {e}")
        })?;

    if !status.success() || !path.exists() {
        restore_windows_after_capture_cancel_async();
        return Err("已取消截图".to_string());
    }

    let bytes = std::fs::read(&path).map_err(|e| {
        restore_windows_after_capture_cancel_async();
        format!("读取截图失败: {e}")
    })?;
    let _ = std::fs::remove_file(&path);
    if bytes.is_empty() {
        restore_windows_after_capture_cancel_async();
        return Err("未捕获到截图内容".to_string());
    }
    CAPTURE_HIDDEN_WAS_VISIBLE.store(false, std::sync::atomic::Ordering::SeqCst);
    let fallback_notice = if !has_screen_perm {
        Some(String::from(
            "已用系统原生框选保证完整抓图（到「设置 → 快捷键与权限」勾选屏幕录制并重启即可开启 4× 放大镜遮罩）",
        ))
    } else {
        None
    };
    Ok(CaptureOutcome::Captured {
        png_bytes: bytes,
        fallback_notice,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrBlock {
    pub text: String,
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenderBlock {
    pub translated: String,
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

fn find_vision_helper() -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("helio-vision");
            if sibling.is_file() {
                return Some(sibling);
            }
        }
    }
    let dev_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("assets")
        .join("helio-vision");
    if dev_path.is_file() {
        return Some(dev_path);
    }
    None
}

struct VisionDaemon {
    child: Child,
    stdin: std::process::ChildStdin,
    stdout: std::io::BufReader<std::process::ChildStdout>,
}

impl VisionDaemon {
    fn spawn(helper: &PathBuf) -> Result<Self, String> {
        use std::process::Stdio;
        let mut child = Command::new(helper)
            .arg("daemon")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("启动 helio-vision 守护进程失败: {e}"))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "无法打开 helio-vision stdin".to_string())?;
        let stdout = std::io::BufReader::new(
            child
                .stdout
                .take()
                .ok_or_else(|| "无法打开 helio-vision stdout".to_string())?,
        );
        Ok(Self {
            child,
            stdin,
            stdout,
        })
    }

    fn request(&mut self, req_json: &str) -> Result<String, String> {
        use std::io::{BufRead, Write};
        writeln!(self.stdin, "{req_json}").map_err(|e| format!("写入守护进程失败: {e}"))?;
        self.stdin
            .flush()
            .map_err(|e| format!("刷新守护进程失败: {e}"))?;
        let mut line = String::new();
        let n = self
            .stdout
            .read_line(&mut line)
            .map_err(|e| format!("读取守护进程响应失败: {e}"))?;
        if n == 0 {
            return Err("helio-vision 守护进程意外退出".to_string());
        }
        Ok(line)
    }
}

impl Drop for VisionDaemon {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

const VISION_DAEMON_IDLE_TTL_MS: u64 = 180_000; // 3 minutes idle auto-reap

fn vision_daemon_slot() -> &'static Mutex<Option<VisionDaemon>> {
    static DAEMON: OnceLock<Mutex<Option<VisionDaemon>>> = OnceLock::new();
    DAEMON.get_or_init(|| Mutex::new(None))
}

static VISION_DAEMON_LAST_USED_MS: AtomicU64 = AtomicU64::new(0);
static VISION_DAEMON_GEN: AtomicU64 = AtomicU64::new(0);

fn spawn_vision_idle_reaper(expected_gen: u64) {
    thread::spawn(move || loop {
        thread::sleep(Duration::from_secs(15));
        if VISION_DAEMON_GEN.load(Ordering::Relaxed) != expected_gen {
            return;
        }
        let last = VISION_DAEMON_LAST_USED_MS.load(Ordering::Relaxed);
        if now_epoch_ms().saturating_sub(last) < VISION_DAEMON_IDLE_TTL_MS {
            continue;
        }
        // Only reap when idle (try_lock avoids interfering with an in-flight OCR/render call).
        if let Ok(mut guard) = vision_daemon_slot().try_lock() {
            let recheck_last = VISION_DAEMON_LAST_USED_MS.load(Ordering::Relaxed);
            if VISION_DAEMON_GEN.load(Ordering::Relaxed) == expected_gen
                && now_epoch_ms().saturating_sub(recheck_last) >= VISION_DAEMON_IDLE_TTL_MS
            {
                *guard = None; // Drop closes stdin & reaps helio-vision daemon cleanly
                return;
            }
            if guard.is_none() {
                return;
            }
        }
    });
}

fn vision_daemon_request(req_json: &str) -> Result<String, String> {
    let helper = find_vision_helper().ok_or_else(|| "未找到 helio-vision 辅助组件".to_string())?;
    let lock = vision_daemon_slot();
    let mut guard = lock.lock().map_err(|_| "守护进程锁异常".to_string())?;
    VISION_DAEMON_LAST_USED_MS.store(now_epoch_ms(), Ordering::Relaxed);

    for attempt in 0..2 {
        if guard.is_none() {
            *guard = Some(VisionDaemon::spawn(&helper)?);
            let daemon_gen = VISION_DAEMON_GEN.fetch_add(1, Ordering::SeqCst) + 1;
            VISION_DAEMON_LAST_USED_MS.store(now_epoch_ms(), Ordering::Relaxed);
            spawn_vision_idle_reaper(daemon_gen);
        }
        if let Some(d) = guard.as_mut() {
            match d.request(req_json) {
                Ok(resp) => {
                    VISION_DAEMON_LAST_USED_MS.store(now_epoch_ms(), Ordering::Relaxed);
                    return Ok(resp);
                }
                Err(e) => {
                    *guard = None;
                    if attempt == 1 {
                        return Err(e);
                    }
                }
            }
        }
    }
    Err("helio-vision 守护进程请求失败".to_string())
}

#[derive(Deserialize)]
struct VisionDaemonReply {
    ok: bool,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    blocks: Option<Vec<OcrBlock>>,
}

#[derive(Debug)]
pub enum LiveTextOutcome {
    Transcript(String),
    FallbackBlocks(Vec<OcrBlock>),
}

#[derive(Deserialize)]
struct LiveTextHelperReply {
    ok: bool,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    blocks: Option<Vec<OcrBlock>>,
    #[serde(default)]
    error: Option<String>,
}

/// Ultra-fast macOS Live Text (`VisionKit.ImageAnalyzer`, runs inside macOS `mediaanalysisd` with
/// ~250ms cold latency and 0 MB persistent RAM!) with automatic Apple Vision fallback.
pub fn run_live_text_ocr(png_bytes: &[u8]) -> Result<LiveTextOutcome, String> {
    let helper = find_vision_helper().ok_or_else(|| "未找到原生 helio-vision 助手".to_string())?;
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let img_path = std::env::temp_dir().join(format!("helio_lt_{ts}.png"));
    std::fs::write(&img_path, png_bytes).map_err(|e| format!("写入临时截图失败: {e}"))?;

    let output = Command::new(&helper).arg("livetext").arg(&img_path).output();
    let _ = std::fs::remove_file(&img_path);

    let output = output.map_err(|e| format!("调用原生实况文本助手失败: {e}"))?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let json_line = stdout
        .lines()
        .rev()
        .find(|l| l.trim().starts_with('{'))
        .unwrap_or("");
    if let Ok(reply) = serde_json::from_str::<LiveTextHelperReply>(json_line) {
        if reply.ok {
            if let Some(txt) = reply.text.filter(|t| !t.trim().is_empty()) {
                return Ok(LiveTextOutcome::Transcript(txt));
            }
            if let Some(blocks) = reply.blocks {
                return Ok(LiveTextOutcome::FallbackBlocks(blocks));
            }
        }
        return Err(reply.error.unwrap_or_else(|| "实况文本未识别到文字".to_string()));
    }

    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
    Err(if stderr.is_empty() {
        "实况文本识别失败".to_string()
    } else {
        stderr
    })
}

/// Run macOS Apple Vision OCR (`VNRecognizeTextRequest`) via the persistent warm `helio-vision daemon`
/// (~200ms warm vs 14s cold one-shot!).
#[allow(dead_code)]
pub fn run_vision_ocr(png_bytes: &[u8]) -> Result<Vec<OcrBlock>, String> {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let img_path = std::env::temp_dir().join(format!("helio_ocr_{ts}.png"));
    std::fs::write(&img_path, png_bytes).map_err(|e| format!("写入临时截图失败: {e}"))?;

    let req = serde_json::json!({
        "cmd": "ocr",
        "image": img_path.to_string_lossy(),
    })
    .to_string();
    let res = vision_daemon_request(&req);
    let _ = std::fs::remove_file(&img_path);

    let line = res?;
    let reply: VisionDaemonReply =
        serde_json::from_str(line.trim()).map_err(|e| format!("解析 OCR 响应失败: {e}"))?;
    if !reply.ok {
        return Err(reply.error.unwrap_or_else(|| "Vision OCR 出错".to_string()));
    }
    Ok(reply.blocks.unwrap_or_default())
}

/// Render translated target text directly over the original screenshot text boxes via the warm daemon.
#[allow(dead_code)]
pub fn render_in_place_overlay(
    orig_png: &[u8],
    blocks: &[RenderBlock],
) -> Result<Vec<u8>, String> {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = std::env::temp_dir();
    let img_path = tmp.join(format!("helio_in_{ts}.png"));
    let out_path = tmp.join(format!("helio_out_{ts}.png"));

    std::fs::write(&img_path, orig_png).map_err(|e| format!("写入原图失败: {e}"))?;
    let req = serde_json::json!({
        "cmd": "render",
        "image": img_path.to_string_lossy(),
        "out": out_path.to_string_lossy(),
        "blocks": blocks,
    })
    .to_string();

    let res = vision_daemon_request(&req);
    let _ = std::fs::remove_file(&img_path);

    let line = match res {
        Ok(l) => l,
        Err(e) => {
            let _ = std::fs::remove_file(&out_path);
            return Err(e);
        }
    };
    let reply: VisionDaemonReply = serde_json::from_str(line.trim()).map_err(|e| {
        let _ = std::fs::remove_file(&out_path);
        format!("解析渲染响应失败: {e}")
    })?;
    if !reply.ok || !out_path.exists() {
        let _ = std::fs::remove_file(&out_path);
        return Err(reply.error.unwrap_or_else(|| "图片渲染失败".to_string()));
    }

    let rendered = std::fs::read(&out_path).map_err(|e| format!("读取渲染结果失败: {e}"))?;
    let _ = std::fs::remove_file(&out_path);
    Ok(rendered)
}

/// Save PNG bytes to the user's Desktop as `Helio-Shot-<timestamp>.png`.
#[allow(dead_code)]
pub fn save_png_to_desktop(png_bytes: &[u8]) -> Result<String, String> {
    let home = std::env::var_os("HOME").ok_or_else(|| "找不到用户主目录".to_string())?;
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let filename = format!("Helio-Translated-{ts}.png");
    let path = PathBuf::from(home).join("Desktop").join(&filename);
    std::fs::write(&path, png_bytes).map_err(|e| format!("保存图片失败: {e}"))?;
    Ok(filename)
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct PdfPageText {
    pub page: usize,
    pub text: String,
}

/// Extract text layer from a PDF file page-by-page using macOS native `PDFKit` via `helio-vision pdf`.
pub fn extract_pdf_pages(path: &std::path::Path) -> Result<Vec<PdfPageText>, String> {
    let helper = find_vision_helper().ok_or_else(|| "未找到原生 helio-vision 助手".to_string())?;
    let output = Command::new(&helper)
        .arg("pdf")
        .arg(path)
        .output()
        .map_err(|e| format!("调用原生 PDFKit 失败: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(if stderr.is_empty() {
            "读取 PDF 失败".to_string()
        } else {
            stderr
        });
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str::<Vec<PdfPageText>>(stdout.trim())
        .map_err(|e| format!("解析 PDF 文本输出失败: {e}"))
}

pub fn reveal_in_finder(path: &std::path::Path) {
    #[cfg(target_os = "macos")]
    {
        let _ = Command::new("open").arg("-R").arg(path).spawn();
    }
    #[cfg(not(target_os = "macos"))]
    {
        if let Some(parent) = path.parent() {
            let _ = Command::new("xdg-open").arg(parent).spawn();
        }
    }
}

pub fn open_url(url: &str) {
    #[cfg(target_os = "macos")]
    {
        let _ = Command::new("open").arg(url).spawn();
    }
    #[cfg(target_os = "windows")]
    {
        let _ = Command::new("cmd").args(["/C", "start", "", url]).spawn();
    }
    #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
    {
        let _ = Command::new("xdg-open").arg(url).spawn();
    }
}
