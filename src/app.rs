use std::sync::{Arc, Mutex};

use cpui::{
    App, Appearance, Bitmap, CursorIcon, IconName, Key, Rect, Response, Shortcut, Theme, Ui, Waker,
    Widget, Window,
};
use serde::{Deserialize, Serialize};
use tokio::runtime::Runtime;
use tokio::task::JoinHandle;

use crate::config::{AppConfig, OcrProvider, TranslateProvider, TtsProvider};
use crate::history::HistoryStore;
use crate::macos;
use crate::ocr;
use crate::selection_badge;
use crate::theme::{Density, PaletteId, build_themes, glass_tokens, pos_badge_colors};
use crate::translate::{
    ClauseItem, DEFAULT_API_BASE, DictCard, GlossAnalysis, GlossItem, LangCode, ModelChoice,
    TranslateRequest, ZHIPU_API_BASE, ZHIPU_API_KEYS_URL, ZHIPU_DEFAULT_TEXT_MODEL,
    ZHIPU_DEFAULT_VISION_MODEL, ZHIPU_FREE_MODELS, detect_language, fetch_dict_card,
    fetch_word_gloss, is_single_word, smart_target_for, stream_translate, stream_translate_image,
    test_api_connection, translate_ocr_blocks,
};
use crate::tray::HelioTray;
use crate::tts;
use crate::vocab::VocabStore;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DisplayMode {
    /// 方案 3+4 融合主界面：晴空浮岛图标轨 + 轻杂志精读白纸
    Editorial,
    /// 极简悬浮模式：跟随鼠标光标弹出的轻量纯译悬浮窗
    Compact,
}

impl DisplayMode {
    pub const ALL: [(DisplayMode, &'static str); 2] = [
        (DisplayMode::Editorial, "晴空浮岛精读"),
        (DisplayMode::Compact, "极简悬浮气泡"),
    ];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RailPage {
    Translate,
    Screenshot,
    History,
    Vocab,
    Settings,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SettingsTab {
    Appearance,
    Engine,
    Permissions,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TranslateStyle {
    Natural,
    Technical,
    Concise,
}

impl TranslateStyle {
    const ALL: [(TranslateStyle, &'static str); 3] = [
        (TranslateStyle::Natural, "自然"),
        (TranslateStyle::Technical, "技术"),
        (TranslateStyle::Concise, "精简"),
    ];

    fn extra_instruction(self) -> &'static str {
        match self {
            TranslateStyle::Natural => "",
            TranslateStyle::Technical => "保持专业技术文档风格，专有名词与代码术语保持准确自然",
            TranslateStyle::Concise => "用最精炼简明的表达概括核心译文，去掉冗余修饰",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScreenshotViewMode {
    InPlace,
    Original,
    TextCompare,
}

/// Events pushed from Tokio background tasks, global hotkeys, or Menu Bar tray into the UI thread.
/// Text translation events and Screenshot OCR events are strictly separated so concurrent tasks
/// can NEVER overwrite each other's results, status, errors, or saved history.
pub enum AsyncEvent {
    HotkeyGrabbedText(String),
    TrayShowEditorial,
    TrayShowCompact,
    TrayOpenHistory,
    TrayOpenVocab,
    TrayOpenSettings,
    // --- Text / Selection Session Events ---
    TextStreamChunk { req_id: u64, delta: String },
    TextStreamFinished {
        req_id: u64,
        source_snapshot: String,
        target_label: String,
        final_text: String,
    },
    TextStreamError { req_id: u64, message: String },
    DictLoaded {
        req_id: u64,
        target_label: String,
        card: DictCard,
    },
    DictError { req_id: u64, message: String },
    GlossLoaded { req_id: u64, analysis: GlossAnalysis },
    GlossError { req_id: u64, message: String },
    // --- Screenshot OCR Session Events ---
    ScreenshotCaptured { capture_gen: u64, png_bytes: Vec<u8> },
    ScreenshotCancelled { capture_gen: u64, message: String },
    ScreenshotOrigPreviewReady {
        req_id: u64,
        preview: (Bitmap, f32, f32),
    },
    ScreenshotOcrBlocksReady {
        req_id: u64,
        blocks: Vec<macos::OcrBlock>,
    },
    ScreenshotStreamChunk { req_id: u64, delta: String },
    ScreenshotStreamFinished { req_id: u64, final_text: String },
    ScreenshotTextOnly {
        req_id: u64,
        full_text: String,
        notice: Option<String>,
    },
    ScreenshotRendered {
        req_id: u64,
        rendered_png: Vec<u8>,
        rendered_preview: Option<(Bitmap, f32, f32)>,
        full_text: String,
    },
    ScreenshotError { req_id: u64, message: String },
    // --- General ---
    ApiTestFinished(Result<u128, String>),
    ToastMessage(String),
}

/// Shared cross-thread inbox + CPUI waker handle.
#[derive(Default)]
pub struct SharedBridge {
    events: Mutex<Vec<AsyncEvent>>,
    waker: Mutex<Option<Waker>>,
}

impl SharedBridge {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn set_waker(&self, waker: Waker) {
        if let Ok(mut guard) = self.waker.lock() {
            *guard = Some(waker);
        }
    }

    pub fn push(&self, ev: AsyncEvent) {
        if let Ok(mut guard) = self.events.lock() {
            guard.push(ev);
        }
        if let Ok(guard) = self.waker.lock() {
            if let Some(w) = guard.as_ref() {
                w.wake();
            }
        }
    }

    pub fn drain(&self) -> Vec<AsyncEvent> {
        if let Ok(mut guard) = self.events.lock() {
            std::mem::take(&mut *guard)
        } else {
            Vec::new()
        }
    }
}

/// Decode a PNG and pre-resample it with a high-quality 2-pass area-averaging filter to exact
/// `@2x` Retina physical pixels `(disp_w * 2, disp_h * 2)`. Because `cpui-render`'s `rgba_scaled`
/// uses nearest-neighbor sampling, pre-matching exact physical pixels eliminates ALL staircase
/// jaggies on scaled screenshots while preserving the full-resolution PNG for desktop export!
fn make_retina_preview_bitmap(png_bytes: &[u8], max_w: f32, max_h: f32) -> Option<(Bitmap, f32, f32)> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(png_bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().ok()?;
    let mut raw = vec![0u8; reader.output_buffer_size()?];
    let info = reader.next_frame(&mut raw).ok()?;
    let src_w = info.width;
    let src_h = info.height;
    if src_w == 0 || src_h == 0 {
        return None;
    }

    let bytes = &raw[..info.buffer_size()];
    let rgba: Vec<u8> = match info.color_type {
        png::ColorType::Rgba => bytes.to_vec(),
        png::ColorType::Rgb => {
            let mut out = Vec::with_capacity((src_w * src_h * 4) as usize);
            for chunk in bytes.chunks_exact(3) {
                out.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
            }
            out
        }
        png::ColorType::GrayscaleAlpha => {
            let mut out = Vec::with_capacity((src_w * src_h * 4) as usize);
            for chunk in bytes.chunks_exact(2) {
                out.extend_from_slice(&[chunk[0], chunk[0], chunk[0], chunk[1]]);
            }
            out
        }
        png::ColorType::Grayscale => {
            let mut out = Vec::with_capacity((src_w * src_h * 4) as usize);
            for &g in bytes {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        _ => return Bitmap::from_png(png_bytes).ok().map(|b| (b, max_w, max_h)),
    };

    let fw = (src_w as f32) / 2.0;
    let fh = (src_h as f32) / 2.0;
    let scale = (max_w / fw).min(max_h / fh).min(1.0);
    let disp_w = (fw * scale).round().max(32.0) as u32;
    let disp_h = (fh * scale).round().max(24.0) as u32;
    let dst_w = (disp_w * 2).max(1);
    let dst_h = (disp_h * 2).max(1);

    let pixels = if dst_w == src_w && dst_h == src_h {
        rgba
    } else {
        resample_rgba_area(&rgba, src_w, src_h, dst_w, dst_h)
    };
    let bmp = Bitmap::from_rgba(dst_w, dst_h, pixels)?;
    Some((bmp, disp_w as f32, disp_h as f32))
}

/// Fast 2-pass separable exact fractional box/area-averaging resampler (horizontal -> vertical).
/// Produces crisp, alias-free downscaled text screenshots in ~2-4ms with zero extra dependencies.
fn resample_rgba_area(src: &[u8], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<u8> {
    let (sw, sh, dw, dh) = (sw as usize, sh as usize, dw as usize, dh as usize);
    let mut tmp = vec![0.0_f32; dw * sh * 4];
    let x_ratio = sw as f32 / dw as f32;

    // Pass 1: horizontal resample (sw -> dw)
    for y in 0..sh {
        let src_row = y * sw * 4;
        let tmp_row = y * dw * 4;
        for dx in 0..dw {
            let x0 = dx as f32 * x_ratio;
            let x1 = ((dx + 1) as f32 * x_ratio).min(sw as f32);
            let ix0 = (x0.floor() as usize).min(sw - 1);
            let ix1 = ((x1.ceil() as usize).max(ix0 + 1)).min(sw);
            let mut acc = [0.0_f32; 4];
            let mut w_sum = 0.0_f32;
            for sx in ix0..ix1 {
                let left = (sx as f32).max(x0);
                let right = ((sx + 1) as f32).min(x1);
                let w = (right - left).max(0.0);
                if w > 0.0 {
                    let i = src_row + sx * 4;
                    acc[0] += src[i] as f32 * w;
                    acc[1] += src[i + 1] as f32 * w;
                    acc[2] += src[i + 2] as f32 * w;
                    acc[3] += src[i + 3] as f32 * w;
                    w_sum += w;
                }
            }
            let inv = if w_sum > 0.0 { 1.0 / w_sum } else { 0.0 };
            let o = tmp_row + dx * 4;
            tmp[o] = acc[0] * inv;
            tmp[o + 1] = acc[1] * inv;
            tmp[o + 2] = acc[2] * inv;
            tmp[o + 3] = acc[3] * inv;
        }
    }

    // Pass 2: vertical resample (sh -> dh)
    let mut dst = vec![0u8; dw * dh * 4];
    let y_ratio = sh as f32 / dh as f32;
    for dy in 0..dh {
        let y0 = dy as f32 * y_ratio;
        let y1 = ((dy + 1) as f32 * y_ratio).min(sh as f32);
        let iy0 = (y0.floor() as usize).min(sh - 1);
        let iy1 = ((y1.ceil() as usize).max(iy0 + 1)).min(sh);
        let dst_row = dy * dw * 4;
        for dx in 0..dw {
            let mut acc = [0.0_f32; 4];
            let mut w_sum = 0.0_f32;
            for sy in iy0..iy1 {
                let top = (sy as f32).max(y0);
                let bot = ((sy + 1) as f32).min(y1);
                let w = (bot - top).max(0.0);
                if w > 0.0 {
                    let i = (sy * dw + dx) * 4;
                    acc[0] += tmp[i] * w;
                    acc[1] += tmp[i + 1] * w;
                    acc[2] += tmp[i + 2] * w;
                    acc[3] += tmp[i + 3] * w;
                    w_sum += w;
                }
            }
            let inv = if w_sum > 0.0 { 1.0 / w_sum } else { 0.0 };
            let o = dst_row + dx * 4;
            dst[o] = (acc[0] * inv).round().clamp(0.0, 255.0) as u8;
            dst[o + 1] = (acc[1] * inv).round().clamp(0.0, 255.0) as u8;
            dst[o + 2] = (acc[2] * inv).round().clamp(0.0, 255.0) as u8;
            dst[o + 3] = (acc[3] * inv).round().clamp(0.0, 255.0) as u8;
        }
    }
    dst
}

/// Circular theme swatch widget rendered via CPUI Canvas.
struct ThemeSwatch {
    palette: PaletteId,
    selected: bool,
}

impl Widget for ThemeSwatch {
    fn show(self, ui: &mut Ui<'_>) -> Response {
        let side = 26.0;
        let resp = ui.canvas(side, side).paint(|p| {
            let state = p.response();
            let inset = if state.hovered() { 2.5 } else { 4.0 };
            let d = side - inset * 2.0;
            p.rounded(
                Rect::new(inset, inset, d, d),
                d / 2.0,
                self.palette.swatch_color(),
            );
            if self.selected {
                let ring = p.theme().accent;
                p.circle((side / 2.0, side / 2.0), side / 2.0 - 1.2, 1.8, ring);
            }
        });
        if resp.hovered() {
            ui.set_cursor(CursorIcon::Pointer);
        }
        resp
    }
}

static GLOBAL_SHOT_CAPTURE_GEN: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(1);

/// Advance and return the global screenshot capture generation so `⌥S`, tray, button capture,
/// and image paste all share one monotonic order and stale capture callbacks can never overwrite newer images.
pub fn next_screenshot_capture_gen() -> u64 {
    GLOBAL_SHOT_CAPTURE_GEN.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1
}

fn current_screenshot_capture_gen() -> u64 {
    GLOBAL_SHOT_CAPTURE_GEN.load(std::sync::atomic::Ordering::SeqCst)
}

fn png_dimensions(png_bytes: &[u8]) -> Option<(u32, u32)> {
    // Fast O(1) PNG IHDR header read (signature 8B + len 4B + "IHDR" 4B + width 4B + height 4B)
    if png_bytes.len() < 24 || &png_bytes[0..8] != b"\x89PNG\r\n\x1a\n" || &png_bytes[12..16] != b"IHDR"
    {
        return None;
    }
    let w = u32::from_be_bytes([png_bytes[16], png_bytes[17], png_bytes[18], png_bytes[19]]);
    let h = u32::from_be_bytes([png_bytes[20], png_bytes[21], png_bytes[22], png_bytes[23]]);
    if w > 0 && h > 0 { Some((w, h)) } else { None }
}

/// Completely isolated Screenshot OCR & In-Place Overlay session state.
/// Holds its own target language, OCR blocks cache, original/rendered PNGs, text result,
/// status/error, generation counter, and async task handle — zero state sharing with TextSession.
struct ScreenshotSession {
    target_lang: LangCode,
    orig_png: Option<Vec<u8>>,
    orig_dims: Option<(u32, u32)>,
    orig_preview: Option<(Bitmap, f32, f32)>,
    rendered_preview: Option<(Bitmap, f32, f32)>,
    rendered_png: Option<Vec<u8>>,
    ocr_blocks: Vec<macos::OcrBlock>,
    view: ScreenshotViewMode,
    result: String,
    status: String,
    error_msg: Option<String>,
    streaming: bool,
    req_id: u64,
    last_activity: Option<std::time::Instant>,
    active_task: Option<JoinHandle<()>>,
}

impl ScreenshotSession {
    fn new() -> Self {
        Self {
            target_lang: LangCode::Zh,
            orig_png: None,
            orig_dims: None,
            orig_preview: None,
            rendered_preview: None,
            rendered_png: None,
            ocr_blocks: Vec::new(),
            view: ScreenshotViewMode::InPlace,
            result: String::new(),
            status: String::new(),
            error_msg: None,
            streaming: false,
            req_id: 0,
            last_activity: None,
            active_task: None,
        }
    }

    fn has_heavy_buffers(&self) -> bool {
        self.orig_png.is_some()
            || self.rendered_png.is_some()
            || self.orig_preview.is_some()
            || self.rendered_preview.is_some()
    }

    /// Free large Retina previews & PNG byte buffers to keep long-running RAM minimal.
    fn clear_image_buffers(&mut self) {
        self.orig_png = None;
        self.orig_dims = None;
        self.orig_preview = None;
        self.rendered_preview = None;
        self.rendered_png = None;
        self.ocr_blocks.clear();
        self.last_activity = None;
        macos::trim_idle_memory();
    }
}

pub struct HelioApp {
    rt: Arc<Runtime>,
    bridge: Arc<SharedBridge>,
    waker_bound: bool,
    titlebar_applied: bool,
    floating_applied: bool,
    tray: Option<HelioTray>,

    // Persistent config + Navigation & preferences (all inside ONE unified Arc floating sheet!)
    config: AppConfig,
    display_mode: DisplayMode,
    rail_page: RailPage,
    settings_tab: SettingsTab,
    palette: PaletteId,
    font_size: f64,
    density: Density,
    auto_dict_card: bool,
    hide_on_close: bool,
    api_base: String,
    api_key: String,
    api_dirty: bool,

    // Translation state
    source: String,
    source_lang: LangCode,
    target_lang: LangCode,
    model: ModelChoice,
    style: TranslateStyle,
    glossary: String,
    instruction: String,
    constraints_open: bool,

    result: String,
    status: String,
    error_msg: Option<String>,
    partial_interrupted: bool,
    streaming: bool,
    req_id: u64,
    active_task: Option<JoinHandle<()>>,
    active_gloss_task: Option<JoinHandle<()>>,

    // Word Dictionary Card
    dict_card: Option<DictCard>,
    dict_loading: bool,

    // In-Place Source Word-by-Word Hover/Sticky Gloss + Clause Breakdown State
    gloss_open: bool,
    gloss_loading: bool,
    gloss_error: Option<String>,
    gloss_items: Vec<GlossItem>,
    gloss_clauses: Vec<ClauseItem>,
    gloss_source_snapshot: String,
    gloss_hover_idx: Option<usize>,
    gloss_open_idx: Option<usize>,
    source_editing: bool,

    // Isolated Screenshot OCR & In-Place Text Replacement session
    shot: ScreenshotSession,

    // History, Vocabulary book & live permissions
    history: HistoryStore,
    history_query: String,
    vocab: VocabStore,
    vocab_query: String,
    custom_blacklist_input: String,
    api_testing: bool,
    app_icon: Option<Bitmap>,
    perm_accessibility: bool,
    perm_screen_recording: bool,
    pending_toast: Option<String>,
    pending_auto_copy: Option<String>,
    last_compact_height: f64,
}

impl HelioApp {
    pub fn new(rt: Arc<Runtime>, bridge: Arc<SharedBridge>) -> Self {
        let cfg = AppConfig::load();
        let auto_gloss = cfg.auto_gloss;
        Self {
            rt,
            bridge,
            waker_bound: false,
            titlebar_applied: false,
            floating_applied: false,
            tray: None,
            display_mode: cfg.display_mode,
            rail_page: RailPage::Translate,
            settings_tab: SettingsTab::Appearance,
            palette: cfg.palette,
            font_size: cfg.font_size.clamp(12.0, 16.0),
            density: cfg.density,
            auto_dict_card: cfg.auto_dict_card,
            hide_on_close: cfg.hide_on_close,
            api_base: if cfg.api_base.trim().is_empty() {
                DEFAULT_API_BASE.to_string()
            } else {
                cfg.api_base.clone()
            },
            api_key: cfg.api_key.clone(),
            api_dirty: false,
            model: cfg.model,
            style: cfg.style,
            config: cfg,
            source: String::new(),
            source_lang: LangCode::Auto,
            target_lang: LangCode::Zh,
            glossary: String::new(),
            instruction: String::new(),
            constraints_open: false,
            result: String::new(),
            status: String::new(),
            error_msg: None,
            partial_interrupted: false,
            streaming: false,
            req_id: 0,
            active_task: None,
            active_gloss_task: None,
            dict_card: None,
            dict_loading: false,
            gloss_open: auto_gloss,
            gloss_loading: false,
            gloss_error: None,
            gloss_items: Vec::new(),
            gloss_clauses: Vec::new(),
            gloss_source_snapshot: String::new(),
            gloss_hover_idx: None,
            gloss_open_idx: None,
            source_editing: false,
            shot: ScreenshotSession::new(),
            history: HistoryStore::load(),
            history_query: String::new(),
            vocab: VocabStore::load(),
            vocab_query: String::new(),
            custom_blacklist_input: String::new(),
            api_testing: false,
            app_icon: Bitmap::from_png(include_bytes!("../assets/icon_ui.png")).ok(),
            perm_accessibility: macos::is_accessibility_granted(),
            perm_screen_recording: macos::is_screen_recording_granted(),
            pending_toast: None,
            pending_auto_copy: None,
            last_compact_height: 188.0,
        }
    }

    pub fn current_themes(&self) -> (Theme, Theme) {
        build_themes(self.palette, self.font_size as f32, self.density)
    }

    pub fn current_appearance(&self) -> Appearance {
        self.palette.appearance()
    }

    fn save_config(&mut self) {
        self.config.palette = self.palette;
        self.config.font_size = self.font_size;
        self.config.density = self.density;
        self.config.display_mode = self.display_mode;
        self.config.model = self.model;
        self.config.style = self.style;
        self.config.auto_dict_card = self.auto_dict_card;
        self.config.hide_on_close = self.hide_on_close;
        self.config.api_base = self.api_base.clone();
        self.config.api_key = self.api_key.clone();
        self.config.save();
    }

    fn desired_compact_height(&self) -> f64 {
        if self.dict_card.is_some() {
            return 336.0;
        }
        let text = self.result.trim();
        let mut lines: f64 = 1.0;
        if !text.is_empty() {
            lines = 0.0;
            for para in text.lines() {
                let mut units: f64 = 0.0;
                for ch in para.chars() {
                    units += if ch.is_ascii() { 0.50 } else { 1.0 };
                }
                lines += (units / 21.0).ceil().max(1.0);
            }
        }
        // Only add extra height for `逐词` when source wraps to multiple chip rows or clauses actually exist!
        let mut gloss_extra = 0.0;
        if self.gloss_open {
            if !self.gloss_items.is_empty() {
                let src_units: f64 = self
                    .source
                    .trim()
                    .chars()
                    .map(|c| if c.is_ascii() { 0.55 } else { 1.0 })
                    .sum();
                let chip_rows = (src_units / 18.0).ceil().max(1.0);
                gloss_extra += (chip_rows - 1.0) * 28.0;
            }
            if !self.gloss_clauses.is_empty() {
                gloss_extra += 34.0 + (self.gloss_clauses.len().min(3) as f64) * 56.0;
            }
        }
        // Header 40 + source pill 34 + footer 40 + paddings 46 = ~160 fixed chrome
        (162.0 + lines * 26.0 + gloss_extra).clamp(188.0, 368.0)
    }

    fn sync_compact_bubble_height(&mut self) {
        if self.display_mode != DisplayMode::Compact {
            return;
        }
        let target = self.desired_compact_height();
        if (target - self.last_compact_height).abs() >= 18.0 {
            self.last_compact_height = target;
            macos::resize_window_to(396.0, target, true);
        }
    }

    fn enter_editorial(&mut self) {
        let was_compact = self.display_mode == DisplayMode::Compact;
        self.display_mode = DisplayMode::Editorial;
        macos::set_compact_window_chrome(false);
        macos::set_compact_auto_dismiss(false);
        macos::set_dock_icon_visible(true);
        if was_compact {
            macos::resize_window_to(840.0, 600.0, self.config.always_on_top);
            macos::show_and_activate_window();
        }
        self.save_config();
    }

    fn enter_compact(&mut self) {
        let was_editorial = self.display_mode == DisplayMode::Editorial;
        self.display_mode = DisplayMode::Compact;
        macos::set_compact_window_chrome(true);
        macos::mark_compact_shown();
        macos::set_compact_auto_dismiss(!self.config.always_on_top);
        let h = self.desired_compact_height();
        self.last_compact_height = h;
        if was_editorial {
            macos::resize_window_to(396.0, h, true);
        } else {
            macos::set_window_floating(true);
        }
        self.save_config();
    }

    fn speak(&self, text: &str) {
        tts::speak(text, &self.config, &self.rt, &self.bridge);
    }

    fn refresh_permissions(&mut self) {
        self.perm_accessibility = macos::is_accessibility_granted();
        self.perm_screen_recording = macos::is_screen_recording_granted();
    }

    fn effective_instruction(&self) -> String {
        let style_hint = self.style.extra_instruction();
        let custom = self.instruction.trim();
        match (style_hint.is_empty(), custom.is_empty()) {
            (true, true) => String::new(),
            (false, true) => style_hint.to_string(),
            (true, false) => custom.to_string(),
            (false, false) => format!("{style_hint}\n{custom}"),
        }
    }

    /// Resolve active translation engine `(api_base, api_key, text_model_override, default_vision_model)`
    /// based on `self.config.translate_provider`.
    fn active_engine(&self) -> (String, String, String, String) {
        match self.config.translate_provider {
            TranslateProvider::BilibiliIndex => {
                let base = if self.api_base.trim().is_empty() {
                    DEFAULT_API_BASE.to_string()
                } else {
                    self.api_base.trim().to_string()
                };
                (
                    base,
                    self.api_key.trim().to_string(),
                    String::new(),
                    String::from("Index-Translate-35B-A3B"),
                )
            }
            TranslateProvider::ZhipuFree => {
                let model = if self.config.zhipu_model.trim().is_empty() {
                    ZHIPU_DEFAULT_TEXT_MODEL.to_string()
                } else {
                    self.config.zhipu_model.trim().to_string()
                };
                (
                    ZHIPU_API_BASE.to_string(),
                    self.config.zhipu_api_key.trim().to_string(),
                    model,
                    ZHIPU_DEFAULT_VISION_MODEL.to_string(),
                )
            }
            TranslateProvider::CustomOpenAi => {
                let model = self.config.custom_model.trim().to_string();
                (
                    self.api_base.trim().to_string(),
                    self.api_key.trim().to_string(),
                    model.clone(),
                    model,
                )
            }
        }
    }

    fn start_translation(&mut self) {
        let text = self.source.trim().to_string();
        if text.is_empty() {
            return;
        }

        if let Some(handle) = self.active_task.take() {
            handle.abort();
        }
        if let Some(handle) = self.active_gloss_task.take() {
            handle.abort();
        }

        self.rail_page = RailPage::Translate;
        self.req_id += 1;
        let req_id = self.req_id;
        self.target_lang = smart_target_for(&text, self.target_lang, self.source_lang);
        self.result.clear();
        self.error_msg = None;
        self.partial_interrupted = false;
        self.dict_card = None;
        self.dict_loading = false;
        self.gloss_items.clear();
        self.gloss_clauses.clear();
        self.gloss_source_snapshot.clear();
        self.gloss_hover_idx = None;
        self.gloss_open_idx = None;
        self.source_editing = false;
        self.gloss_loading = false;
        self.gloss_error = None;

        let (api_base, api_key, model_override, _) = self.active_engine();

        // Single-word automatic Dictionary Card
        if self.auto_dict_card && is_single_word(&text) {
            self.streaming = false;
            self.dict_loading = true;
            self.gloss_open = false;
            self.status = String::from("词典查询…");

            let target_lang = self.target_lang;
            let target_label = target_lang.short_label().to_string();
            let bridge = self.bridge.clone();

            self.active_task = Some(self.rt.spawn(async move {
                match fetch_dict_card(&api_base, &api_key, &model_override, &text, target_lang)
                    .await
                {
                    Ok(card) => bridge.push(AsyncEvent::DictLoaded {
                        req_id,
                        target_label,
                        card,
                    }),
                    Err(message) => bridge.push(AsyncEvent::DictError { req_id, message }),
                }
            }));
            return;
        }

        // SSE streaming translation
        self.streaming = true;
        let instruction = self.effective_instruction();
        let merged_glossary = self.config.merged_glossary(&self.glossary);
        let has_custom_constraints =
            !self.glossary.trim().is_empty() || !instruction.is_empty();
        let chosen_model = if !model_override.is_empty() {
            model_override.clone()
        } else {
            self.model
                .resolve(&text, has_custom_constraints, false)
                .to_string()
        };
        let short_model = chosen_model
            .strip_prefix("Index-Translate-")
            .unwrap_or(&chosen_model);
        self.status = format!("{short_model} · 翻译中");

        let source_snapshot = text.clone();
        let target_label = self.target_lang.short_label().to_string();
        let req = TranslateRequest {
            api_base,
            api_key,
            model_override,
            text: text.clone(),
            source_lang: self.source_lang,
            target_lang: self.target_lang,
            model: self.model,
            glossary: merged_glossary,
            instruction,
        };
        let bridge = self.bridge.clone();

        self.active_task = Some(self.rt.spawn(async move {
            let b_chunk = bridge.clone();
            let outcome = stream_translate(req, move |delta| {
                b_chunk.push(AsyncEvent::TextStreamChunk {
                    req_id,
                    delta: delta.to_string(),
                });
            })
            .await;

            match outcome {
                Ok(final_text) => bridge.push(AsyncEvent::TextStreamFinished {
                    req_id,
                    source_snapshot,
                    target_label,
                    final_text,
                }),
                Err(message) => bridge.push(AsyncEvent::TextStreamError { req_id, message }),
            }
        }));

        if self.config.auto_gloss {
            self.gloss_open = true;
        }
        // On Bilibili public endpoint, gloss runs in parallel for lowest latency;
        // on Zhipu free Flash / custom gateways (often 1-concurrency), defer gloss until
        // translation finishes so two concurrent requests never collide into 429/502!
        if self.gloss_open && self.config.translate_provider == TranslateProvider::BilibiliIndex {
            self.start_gloss();
        }
    }

    fn start_gloss(&mut self) {
        let text = self.source.trim().to_string();
        if text.is_empty() || (self.gloss_source_snapshot == text && !self.gloss_items.is_empty()) {
            return;
        }
        if let Some(handle) = self.active_gloss_task.take() {
            handle.abort();
        }
        self.gloss_loading = true;
        self.gloss_error = None;
        self.gloss_source_snapshot = text.clone();

        let req_id = self.req_id;
        let (api_base, api_key, model_override, _) = self.active_engine();
        let target_lang = self.target_lang;
        let bridge = self.bridge.clone();

        self.active_gloss_task = Some(self.rt.spawn(async move {
            match fetch_word_gloss(&api_base, &api_key, &model_override, &text, target_lang).await {
                Ok(analysis) => bridge.push(AsyncEvent::GlossLoaded { req_id, analysis }),
                Err(message) => bridge.push(AsyncEvent::GlossError { req_id, message }),
            }
        }));
    }

    fn trigger_screenshot_capture(&mut self) {
        self.rail_page = RailPage::Screenshot;
        let capture_gen = next_screenshot_capture_gen();
        self.shot.status = String::from("框选区域中…");
        self.shot.error_msg = None;
        let bridge = self.bridge.clone();
        std::thread::spawn(move || match macos::capture_region_png() {
            Ok(macos::CaptureOutcome::Captured {
                png_bytes,
                fallback_notice,
            }) => {
                macos::show_and_activate_window_async();
                if let Some(msg) = fallback_notice {
                    bridge.push(AsyncEvent::ToastMessage(msg));
                }
                bridge.push(AsyncEvent::ScreenshotCaptured {
                    capture_gen,
                    png_bytes,
                });
            }
            Ok(macos::CaptureOutcome::CopiedOnly) => {
                bridge.push(AsyncEvent::ToastMessage(String::from(
                    "已复制选区原图到剪贴板",
                )));
            }
            Err(msg) => bridge.push(AsyncEvent::ScreenshotCancelled {
                capture_gen,
                message: msg,
            }),
        });
    }

    /// Re-translate the currently loaded screenshot into `self.shot.target_lang`.
    /// When `shot.ocr_blocks` are already cached from Vision OCR, skips OCR completely and only
    /// re-runs fast batch translation + in-place render!
    fn retranslate_current_screenshot(&mut self) {
        let Some(orig_png) = self.shot.orig_png.clone() else {
            return;
        };
        if !self.shot.ocr_blocks.is_empty() && self.config.ocr_provider != OcrProvider::VisionLlm {
            if let Some(handle) = self.shot.active_task.take() {
                handle.abort();
            }
            self.shot.req_id += 1;
            let req_id = self.shot.req_id;
            self.shot.rendered_preview = None;
            self.shot.rendered_png = None;
            self.shot.result.clear();
            self.shot.error_msg = None;
            self.shot.streaming = true;
            self.shot.status = String::from("复用已识别文字，正在重新翻译与渲染…");

            let blocks = self.shot.ocr_blocks.clone();
            let (api_base, api_key, model_override, _) = self.active_engine();
            let target_lang = self.shot.target_lang;
            let bridge = self.bridge.clone();

            self.shot.active_task = Some(self.rt.spawn(async move {
                let texts: Vec<String> = blocks.iter().map(|b| b.text.clone()).collect();
                match translate_ocr_blocks(&api_base, &api_key, &model_override, &texts, target_lang)
                    .await
                {
                    Ok(translated_list) => {
                        let render_blocks: Vec<macos::RenderBlock> = blocks
                            .iter()
                            .zip(translated_list.iter())
                            .map(|(b, t)| macos::RenderBlock {
                                translated: t.clone(),
                                x: b.x,
                                y: b.y,
                                w: b.w,
                                h: b.h,
                            })
                            .collect();
                        let full_text = translated_list.join("\n");
                        let rendered = tokio::task::spawn_blocking(move || {
                            let png = macos::render_in_place_overlay(&orig_png, &render_blocks)?;
                            let preview = make_retina_preview_bitmap(&png, 660.0, 380.0);
                            Ok::<(Vec<u8>, Option<(Bitmap, f32, f32)>), String>((png, preview))
                        })
                        .await
                        .unwrap_or_else(|e| Err(format!("渲染线程异常: {e}")));

                        match rendered {
                            Ok((rendered_png, rendered_preview)) => {
                                bridge.push(AsyncEvent::ScreenshotRendered {
                                    req_id,
                                    rendered_png,
                                    rendered_preview,
                                    full_text,
                                });
                            }
                            Err(err) => {
                                bridge.push(AsyncEvent::ScreenshotTextOnly {
                                    req_id,
                                    full_text,
                                    notice: Some(format!("原位渲染跳过（{err}），已保留译文")),
                                });
                            }
                        }
                    }
                    Err(err) => {
                        bridge.push(AsyncEvent::ScreenshotError {
                            req_id,
                            message: format!("重新翻译截图失败：{err}"),
                        });
                    }
                }
            }));
        } else {
            self.start_image_translation(orig_png);
        }
    }

    /// Start a completely isolated Screenshot OCR + Translation task.
    /// NEVER cancels or mutates `TextSession` (`self.result`, `self.active_task`, `self.gloss_*`, etc.).
    fn start_image_translation(&mut self, png_bytes: Vec<u8>) {
        if let Some(handle) = self.shot.active_task.take() {
            handle.abort();
        }
        self.rail_page = RailPage::Screenshot;
        self.shot.req_id += 1;
        let req_id = self.shot.req_id;

        self.shot.orig_dims = png_dimensions(&png_bytes);
        self.shot.orig_png = Some(png_bytes.clone());
        self.shot.orig_preview = None;
        self.shot.rendered_preview = None;
        self.shot.rendered_png = None;
        self.shot.ocr_blocks.clear();
        self.shot.last_activity = Some(std::time::Instant::now());
        let ocr_provider = self.config.ocr_provider;
        self.shot.view = if ocr_provider == OcrProvider::VisionLlm {
            ScreenshotViewMode::TextCompare
        } else {
            ScreenshotViewMode::InPlace
        };

        self.shot.result.clear();
        self.shot.error_msg = None;
        self.shot.streaming = true;
        self.shot.status = match ocr_provider {
            OcrProvider::Auto => String::from("原生 OCR 定位文字 + 翻译中…"),
            OcrProvider::SystemNative => String::from("系统原生离线 OCR 识别中…"),
            OcrProvider::VisionLlm => String::from("多模态视觉大模型识别翻译中…"),
        };

        let (api_base, api_key, model_override, default_vision_model) = self.active_engine();
        let ocr_api_base = if !self.config.ocr_api_base.trim().is_empty() {
            self.config.ocr_api_base.trim().to_string()
        } else {
            api_base.clone()
        };
        let ocr_api_key = if !self.config.ocr_api_key.trim().is_empty() {
            self.config.ocr_api_key.trim().to_string()
        } else {
            api_key.clone()
        };
        let ocr_model = if !self.config.ocr_model.trim().is_empty() {
            self.config.ocr_model.trim().to_string()
        } else {
            default_vision_model
        };
        let target_lang = self.shot.target_lang;
        let bridge = self.bridge.clone();

        // Offload original image Retina preview resampling off the UI thread (0ms UI block!).
        let prev_png = png_bytes.clone();
        let prev_bridge = bridge.clone();
        self.rt.spawn_blocking(move || {
            if let Some(preview) = make_retina_preview_bitmap(&prev_png, 660.0, 380.0) {
                prev_bridge.push(AsyncEvent::ScreenshotOrigPreviewReady { req_id, preview });
            }
        });

        self.shot.active_task = Some(self.rt.spawn(async move {
            let t_total = std::time::Instant::now();
            // Pipeline 1 (OS-native OCR): macOS Apple Vision (+ CoreText in-place overlay) /
            // Windows WinRT Windows.Media.Ocr / Linux Tesseract
            if ocr_provider != OcrProvider::VisionLlm {
                let t_ocr = std::time::Instant::now();
                let ocr_res = {
                    let bytes_clone = png_bytes.clone();
                    tokio::task::spawn_blocking(move || ocr::run_system_native_ocr(&bytes_clone))
                        .await
                        .unwrap_or_else(|e| Err(format!("OCR 线程异常: {e}")))
                };
                let ocr_ms = t_ocr.elapsed().as_millis();

                match ocr_res {
                    Ok(ocr::NativeOcrOutcome::PositionedBlocks(blocks)) if !blocks.is_empty() => {
                        let block_count = blocks.len();
                        bridge.push(AsyncEvent::ScreenshotOcrBlocksReady {
                            req_id,
                            blocks: blocks.clone(),
                        });
                        let texts: Vec<String> = blocks.iter().map(|b| b.text.clone()).collect();
                        let t_batch = std::time::Instant::now();
                        match translate_ocr_blocks(
                            &api_base,
                            &api_key,
                            &model_override,
                            &texts,
                            target_lang,
                        )
                        .await
                        {
                            Ok(translated_list) => {
                                let batch_ms = t_batch.elapsed().as_millis();
                                let render_blocks: Vec<macos::RenderBlock> = blocks
                                    .iter()
                                    .zip(translated_list.iter())
                                    .map(|(b, t)| macos::RenderBlock {
                                        translated: t.clone(),
                                        x: b.x,
                                        y: b.y,
                                        w: b.w,
                                        h: b.h,
                                    })
                                    .collect();
                                let full_text = translated_list.join("\n");
                                let orig_for_render = png_bytes.clone();
                                let t_render = std::time::Instant::now();
                                let rendered = tokio::task::spawn_blocking(move || {
                                    let png = macos::render_in_place_overlay(
                                        &orig_for_render,
                                        &render_blocks,
                                    )?;
                                    let preview = make_retina_preview_bitmap(&png, 660.0, 380.0);
                                    Ok::<(Vec<u8>, Option<(Bitmap, f32, f32)>), String>((
                                        png, preview,
                                    ))
                                })
                                .await
                                .unwrap_or_else(|e| Err(format!("渲染线程异常: {e}")));
                                let render_ms = t_render.elapsed().as_millis();
                                eprintln!(
                                    "[helio-ocr] req={req_id} path=native blocks={block_count} ocr={ocr_ms}ms batch={batch_ms}ms render={render_ms}ms total={}ms",
                                    t_total.elapsed().as_millis()
                                );

                                match rendered {
                                    Ok((rendered_png, rendered_preview)) => {
                                        bridge.push(AsyncEvent::ScreenshotRendered {
                                            req_id,
                                            rendered_png,
                                            rendered_preview,
                                            full_text,
                                        });
                                    }
                                    Err(render_err) => {
                                        // Preserve already-translated text instead of discarding it or re-uploading image!
                                        bridge.push(AsyncEvent::ScreenshotTextOnly {
                                            req_id,
                                            full_text,
                                            notice: Some(format!(
                                                "原位渲染失败（{render_err}），已保留完整文字译文"
                                            )),
                                        });
                                    }
                                }
                                return;
                            }
                            Err(batch_err) => {
                                // Strictly honor SystemNative: NEVER fall through and upload image to Vision LLM!
                                if ocr_provider == OcrProvider::SystemNative {
                                    bridge.push(AsyncEvent::ScreenshotError {
                                        req_id,
                                        message: format!("批量文字翻译失败：{batch_err}"),
                                    });
                                    return;
                                }
                                // In Auto mode, fall through cleanly to Vision LLM only if batch translation failed.
                            }
                        }
                    }
                    Ok(ocr::NativeOcrOutcome::PlainText(plain)) if !plain.trim().is_empty() => {
                        let req = TranslateRequest {
                            api_base: api_base.clone(),
                            api_key: api_key.clone(),
                            model_override: model_override.clone(),
                            text: plain,
                            source_lang: LangCode::Auto,
                            target_lang,
                            model: ModelChoice::Auto,
                            glossary: String::new(),
                            instruction: String::new(),
                        };
                        let b_chunk = bridge.clone();
                        let outcome = stream_translate(req, move |delta| {
                            b_chunk.push(AsyncEvent::ScreenshotStreamChunk {
                                req_id,
                                delta: delta.to_string(),
                            });
                        })
                        .await;
                        match outcome {
                            Ok(final_text) => {
                                bridge.push(AsyncEvent::ScreenshotStreamFinished {
                                    req_id,
                                    final_text,
                                })
                            }
                            Err(message) => {
                                bridge.push(AsyncEvent::ScreenshotError { req_id, message })
                            }
                        }
                        return;
                    }
                    Err(err) if ocr_provider == OcrProvider::SystemNative => {
                        bridge.push(AsyncEvent::ScreenshotError {
                            req_id,
                            message: format!("原生离线 OCR 失败：{err}"),
                        });
                        return;
                    }
                    _ if ocr_provider == OcrProvider::SystemNative => {
                        bridge.push(AsyncEvent::ScreenshotError {
                            req_id,
                            message: String::from(
                                "系统原生 OCR 未识别到文字（可在设置中切换为「自动」或「多模态视觉大模型」）",
                            ),
                        });
                        return;
                    }
                    _ => {}
                }
            }

            // Pipeline 2 (Cross-platform Vision LLM): Index-Translate-35B-A3B or custom OpenAI Vision model
            let b_chunk = bridge.clone();
            let outcome = stream_translate_image(
                ocr_api_base,
                ocr_api_key,
                ocr_model,
                &png_bytes,
                target_lang,
                move |delta| {
                    b_chunk.push(AsyncEvent::ScreenshotStreamChunk {
                        req_id,
                        delta: delta.to_string(),
                    });
                },
            )
            .await;

            match outcome {
                Ok(final_text) => {
                    bridge.push(AsyncEvent::ScreenshotStreamFinished { req_id, final_text })
                }
                Err(message) => bridge.push(AsyncEvent::ScreenshotError { req_id, message }),
            }
        }));
    }

    fn drain_events(&mut self) {
        for ev in self.bridge.drain() {
            match ev {
                AsyncEvent::HotkeyGrabbedText(text) => {
                    self.source = text;
                    if self.config.hotkey_popup_mode == DisplayMode::Compact {
                        self.display_mode = DisplayMode::Compact;
                        self.last_compact_height = 188.0;
                        macos::set_compact_window_chrome(true);
                        macos::set_compact_auto_dismiss(!self.config.always_on_top);
                        macos::snap_floating_near_cursor(396.0, 188.0);
                    } else if self.display_mode != DisplayMode::Editorial {
                        self.enter_editorial();
                    }
                    self.start_translation();
                }
                AsyncEvent::TrayShowEditorial => {
                    self.enter_editorial();
                    self.rail_page = RailPage::Translate;
                }
                AsyncEvent::TrayShowCompact => {
                    self.enter_compact();
                }
                AsyncEvent::TrayOpenHistory => {
                    self.enter_editorial();
                    self.rail_page = RailPage::History;
                }
                AsyncEvent::TrayOpenVocab => {
                    self.enter_editorial();
                    self.rail_page = RailPage::Vocab;
                }
                AsyncEvent::TrayOpenSettings => {
                    self.refresh_permissions();
                    self.enter_editorial();
                    self.rail_page = RailPage::Settings;
                }
                // --- Text / Selection Session ---
                AsyncEvent::TextStreamChunk { req_id, delta } if req_id == self.req_id => {
                    self.result.push_str(&delta);
                }
                AsyncEvent::TextStreamFinished {
                    req_id,
                    source_snapshot,
                    target_label,
                    final_text,
                } if req_id == self.req_id => {
                    self.result = final_text;
                    self.streaming = false;
                    self.partial_interrupted = false;
                    self.status.clear();
                    // Record history strictly from request-start snapshot (immune to page switches!)
                    self.history
                        .record(&source_snapshot, &self.result, &target_label);
                    let viewing_text = self.display_mode == DisplayMode::Compact
                        || self.rail_page == RailPage::Translate;
                    if self.config.auto_copy_result && viewing_text && !self.result.trim().is_empty()
                    {
                        self.pending_auto_copy = Some(self.result.clone());
                    }
                    // Deferred sequential gloss for Zhipu / Custom OpenAI providers (avoids 1-concurrency 429/502)
                    if self.gloss_open
                        && self.config.translate_provider != TranslateProvider::BilibiliIndex
                        && self.dict_card.is_none()
                    {
                        self.start_gloss();
                    }
                }
                AsyncEvent::TextStreamError { req_id, message } if req_id == self.req_id => {
                    self.streaming = false;
                    self.partial_interrupted = !self.result.trim().is_empty();
                    self.error_msg = Some(message);
                    self.status = if self.partial_interrupted {
                        String::from("传输中断（译文未完整）")
                    } else {
                        String::from("请求出错")
                    };
                }
                AsyncEvent::DictLoaded {
                    req_id,
                    target_label,
                    card,
                } if req_id == self.req_id => {
                    self.result = card
                        .meanings
                        .iter()
                        .map(|m| format!("{} {}", m.pos, m.def))
                        .collect::<Vec<_>>()
                        .join("；");
                    self.history.record(&card.word, &self.result, &target_label);
                    self.dict_card = Some(card);
                    self.dict_loading = false;
                    self.partial_interrupted = false;
                    self.status.clear();
                }
                AsyncEvent::DictError { req_id, message } if req_id == self.req_id => {
                    self.dict_loading = false;
                    self.auto_dict_card = false;
                    self.error_msg = Some(format!("词典解析回退: {message}"));
                    self.start_translation();
                    self.auto_dict_card = true;
                }
                AsyncEvent::GlossLoaded { req_id, analysis } if req_id == self.req_id => {
                    self.gloss_loading = false;
                    self.gloss_error = None;
                    self.gloss_items = analysis.words;
                    self.gloss_clauses = analysis.clauses;
                    self.gloss_hover_idx = None;
                    self.gloss_open_idx = None;
                }
                AsyncEvent::GlossError { req_id, message } if req_id == self.req_id => {
                    self.gloss_loading = false;
                    self.gloss_error = Some(message.clone());
                    self.pending_toast = Some(format!("逐词解析失败：{message}"));
                }
                // --- Isolated Screenshot OCR Session ---
                AsyncEvent::ScreenshotCaptured {
                    capture_gen,
                    png_bytes,
                } if capture_gen == current_screenshot_capture_gen() => {
                    if self.display_mode == DisplayMode::Compact {
                        self.enter_editorial();
                    }
                    self.start_image_translation(png_bytes);
                }
                AsyncEvent::ScreenshotCancelled {
                    capture_gen,
                    message,
                } if capture_gen == current_screenshot_capture_gen() => {
                    self.shot.status = message;
                }
                AsyncEvent::ScreenshotOrigPreviewReady { req_id, preview }
                    if req_id == self.shot.req_id =>
                {
                    self.shot.orig_preview = Some(preview);
                }
                AsyncEvent::ScreenshotOcrBlocksReady { req_id, blocks }
                    if req_id == self.shot.req_id =>
                {
                    self.shot.ocr_blocks = blocks;
                }
                AsyncEvent::ScreenshotStreamChunk { req_id, delta }
                    if req_id == self.shot.req_id =>
                {
                    self.shot.result.push_str(&delta);
                }
                AsyncEvent::ScreenshotStreamFinished { req_id, final_text }
                    if req_id == self.shot.req_id =>
                {
                    self.shot.result = final_text;
                    self.shot.streaming = false;
                    self.shot.status.clear();
                    if self.shot.rendered_preview.is_none() {
                        self.shot.view = ScreenshotViewMode::TextCompare;
                    }
                }
                AsyncEvent::ScreenshotTextOnly {
                    req_id,
                    full_text,
                    notice,
                } if req_id == self.shot.req_id => {
                    self.shot.result = full_text;
                    self.shot.streaming = false;
                    self.shot.view = ScreenshotViewMode::TextCompare;
                    self.shot.status = notice.unwrap_or_default();
                }
                AsyncEvent::ScreenshotRendered {
                    req_id,
                    rendered_png,
                    rendered_preview,
                    full_text,
                } if req_id == self.shot.req_id => {
                    self.shot.rendered_preview = rendered_preview;
                    self.shot.rendered_png = Some(rendered_png);
                    self.shot.view = ScreenshotViewMode::InPlace;
                    self.shot.result = full_text;
                    self.shot.streaming = false;
                    self.shot.error_msg = None;
                    self.shot.status.clear();
                }
                AsyncEvent::ScreenshotError { req_id, message }
                    if req_id == self.shot.req_id =>
                {
                    self.shot.streaming = false;
                    self.shot.error_msg = Some(message);
                    self.shot.status = String::from("截图识别失败");
                }
                // --- General ---
                AsyncEvent::ApiTestFinished(res) => {
                    self.api_testing = false;
                    self.pending_toast = Some(match res {
                        Ok(ms) => format!("端点连接正常 ✓（响应 {ms} ms）"),
                        Err(e) => format!("测试失败：{e}"),
                    });
                }
                AsyncEvent::ToastMessage(msg) => {
                    self.pending_toast = Some(msg);
                }
                _ => {}
            }
        }
    }

    fn swap_languages(&mut self) {
        if self.source_lang == LangCode::Auto {
            let detected = detect_language(&self.source);
            if detected == self.target_lang {
                self.source_lang = LangCode::Zh;
                self.target_lang = LangCode::En;
            } else {
                self.source_lang = self.target_lang;
                self.target_lang = detected;
            }
        } else {
            std::mem::swap(&mut self.source_lang, &mut self.target_lang);
        }
        if !self.source.trim().is_empty() {
            self.start_translation();
        }
    }

    fn toggle_star_current(&mut self) {
        let word = if let Some(card) = &self.dict_card {
            card.word.clone()
        } else {
            self.source.trim().chars().take(48).collect()
        };
        if word.is_empty() {
            return;
        }
        let reading = self
            .dict_card
            .as_ref()
            .map(|c| c.phonetic.clone())
            .unwrap_or_default();
        let meaning = if !self.result.trim().is_empty() {
            self.result.trim().chars().take(80).collect()
        } else {
            String::from("已收藏")
        };
        let added = self.vocab.toggle(word, reading, meaning);
        self.pending_toast = Some(if added {
            String::from("已收藏到生词本 ★")
        } else {
            String::from("已从生词本移除")
        });
    }

    // =========================================================================
    // BORDERLESS LANGUAGE DROPDOWNS (Zero box-in-box!)
    // =========================================================================
    fn effective_source_lang(&self) -> Option<LangCode> {
        if self.source_lang != LangCode::Auto {
            Some(self.source_lang)
        } else if !self.source.trim().is_empty() {
            Some(detect_language(&self.source))
        } else {
            None
        }
    }

    fn render_lang_source_btn(&mut self, ui: &mut Ui<'_>) {
        let label = if self.source_lang == LangCode::Auto {
            let det = detect_language(&self.source).short_label();
            if self.source.trim().is_empty() {
                String::from("自动检测")
            } else {
                format!("自动 ({det})")
            }
        } else {
            self.source_lang.short_label().to_string()
        };
        let trigger = ui
            .button(label)
            .icon_end(IconName::ChevronDown)
            .ghost()
            .small()
            .response();
        // NOTE: Do NOT use `.checked()` on single-choice menu items — in CPUI `.checked()` keeps
        // the dropdown open for multi-select toggles! Use a clean checkmark prefix so selection closes immediately.
        ui.dropdown_menu(&trigger).children(|ui| {
            for (code, name) in LangCode::SOURCE_OPTIONS {
                let item_label = if self.source_lang == code {
                    format!("✓ {name}")
                } else {
                    format!("   {name}")
                };
                if ui.menu_item(item_label).clicked() {
                    let prev_source = self.source_lang;
                    self.source_lang = code;
                    // If user explicitly picks a source language matching target, smartly swap target
                    // with clear feedback instead of silently reverting.
                    if code != LangCode::Auto && code == self.target_lang {
                        self.target_lang = if prev_source != LangCode::Auto && prev_source != code {
                            prev_source
                        } else if code == LangCode::Zh {
                            LangCode::En
                        } else {
                            LangCode::Zh
                        };
                        self.pending_toast = Some(format!(
                            "目标语言已自动切换为 {}",
                            self.target_lang.short_label()
                        ));
                    }
                    if !self.source.trim().is_empty() {
                        self.start_translation();
                    }
                }
            }
        });
    }

    fn render_lang_target_btn(&mut self, ui: &mut Ui<'_>) {
        let cur_src = self.effective_source_lang();
        let trigger = ui
            .button(self.target_lang.short_label())
            .icon_end(IconName::ChevronDown)
            .ghost()
            .small()
            .response();
        ui.dropdown_menu(&trigger).children(|ui| {
            for (code, name) in LangCode::TARGET_OPTIONS {
                let same_as_source = cur_src == Some(code) && self.target_lang != code;
                let item_label = if self.target_lang == code {
                    format!("✓ {name}")
                } else if same_as_source {
                    format!("   {name}（当前源语）")
                } else {
                    format!("   {name}")
                };
                if ui.menu_item(item_label).disabled(same_as_source).clicked() {
                    self.target_lang = code;
                    if !self.source.trim().is_empty() {
                        self.start_translation();
                    }
                }
            }
        });
    }

    /// Dedicated target-language selector for the Screenshot OCR session:
    /// updates `self.shot.target_lang` and re-translates cached OCR blocks in-place
    /// without touching text translation state or jumping away from the Screenshot page.
    fn render_shot_lang_target_btn(&mut self, ui: &mut Ui<'_>) {
        let trigger = ui
            .button(self.shot.target_lang.short_label())
            .icon_end(IconName::ChevronDown)
            .ghost()
            .small()
            .response();
        ui.dropdown_menu(&trigger).children(|ui| {
            for (code, name) in LangCode::TARGET_OPTIONS {
                let item_label = if self.shot.target_lang == code {
                    format!("✓ {name}")
                } else {
                    format!("   {name}")
                };
                if ui.menu_item(item_label).clicked() {
                    let changed = self.shot.target_lang != code;
                    self.shot.target_lang = code;
                    if changed && self.shot.orig_png.is_some() {
                        self.retranslate_current_screenshot();
                    }
                }
            }
        });
    }

    // =========================================================================
    // PLAN 3: SLIM SKY-BLUE ICON RAIL (56px compact rail below traffic lights)
    // =========================================================================
    fn render_rail_button(ui: &mut Ui<'_>, icon: IconName, label: &str, active: bool) -> bool {
        // Direct native icon-only CPUI Button: uses `icon_leaf` internally so the entire 36×36 area
        // (both icon pixels and padding) is ONE atomic hit-box with native hover/press animations
        // and ZERO wrapper double-background!
        let btn = ui.button(label).icon(icon).icon_only().tooltip(label);
        if active {
            btn.outline().clicked()
        } else {
            btn.ghost().clicked()
        }
    }

    fn render_icon_rail(&mut self, ui: &mut Ui<'_>) {
        // Slim 56px sky-blue icon rail sitting cleanly BELOW the 32px traffic-light top strip!
        ui.column()
            .w(56)
            .h_fill()
            .pt(6)
            .pb(16)
            .items_center()
            .children(|ui| {
                ui.column().gap(8).items_center().children(|ui| {
                    if Self::render_rail_button(
                        ui,
                        IconName::Globe,
                        "翻译与精读 (⌘1)",
                        self.rail_page == RailPage::Translate,
                    ) {
                        self.rail_page = RailPage::Translate;
                    }

                    if Self::render_rail_button(
                        ui,
                        IconName::Crop,
                        "截图原位翻译 (⌘2 / ⌥S)",
                        self.rail_page == RailPage::Screenshot,
                    ) {
                        self.rail_page = RailPage::Screenshot;
                    }

                    if Self::render_rail_button(
                        ui,
                        IconName::History,
                        "翻译历史 (⌘3)",
                        self.rail_page == RailPage::History,
                    ) {
                        self.rail_page = RailPage::History;
                    }

                    if Self::render_rail_button(
                        ui,
                        IconName::Star,
                        "生词本 (⌘4)",
                        self.rail_page == RailPage::Vocab,
                    ) {
                        self.rail_page = RailPage::Vocab;
                    }
                });

                ui.spacer();

                let settings_tip = if self.perm_accessibility {
                    "偏好设置与权限引导 (⌘,)"
                } else {
                    "偏好设置 · 辅助功能权限待开启 (⌘,)"
                };
                if Self::render_rail_button(
                    ui,
                    IconName::Settings,
                    settings_tip,
                    self.rail_page == RailPage::Settings,
                ) {
                    self.refresh_permissions();
                    self.rail_page = RailPage::Settings;
                }
            });
    }

    // =========================================================================
    // PLAN 4: EDITORIAL TRANSLATION CONTENT + 2-COLUMN PASTEL GLOSS CARDS
    // =========================================================================
    fn render_hero_translation(&mut self, ui: &mut Ui<'_>) {
        if self.partial_interrupted {
            let danger = ui.theme().danger;
            let err_detail = self.error_msg.clone();
            ui.row()
                .w_fill()
                .px(10)
                .py(7)
                .gap(8)
                .bg_muted()
                .rounded(8)
                .items_center()
                .children(|ui| {
                    ui.text("译文传输中断（以下为未完整内容）")
                        .text_sm()
                        .font_semibold()
                        .text_color(danger);
                    if let Some(err) = err_detail {
                        ui.text(err).text_sm().muted().truncate();
                    }
                    ui.spacer();
                    if ui.button("重试翻译").small().clicked() {
                        self.start_translation();
                    }
                });
        } else if let Some(err) = self.error_msg.clone() {
            let danger = ui.theme().danger;
            ui.row().w_fill().items_center().gap(8).children(|ui| {
                ui.text(err).text_sm().text_color(danger);
                ui.spacer();
                if !self.source.trim().is_empty() && !self.streaming {
                    if ui.button("重试").ghost().small().clicked() {
                        self.start_translation();
                    }
                }
            });
        }

        if self.dict_loading {
            ui.text("正在查询精简词典卡片…").muted();
            return;
        }

        if let Some(card) = self.dict_card.clone() {
            let is_dark = ui.theme().is_dark();
            ui.column().w_fill().gap(10).children(|ui| {
                ui.row().w_fill().items_center().gap(10).children(|ui| {
                    ui.title(&card.word);
                    if !card.phonetic.is_empty() {
                        ui.text(&card.phonetic).text_sm().muted();
                    }
                    ui.spacer();
                    if ui
                        .button("朗读")
                        .icon(IconName::Volume)
                        .small()
                        .clicked()
                    {
                        self.speak(&card.word);
                    }
                });

                for m in &card.meanings {
                    let (bg, fg) = pos_badge_colors(&m.pos, is_dark);
                    ui.row().w_fill().gap(8).items_center().children(|ui| {
                        if !m.pos.is_empty() {
                            ui.row()
                                .px(7)
                                .py(2)
                                .bg(bg)
                                .rounded_full()
                                .children(|ui| {
                                    ui.text(&m.pos).text_sm().font_semibold().text_color(fg);
                                });
                        }
                        ui.text(&m.def).text_size((self.font_size as f32) + 1.0);
                    });
                }

                if !card.example_src.is_empty() {
                    ui.column()
                        .w_fill()
                        .p(12)
                        .gap(4)
                        .bg_muted()
                        .rounded(10)
                        .children(|ui| {
                            ui.text(&card.example_src);
                            if !card.example_tgt.is_empty() {
                                ui.text(&card.example_tgt).text_sm().muted();
                            }
                        });
                }
            });
            return;
        }

        if self.result.is_empty() {
            if self.streaming {
                ui.text("正在流式生成译文…").muted();
            } else {
                ui.column()
                    .w_fill()
                    .py(18)
                    .gap(12)
                    .items_center()
                    .children(|ui| {
                        if let Some(icon) = &self.app_icon {
                            ui.image(icon).size(40.0, 40.0);
                        }
                        ui.text("在上方输入或按 ⌥D 划词抓取，即刻享受精读式译文与逐词对照")
                            .text_sm()
                            .muted();
                        ui.flow().gap(8).children(|ui| {
                            if ui.button("试译：英文长句").small().clicked() {
                                self.source = String::from(
                                    "Zero-context CPU rendering keeps idle power draw near zero, avoiding ephemeral GPU allocations.",
                                );
                                self.gloss_open = true;
                                self.start_translation();
                            }
                            if ui.button("词典：ephemeral").small().clicked() {
                                self.source = String::from("ephemeral");
                                self.start_translation();
                            }
                            if ui.button("试译：日语").small().clicked() {
                                self.source = String::from(
                                    "今日はとてもいい天気ですね。午後は公園を散歩しましょう。",
                                );
                                self.gloss_open = true;
                                self.start_translation();
                            }
                        });
                    });
            }
        } else {
            let hero_size = (self.font_size as f32) + 4.5;
            ui.text(&self.result).text_size(hero_size);
        }
    }

    /// Renders the original source sentence in-place as interactive hover/sticky-highlight words:
    /// - Hover any word: soft pastel POS highlight + instant floating gloss tooltip right on that word
    /// - Click any word: word stays permanently lit (`常亮`) while anchored popover is open (phonetic, meaning, TTS, star & quick dict lookup)
    fn render_inline_source_gloss(&mut self, ui: &mut Ui<'_>, compact: bool) {
        let is_dark = ui.theme().is_dark();
        let items = self.gloss_items.clone();
        let mut frame_hover: Option<usize> = None;
        let mut frame_open: Option<usize> = None;
        let mut star_toggle: Option<(String, String, String)> = None;
        let mut dict_lookup_word: Option<String> = None;

        ui.flow().w_fill().gap(4).children(|ui| {
            for (idx, item) in items.iter().enumerate() {
                let is_lit =
                    self.gloss_hover_idx == Some(idx) || self.gloss_open_idx == Some(idx);
                let (pos_bg, pos_fg) = pos_badge_colors(&item.pos, is_dark);

                let chip = ui.row().px(6).py(2).rounded(6);
                let chip = if is_lit {
                    chip.bg(pos_bg).shadow_sm()
                } else {
                    chip
                };

                let (_, resp) = chip.children_with_response(|ui| {
                    let txt = ui.text(&item.src);
                    let txt = if compact {
                        txt.text_sm()
                    } else {
                        txt.text_size(self.font_size as f32)
                    };
                    if is_lit {
                        txt.font_semibold().text_color(pos_fg);
                    }
                });

                if resp.hovered() {
                    ui.set_cursor(CursorIcon::Pointer);
                    frame_hover = Some(idx);
                }

                // Instant floating hover tooltip when popover isn't already open on this word
                if self.gloss_open_idx != Some(idx) {
                    let tip = match (item.pos.is_empty(), item.reading.is_empty()) {
                        (false, false) => format!("{}  {} · {}", item.pos, item.reading, item.tgt),
                        (false, true) => format!("{} · {}", item.pos, item.tgt),
                        (true, false) => format!("{} · {}", item.reading, item.tgt),
                        (true, true) => item.tgt.clone(),
                    };
                    ui.tooltip(&resp, tip);
                }

                // Click any word to open anchored floating gloss popover — word stays permanently lit while open!
                let is_starred = self.vocab.contains(&item.src);
                let pop = ui.popover(&resp).w(268).children(|ui| {
                    ui.row().w_fill().items_center().gap(6).children(|ui| {
                        ui.text(&item.src).font_semibold();
                        if !item.pos.is_empty() {
                            ui.row()
                                .px(7)
                                .py(1)
                                .bg(pos_bg)
                                .rounded_full()
                                .children(|ui| {
                                    ui.text(&item.pos)
                                        .text_sm()
                                        .font_semibold()
                                        .text_color(pos_fg);
                                });
                        }
                        ui.spacer();
                        if ui
                            .button("朗读")
                            .icon(IconName::Volume)
                            .icon_only()
                            .ghost()
                            .small()
                            .tooltip("离线朗读此词")
                            .clicked()
                        {
                            self.speak(&item.src);
                        }
                        if ui
                            .button(if is_starred { "★" } else { "☆" })
                            .ghost()
                            .small()
                            .tooltip(if is_starred {
                                "从生词本移除"
                            } else {
                                "收藏到生词本"
                            })
                            .clicked()
                        {
                            star_toggle = Some((
                                item.src.clone(),
                                item.reading.clone(),
                                item.tgt.clone(),
                            ));
                        }
                    });
                    if !item.reading.is_empty() {
                        ui.text(&item.reading).text_sm().muted();
                    }
                    ui.row().w_fill().items_center().gap(8).children(|ui| {
                        ui.text(&item.tgt);
                        ui.spacer();
                        if ui
                            .button("详查词典")
                            .ghost()
                            .small()
                            .tooltip("查看该词的完整词典释义与例句")
                            .clicked()
                        {
                            dict_lookup_word = Some(item.src.clone());
                            ui.close_popover();
                        }
                    });
                });
                if pop.is_some() {
                    frame_open = Some(idx);
                }
            }
        });

        self.gloss_hover_idx = frame_hover;
        self.gloss_open_idx = frame_open;

        if let Some((w, r, m)) = star_toggle {
            let added = self.vocab.toggle(w, r, m);
            self.pending_toast = Some(if added {
                String::from("已收藏词汇到生词本 ★")
            } else {
                String::from("已从生词本移除")
            });
        }
        if let Some(word) = dict_lookup_word {
            self.source = word;
            self.source_editing = false;
            self.start_translation();
        }
    }

    /// Clean structural clause / short-sentence breakdown shown below the hero translation when gloss is active.
    fn render_clause_breakdown(&mut self, ui: &mut Ui<'_>) {
        if !self.gloss_open || self.gloss_clauses.is_empty() || self.dict_card.is_some() {
            return;
        }
        let is_dark = ui.theme().is_dark();
        let clauses = self.gloss_clauses.clone();

        ui.column().w_fill().gap(8).pt(8).children(|ui| {
            ui.row().w_fill().items_center().children(|ui| {
                ui.text("短句与意群拆解").text_sm().font_semibold().muted();
                ui.spacer();
                ui.text("点击短句离线朗读").text_sm().muted();
            });

            for clause in &clauses {
                let (role_bg, role_fg) = pos_badge_colors(&clause.role, is_dark);
                let hover_bg = ui.theme().secondary;
                let (_, resp) = ui
                    .column()
                    .w_fill()
                    .px(12)
                    .py(9)
                    .gap(4)
                    .bg_muted()
                    .rounded(10)
                    .hover(|s| s.bg(hover_bg))
                    .children_with_response(|ui| {
                        ui.row().w_fill().items_center().gap(8).children(|ui| {
                            if !clause.role.is_empty() {
                                ui.row()
                                    .px(7)
                                    .py(1)
                                    .bg(role_bg)
                                    .rounded_full()
                                    .children(|ui| {
                                        ui.text(&clause.role)
                                            .text_sm()
                                            .font_semibold()
                                            .text_color(role_fg);
                                    });
                            }
                            ui.text(&clause.src).font_semibold();
                        });
                        ui.text(&clause.tgt).text_sm().muted();
                    });
                if resp.hovered() {
                    ui.set_cursor(CursorIcon::Pointer);
                }
                if resp.clicked() {
                    self.speak(&clause.src);
                }
            }
        });
    }

    // =========================================================================
    // SHEET PAGES (All live seamlessly inside ONE floating white sheet!)
    // =========================================================================
    fn render_translate_page(&mut self, ui: &mut Ui<'_>) {
        let (win_w, _) = ui.window_size();
        let narrow = win_w < 640.0;
        let very_narrow = win_w < 540.0;
        let hpad: f32 = if narrow { 12.0 } else { 24.0 };

        // Unified Sheet Top Bar — adapts cleanly down to 480×340 without clipping right-hand buttons
        ui.row()
            .w_fill()
            .h(if very_narrow { 44 } else { 48 })
            .px(hpad)
            .gap(if narrow { 4 } else { 8 })
            .items_center()
            .children(|ui| {
                self.render_lang_source_btn(ui);
                if ui
                    .button("交换语言")
                    .icon(IconName::ArrowLeftRight)
                    .icon_only()
                    .ghost()
                    .small()
                    .tooltip("交换源语言与目标语言")
                    .clicked()
                {
                    self.swap_languages();
                }
                self.render_lang_target_btn(ui);

                ui.spacer();

                if !very_narrow {
                    // Native CPUI animated sliding pill tabs (Natural / Technical / Concise)
                    if ui.tabs(&mut self.style, &TranslateStyle::ALL).changed() {
                        self.save_config();
                        if !self.source.trim().is_empty() {
                            self.start_translation();
                        }
                    }
                }

                if ui
                    .button("极简悬浮")
                    .icon(IconName::Shrink)
                    .icon_only()
                    .ghost()
                    .small()
                    .tooltip("切换到极简悬浮纯译视图")
                    .clicked()
                {
                    self.enter_compact();
                }
            });

        if very_narrow {
            ui.row()
                .w_fill()
                .h(34)
                .px(hpad)
                .pb(4)
                .items_center()
                .children(|ui| {
                    if ui.tabs(&mut self.style, &TranslateStyle::ALL).changed() {
                        self.save_config();
                        if !self.source.trim().is_empty() {
                            self.start_translation();
                        }
                    }
                });
        }

        ui.separator();

        let inline_gloss_active = self.gloss_open
            && !self.gloss_items.is_empty()
            && !self.source_editing
            && self.dict_card.is_none();

        // Zone 1 (FIXED): Source Input — turns into an in-place hover-highlight gloss reader when 逐词高亮 is active!
        ui.column()
            .w_fill()
            .px(24)
            .pt(16)
            .pb(12)
            .gap(10)
            .children(|ui| {
                if inline_gloss_active {
                    ui.column()
                        .w_fill()
                        .min_h(80)
                        .px(12)
                        .py(10)
                        .gap(8)
                        .bg_surface()
                        .rounded(8)
                        .bordered()
                        .children(|ui| {
                            self.render_inline_source_gloss(ui, false);
                            ui.spacer();
                            ui.text("悬停词语悬浮释义 · 点击打开词卡发音与收藏")
                                .text_sm()
                                .muted();
                        });
                } else {
                    ui.textarea(&mut self.source)
                        .multiline(3)
                        .w_fill()
                        .placeholder("输入或粘贴原文，或在任意应用中按 ⌥D 划词抓取…");
                }

                if self.constraints_open {
                    ui.column().w_fill().gap(6).children(|ui| {
                        ui.text_input(&mut self.glossary)
                            .w_fill()
                            .small()
                            .placeholder("术语对照，如：碳纤维:carbon fiber, CPUI:CPUI");
                        ui.text_input(&mut self.instruction)
                            .w_fill()
                            .small()
                            .placeholder("约束指令，如：严格保留合法 JSON 格式，仅翻译 value");
                    });
                }

                ui.row().w_fill().items_center().gap(4).children(|ui| {
                    if inline_gloss_active {
                        if ui
                            .button("编辑原文")
                            .icon(IconName::Edit)
                            .ghost()
                            .small()
                            .clicked()
                        {
                            self.source_editing = true;
                        }
                    }
                    if ui
                        .button("剪贴板")
                        .icon(IconName::Clipboard)
                        .ghost()
                        .small()
                        .clicked()
                    {
                        if let Some(txt) = macos::read_clipboard_text() {
                            self.source = txt;
                            self.source_editing = false;
                            self.start_translation();
                        }
                    }
                    if ui
                        .button("朗读")
                        .icon(IconName::Volume)
                        .ghost()
                        .small()
                        .clicked()
                    {
                        self.speak(&self.source);
                    }
                    if ui
                        .button("清空")
                        .icon(IconName::Trash)
                        .icon_only()
                        .ghost()
                        .small()
                        .tooltip("清空源文与译文")
                        .clicked()
                    {
                        self.req_id += 1;
                        if let Some(t) = self.active_task.take() {
                            t.abort();
                        }
                        if let Some(t) = self.active_gloss_task.take() {
                            t.abort();
                        }
                        self.streaming = false;
                        self.dict_loading = false;
                        self.gloss_loading = false;
                        self.gloss_error = None;
                        self.partial_interrupted = false;
                        self.source.clear();
                        self.result.clear();
                        self.dict_card = None;
                        self.gloss_items.clear();
                        self.gloss_clauses.clear();
                        self.gloss_hover_idx = None;
                        self.gloss_open_idx = None;
                        self.source_editing = false;
                        self.error_msg = None;
                        self.status.clear();
                    }

                    let has_c = !self.glossary.trim().is_empty()
                        || !self.instruction.trim().is_empty();
                    let c_label = if has_c { "约束 •" } else { "约束" };
                    let c_btn = if self.constraints_open {
                        ui.button(c_label).small()
                    } else {
                        ui.button(c_label).ghost().small()
                    };
                    if c_btn.clicked() {
                        self.constraints_open = !self.constraints_open;
                    }

                    if self.gloss_loading {
                        ui.text("正在解析逐词高亮…").text_sm().muted();
                    } else if self.gloss_open && self.gloss_error.is_some() {
                        let danger = ui.theme().danger;
                        ui.text("逐词解析失败").text_sm().text_color(danger);
                        if ui.button("重试逐词").ghost().small().clicked() {
                            self.start_gloss();
                        }
                    }

                    ui.spacer();

                    let go_btn = ui
                        .button(if self.streaming { "翻译中" } else { "翻译" })
                        .icon(IconName::Sparkle)
                        .primary()
                        .small()
                        .loading(self.streaming)
                        .tooltip("开始翻译 (⌘↩)");
                    if go_btn.clicked() {
                        self.start_translation();
                    }
                });
            });

        ui.separator();

        // Zone 2 (ONLY THIS SCROLLS): Pure, unobstructed Editorial Translation Reading Canvas
        ui.scroll()
            .fill()
            .px(24)
            .pt(18)
            .pb(22)
            .gap(14)
            .children(|ui| {
                if !self.result.is_empty()
                    || self.dict_card.is_some()
                    || self.streaming
                    || self.dict_loading
                {
                    ui.row().w_fill().items_center().gap(6).children(|ui| {
                        ui.text("译文").text_sm().font_semibold().muted();
                        ui.badge(self.target_lang.short_label());
                        if !self.status.is_empty() {
                            ui.text(&self.status).text_sm().muted().truncate();
                        }
                        ui.spacer();
                        if !self.result.trim().is_empty() {
                            if ui
                                .button("朗读译文")
                                .icon(IconName::Volume)
                                .icon_only()
                                .ghost()
                                .small()
                                .tooltip("离线朗读译文")
                                .clicked()
                            {
                                self.speak(&self.result);
                            }
                            if ui
                                .button("重新翻译")
                                .icon(IconName::Refresh)
                                .icon_only()
                                .ghost()
                                .small()
                                .tooltip("重新翻译当前文本")
                                .clicked()
                            {
                                self.start_translation();
                            }
                        }
                    });
                }

                // Hero Editorial Translation / Dictionary Card
                self.render_hero_translation(ui);

                // Clean 2~5 item structural clause / short-sentence breakdown (when 逐词精读 is active)
                self.render_clause_breakdown(ui);
            });

        ui.separator();

        // Clean borderless single-row sheet footer (adapts cleanly down to 480×340)
        ui.row()
            .w_fill()
            .h(48)
            .px(hpad)
            .gap(if narrow { 4 } else { 8 })
            .items_center()
            .children(|ui| {
                if self.dict_card.is_none() {
                    let g_label = if narrow {
                        if self.gloss_open { "关闭逐词" } else { "逐词" }
                    } else if self.gloss_open {
                        "关闭逐词高亮"
                    } else {
                        "原文逐词高亮"
                    };
                    let g_btn = if self.gloss_open {
                        ui.button(g_label).primary().small().loading(self.gloss_loading)
                    } else {
                        ui.button(g_label).small()
                    };
                    if g_btn.clicked() {
                        self.gloss_open = !self.gloss_open;
                        self.source_editing = false;
                        if self.gloss_open {
                            self.start_gloss();
                        }
                    }
                }

                let starred = self.vocab.contains(self.source.trim());
                let star_btn = if very_narrow {
                    let b = ui
                        .button(if starred { "已收藏" } else { "收藏" })
                        .icon(IconName::Star)
                        .icon_only()
                        .small();
                    if starred { b } else { b.ghost() }
                } else if starred {
                    ui.button("已收藏").icon(IconName::Star).small()
                } else {
                    ui.button("收藏").icon(IconName::Star).ghost().small()
                };
                if star_btn.clicked() {
                    self.toggle_star_current();
                }

                ui.spacer();

                if ui
                    .button(if narrow { "替换" } else { "替换原文" })
                    .icon(IconName::Replace)
                    .ghost()
                    .small()
                    .tooltip("复制译文并自动切回上一个应用粘贴替换选中文本")
                    .clicked()
                {
                    if !self.result.trim().is_empty() {
                        macos::replace_selection_with_text(&self.result);
                    }
                }

                if ui
                    .button(if narrow { "复制" } else { "复制译文" })
                    .icon(IconName::Copy)
                    .small()
                    .tooltip("复制当前译文 (⌘⇧C)")
                    .clicked()
                {
                    if !self.result.trim().is_empty() {
                        ui.copy_text(&self.result);
                        self.pending_toast = Some(String::from("已复制译文"));
                    }
                }
            });
    }

    fn render_screenshot_page(&mut self, ui: &mut Ui<'_>) {
        let has_rendered = self.shot.rendered_preview.is_some();
        let has_orig = self.shot.orig_preview.is_some();
        let has_image = self.shot.orig_png.is_some() || has_orig;
        let (win_w, _) = ui.window_size();
        let narrow = win_w < 640.0;
        let very_narrow = win_w < 540.0;
        let hpad: f32 = if narrow { 12.0 } else { 24.0 };

        if !has_rendered && self.shot.view == ScreenshotViewMode::InPlace && has_orig {
            self.shot.view = ScreenshotViewMode::Original;
        }

        // Unified Sheet Top Bar — adapts cleanly down to 480×340 without clipping buttons or tabs
        ui.row()
            .w_fill()
            .h(if very_narrow { 44 } else { 48 })
            .px(hpad)
            .items_center()
            .gap(if narrow { 6 } else { 8 })
            .children(|ui| {
                if !very_narrow {
                    ui.text("译为").text_sm().muted();
                }
                self.render_shot_lang_target_btn(ui);

                if has_image && !very_narrow {
                    if has_rendered {
                        ui.tabs(
                            &mut self.shot.view,
                            &[
                                (ScreenshotViewMode::InPlace, "原位换字"),
                                (ScreenshotViewMode::Original, "看原图"),
                                (ScreenshotViewMode::TextCompare, "图译对照"),
                            ],
                        );
                    } else {
                        ui.tabs(
                            &mut self.shot.view,
                            &[
                                (ScreenshotViewMode::Original, "看原图"),
                                (ScreenshotViewMode::TextCompare, "图译对照"),
                            ],
                        );
                    }
                }

                ui.spacer();

                if ui
                    .button(if narrow { "粘贴" } else { "粘贴图片" })
                    .icon(IconName::Clipboard)
                    .small()
                    .tooltip("直接读取剪贴板中的截图进行原位文字替换")
                    .clicked()
                {
                    match macos::read_clipboard_png() {
                        Ok(png_bytes) => {
                            // Invalidate any earlier in-flight region capture so an older ⌥S cannot overwrite this paste.
                            let _ = next_screenshot_capture_gen();
                            self.start_image_translation(png_bytes);
                        }
                        Err(msg) => self.pending_toast = Some(msg),
                    }
                }

                if ui
                    .button(if narrow { "截图" } else { "框选截图" })
                    .icon(IconName::Crop)
                    .primary()
                    .small()
                    .loading(self.shot.streaming)
                    .tooltip("区域框选截图并原位替换译文 (⌥S)")
                    .clicked()
                {
                    self.trigger_screenshot_capture();
                }
            });

        if has_image && very_narrow {
            ui.row()
                .w_fill()
                .h(36)
                .px(hpad)
                .pb(4)
                .items_center()
                .children(|ui| {
                    if has_rendered {
                        ui.tabs(
                            &mut self.shot.view,
                            &[
                                (ScreenshotViewMode::InPlace, "原位换字"),
                                (ScreenshotViewMode::Original, "看原图"),
                                (ScreenshotViewMode::TextCompare, "图译对照"),
                            ],
                        );
                    } else {
                        ui.tabs(
                            &mut self.shot.view,
                            &[
                                (ScreenshotViewMode::Original, "看原图"),
                                (ScreenshotViewMode::TextCompare, "图译对照"),
                            ],
                        );
                    }
                });
        }

        ui.separator();

        let avail_img_w = (win_w - if narrow { 108.0 } else { 140.0 }).clamp(220.0, 660.0);

        ui.scroll()
            .fill()
            .px(hpad)
            .py(if narrow { 12 } else { 18 })
            .gap(12)
            .children(|ui| {
                if !has_image {
                    ui.column()
                        .w_fill()
                        .p(if narrow { 18 } else { 28 })
                        .gap(10)
                        .bg_muted()
                        .rounded(10)
                        .items_center()
                        .children(|ui| {
                            if let Some(icon) = &self.app_icon {
                                ui.image(icon).size(42.0, 42.0);
                            }
                            ui.text("按 ⌥S 或点击右上角「框选截图」：自动避让窗口 → 全屏高亮遮罩 + 4× 放大镜 + 8 向微调选区")
                                .text_sm()
                                .muted();
                            ui.text(format!(
                                "松手后按回车 / 双击 / 点「✓ 翻译」即刻原位换字（原生引擎：{}）",
                                ocr::system_ocr_label()
                            ))
                            .text_sm()
                            .muted();
                        });
                } else {
                    if let Some(err) = self.shot.error_msg.clone() {
                        let danger = ui.theme().danger;
                        ui.row()
                            .w_fill()
                            .px(12)
                            .py(8)
                            .gap(8)
                            .bg_muted()
                            .rounded(8)
                            .items_center()
                            .children(|ui| {
                                ui.text(err).text_sm().text_color(danger);
                                ui.spacer();
                                if self.shot.orig_png.is_some() && !self.shot.streaming {
                                    if ui.button("重新识别").small().clicked() {
                                        self.retranslate_current_screenshot();
                                    }
                                }
                            });
                    }

                    // Pick which bitmap to display based on the user's selected mode
                    let active_bmp = match self.shot.view {
                        ScreenshotViewMode::InPlace => self
                            .shot
                            .rendered_preview
                            .as_ref()
                            .or(self.shot.orig_preview.as_ref()),
                        ScreenshotViewMode::Original | ScreenshotViewMode::TextCompare => {
                            self.shot.orig_preview.as_ref()
                        }
                    };

                    // Compact info bar: exact captured dimensions + OCR block count + 1-click free memory
                    if self.shot.orig_dims.is_some()
                        || !self.shot.ocr_blocks.is_empty()
                        || self.shot.streaming
                    {
                        let mut clear_shot = false;
                        ui.row().w_fill().items_center().gap(8).children(|ui| {
                            if let Some((pw, ph)) = self.shot.orig_dims {
                                ui.badge(format!("{pw} × {ph} px"));
                            }
                            if !self.shot.ocr_blocks.is_empty() {
                                ui.badge(format!("识别 {} 处文字", self.shot.ocr_blocks.len()));
                            } else if self.shot.streaming {
                                ui.text("正在定位并翻译图中文字…").text_sm().muted();
                            }
                            ui.spacer();
                            if !self.shot.streaming
                                && ui
                                    .button("清空截图")
                                    .icon(IconName::Trash)
                                    .icon_only()
                                    .ghost()
                                    .small()
                                    .tooltip("清空当前截图并立即释放图片内存")
                                    .clicked()
                            {
                                clear_shot = true;
                            }
                        });
                        if clear_shot {
                            self.shot.req_id += 1;
                            if let Some(t) = self.shot.active_task.take() {
                                t.abort();
                            }
                            self.shot.clear_image_buffers();
                            self.shot.result.clear();
                            self.shot.status.clear();
                            self.shot.error_msg = None;
                            return;
                        }
                    }

                    if let Some((bmp, disp_w, disp_h)) = active_bmp {
                        let scale = if *disp_w > avail_img_w && *disp_w > 1.0 {
                            avail_img_w / *disp_w
                        } else {
                            1.0
                        };
                        ui.column()
                            .w_fill()
                            .p(if narrow { 8 } else { 12 })
                            .bg_muted()
                            .rounded(10)
                            .items_center()
                            .children(|ui| {
                                ui.image(bmp).size(*disp_w * scale, *disp_h * scale);
                            });
                    } else {
                        ui.column()
                            .w_fill()
                            .p(20)
                            .bg_muted()
                            .rounded(10)
                            .items_center()
                            .children(|ui| {
                                ui.text("正在生成高清预览图…").text_sm().muted();
                            });
                    }

                    // Show selectable text panel in TextCompare mode, or when fallback multimodal / text-only ran
                    let show_text = self.shot.view == ScreenshotViewMode::TextCompare
                        || (!has_rendered && (!self.shot.result.is_empty() || self.shot.streaming));
                    if show_text {
                        ui.column()
                            .w_fill()
                            .p(if narrow { 12 } else { 16 })
                            .gap(8)
                            .bg_muted()
                            .rounded(10)
                            .children(|ui| {
                                if self.shot.result.is_empty() {
                                    if self.shot.streaming {
                                        ui.text("正在识别并翻译截图中的文字…").muted();
                                    } else {
                                        ui.text("暂无可显示的文字译文").text_sm().muted();
                                    }
                                } else {
                                    let sz = (self.font_size as f32) + 2.0;
                                    ui.text(&self.shot.result).text_size(sz);
                                }
                            });
                    }
                }
            });

        ui.separator();
        ui.row()
            .w_fill()
            .h(48)
            .px(hpad)
            .gap(if narrow { 6 } else { 8 })
            .items_center()
            .children(|ui| {
                let foot_hint = if !self.shot.status.is_empty() {
                    self.shot.status.as_str()
                } else if narrow {
                    "⌥S 框选 · 截图保留"
                } else {
                    "快捷键 ⌥S 随时框选 · 截图保留不消失"
                };
                ui.text(foot_hint).text_sm().muted().truncate();
                ui.spacer();
                if self.shot.rendered_png.is_some() {
                    if ui
                        .button(if narrow { "复制图" } else { "复制译图" })
                        .icon(IconName::Copy)
                        .ghost()
                        .small()
                        .tooltip("将原位换字后的高清译图复制到剪贴板")
                        .clicked()
                    {
                        if let Some(png) = self.shot.rendered_png.as_deref() {
                            match macos::write_clipboard_png(png) {
                                Ok(()) => {
                                    self.pending_toast =
                                        Some(String::from("已复制译图到剪贴板（可直接粘贴）"));
                                }
                                Err(err) => {
                                    self.pending_toast = Some(err);
                                }
                            }
                        }
                    }
                    if ui
                        .button(if narrow { "保存" } else { "保存译图" })
                        .small()
                        .tooltip("将译图保存为 PNG 到桌面")
                        .clicked()
                    {
                        if let Some(png) = self.shot.rendered_png.as_deref() {
                            match macos::save_png_to_desktop(png) {
                                Ok(name) => {
                                    self.pending_toast = Some(format!("已保存到桌面：{name}"));
                                }
                                Err(err) => {
                                    self.pending_toast = Some(err);
                                }
                            }
                        }
                    }
                }
                if ui
                    .button(if narrow { "复制" } else { "复制译文" })
                    .icon(IconName::Copy)
                    .small()
                    .tooltip("复制截图译文 (⌘⇧C)")
                    .clicked()
                {
                    if !self.shot.result.trim().is_empty() {
                        ui.copy_text(&self.shot.result);
                        self.pending_toast = Some(String::from("已复制截图译文"));
                    }
                }
            });
    }

    fn render_history_page(&mut self, ui: &mut Ui<'_>) {
        let mut load_item: Option<(String, String)> = None;
        let mut clear_all = false;
        let mut delete_idx: Option<usize> = None;
        let mut star_item: Option<(String, String)> = None;
        let query = self.history_query.trim().to_lowercase();

        let (win_w, _) = ui.window_size();
        let narrow = win_w < 640.0;
        let very_narrow = win_w < 540.0;
        let hpad: f32 = if narrow { 12.0 } else { 24.0 };
        let search_w: f32 = if very_narrow {
            (win_w - 240.0).clamp(110.0, 170.0)
        } else {
            220.0
        };

        // Unified 48px Sheet Top Bar (adapts cleanly down to 480×340 without heading overflow!)
        ui.row()
            .w_fill()
            .h(48)
            .px(hpad)
            .items_center()
            .gap(if narrow { 6 } else { 10 })
            .children(|ui| {
                if very_narrow {
                    ui.text(format!("历史 ({})", self.history.items.len()))
                        .font_semibold()
                        .truncate();
                } else {
                    ui.heading(format!("翻译历史 ({})", self.history.items.len()));
                }
                ui.spacer();
                ui.text_input(&mut self.history_query)
                    .w(search_w)
                    .small()
                    .placeholder(if very_narrow { "搜索…" } else { "搜索原文或译文…" });
                if !self.history.items.is_empty() {
                    let clear_btn = if very_narrow {
                        ui.button("清空")
                            .icon(IconName::Trash)
                            .icon_only()
                            .ghost()
                            .small()
                            .tooltip("清空翻译历史")
                    } else {
                        ui.button("清空")
                            .icon(IconName::Trash)
                            .ghost()
                            .small()
                    };
                    if clear_btn.clicked() {
                        clear_all = true;
                    }
                }
            });

        ui.separator();

        ui.scroll()
            .fill()
            .px(24)
            .py(16)
            .gap(10)
            .children(|ui| {

                if self.history.items.is_empty() {
                    ui.column()
                        .w_fill()
                        .p(20)
                        .bg_muted()
                        .rounded(10)
                        .children(|ui| {
                            ui.text("暂无翻译记录。每次划词或输入翻译完成后，会自动保存在本地 ~/.config/helio/history.json。")
                                .text_sm()
                                .muted();
                        });
                } else {
                    let filtered: Vec<_> = self
                        .history
                        .items
                        .iter()
                        .enumerate()
                        .filter(|(_, it)| {
                            query.is_empty()
                                || it.source.to_lowercase().contains(&query)
                                || it.target.to_lowercase().contains(&query)
                        })
                        .map(|(idx, it)| (idx, it.clone()))
                        .collect();

                    if filtered.is_empty() {
                        ui.text("没有匹配该关键词的翻译记录").text_sm().muted();
                    } else {
                        for (orig_idx, item) in &filtered {
                            let is_starred = self.vocab.contains(&item.source);
                            let hover_bg = ui.theme().secondary;
                            let mut action_handled = false;
                            let mut badge_clicked = false;
                            let (_, resp) = ui
                                .column()
                                .w_fill()
                                .p(12)
                                .gap(6)
                                .bg_muted()
                                .rounded(10)
                                .hover(|s| s.bg(hover_bg))
                                .children_with_response(|ui| {
                                    ui.row().w_fill().items_center().gap(6).children(|ui| {
                                        if ui.badge(&item.target_lang).clicked() {
                                            badge_clicked = true;
                                        }
                                        ui.text(&item.source).text_sm().muted().truncate();
                                        ui.spacer();
                                        if ui
                                            .button(if is_starred { "★" } else { "☆" })
                                            .ghost()
                                            .small()
                                            .tooltip(if is_starred {
                                                "取消收藏"
                                            } else {
                                                "收藏到生词本"
                                            })
                                            .clicked()
                                        {
                                            star_item = Some((
                                                item.source.clone(),
                                                item.target.clone(),
                                            ));
                                            action_handled = true;
                                        }
                                        if ui
                                            .button("朗读")
                                            .icon(IconName::Volume)
                                            .icon_only()
                                            .ghost()
                                            .small()
                                            .tooltip("离线朗读原文")
                                            .clicked()
                                        {
                                            self.speak(&item.source);
                                            action_handled = true;
                                        }
                                        if ui
                                            .button("复制")
                                            .icon(IconName::Copy)
                                            .icon_only()
                                            .ghost()
                                            .small()
                                            .tooltip("复制译文")
                                            .clicked()
                                        {
                                            ui.copy_text(&item.target);
                                            self.pending_toast = Some(String::from("已复制历史译文"));
                                            action_handled = true;
                                        }
                                        if ui
                                            .button("删除")
                                            .icon(IconName::Trash)
                                            .icon_only()
                                            .ghost()
                                            .small()
                                            .tooltip("删除此条记录")
                                            .clicked()
                                        {
                                            delete_idx = Some(*orig_idx);
                                            action_handled = true;
                                        }
                                    });
                                    ui.text(&item.target);
                                });
                            if !action_handled {
                                if resp.hovered() {
                                    ui.set_cursor(CursorIcon::Pointer);
                                }
                                if resp.clicked() || badge_clicked {
                                    load_item = Some((item.source.clone(), item.target.clone()));
                                }
                            }
                        }
                    }
                }
            });

        if clear_all {
            self.history.clear();
            self.pending_toast = Some(String::from("已清空翻译历史"));
        }
        if let Some(i) = delete_idx {
            self.history.remove(i);
        }
        if let Some((src, tgt)) = star_item {
            let word: String = src.chars().take(48).collect();
            let meaning: String = tgt.chars().take(80).collect();
            let added = self.vocab.toggle(word, String::new(), meaning);
            self.pending_toast = Some(if added {
                String::from("已收藏到生词本 ★")
            } else {
                String::from("已从生词本移除")
            });
        }
        if let Some((src, tgt)) = load_item {
            self.req_id += 1;
            if let Some(t) = self.active_task.take() {
                t.abort();
            }
            if let Some(t) = self.active_gloss_task.take() {
                t.abort();
            }
            self.streaming = false;
            self.dict_loading = false;
            self.gloss_loading = false;
            self.gloss_error = None;
            self.partial_interrupted = false;
            self.source = src;
            self.result = tgt;
            self.dict_card = None;
            self.gloss_items.clear();
            self.gloss_clauses.clear();
            self.error_msg = None;
            self.status.clear();
            self.rail_page = RailPage::Translate;
        }
    }

    fn render_vocab_page(&mut self, ui: &mut Ui<'_>) {
        let query = self.vocab_query.trim().to_lowercase();
        let mut load_word: Option<String> = None;

        // Unified 48px Sheet Top Bar (px=24 grid — matches History search bar!)
        ui.row()
            .w_fill()
            .h(48)
            .px(24)
            .gap(10)
            .items_center()
            .children(|ui| {
                ui.heading(format!("生词本 ({})", self.vocab.items.len()));
                ui.spacer();
                ui.text_input(&mut self.vocab_query)
                    .w(190)
                    .small()
                    .placeholder("搜索生词或释义…");
                if ui
                    .button("复制为 Markdown")
                    .icon(IconName::Copy)
                    .small()
                    .clicked()
                {
                    ui.copy_text(self.vocab.to_markdown());
                    self.pending_toast = Some(String::from("已复制 Markdown 生词本"));
                }
            });

        ui.separator();

        ui.scroll()
            .fill()
            .px(24)
            .py(16)
            .gap(10)
            .children(|ui| {
                if self.vocab.items.is_empty() {
                    ui.column()
                        .w_fill()
                        .p(20)
                        .bg_muted()
                        .rounded(10)
                        .children(|ui| {
                            ui.text("暂无收藏词条。在翻译页点「收藏 ☆」或词卡右上角星标即可保存在 ~/.config/helio/vocab.json。")
                                .text_sm()
                                .muted();
                        });
                } else {
                    let filtered: Vec<_> = self
                        .vocab
                        .items
                        .iter()
                        .enumerate()
                        .filter(|(_, it)| {
                            query.is_empty()
                                || it.word.to_lowercase().contains(&query)
                                || it.meaning.to_lowercase().contains(&query)
                        })
                        .map(|(i, it)| (i, it.clone()))
                        .collect();

                    if filtered.is_empty() {
                        ui.text("没有匹配该关键词的生词").text_sm().muted();
                    } else {
                        let mut remove_idx = None;
                        let hover_bg = ui.theme().secondary;
                        for (orig_idx, item) in &filtered {
                            let mut action_handled = false;
                            let (_, resp) = ui
                                .column()
                                .w_fill()
                                .p(12)
                                .gap(4)
                                .bg_muted()
                                .rounded(10)
                                .hover(|s| s.bg(hover_bg))
                                .children_with_response(|ui| {
                                    ui.row().w_fill().items_center().gap(8).children(|ui| {
                                        ui.text(&item.word).font_semibold();
                                        if !item.reading.is_empty() {
                                            ui.text(&item.reading).text_sm().muted();
                                        }
                                        ui.spacer();
                                        if ui
                                            .button("朗读")
                                            .icon(IconName::Volume)
                                            .icon_only()
                                            .ghost()
                                            .small()
                                            .tooltip("离线朗读")
                                            .clicked()
                                        {
                                            self.speak(&item.word);
                                            action_handled = true;
                                        }
                                        if ui
                                            .button("移除")
                                            .icon(IconName::Trash)
                                            .icon_only()
                                            .ghost()
                                            .small()
                                            .tooltip("从生词本移除")
                                            .clicked()
                                        {
                                            remove_idx = Some(*orig_idx);
                                            action_handled = true;
                                        }
                                    });
                                    ui.text(&item.meaning).text_sm().muted();
                                });
                            if !action_handled {
                                if resp.hovered() {
                                    ui.set_cursor(CursorIcon::Pointer);
                                }
                                if resp.clicked() {
                                    load_word = Some(item.word.clone());
                                }
                            }
                        }
                        if let Some(i) = remove_idx {
                            self.vocab.remove(i);
                        }
                    }
                }
            });

        if let Some(word) = load_word {
            self.source = word;
            self.source_editing = false;
            self.start_translation();
        }
    }

    fn render_settings_page(&mut self, ui: &mut Ui<'_>) {
        let mut retheme = false;
        let mut config_dirty = false;
        let mut mode_switched: Option<DisplayMode> = None;

        // Unified 48px Sheet Top Bar for Settings Tabs (px=24 grid — zero double header!)
        ui.row()
            .w_fill()
            .h(48)
            .px(24)
            .items_center()
            .children(|ui| {
                let prev = self.settings_tab;
                ui.tabs(
                    &mut self.settings_tab,
                    &[
                        (SettingsTab::Appearance, "外观与透明"),
                        (SettingsTab::Engine, "划词与引擎"),
                        (SettingsTab::Permissions, "快捷键与权限"),
                    ],
                );
                if self.settings_tab == SettingsTab::Permissions && prev != SettingsTab::Permissions
                {
                    self.refresh_permissions();
                }
                ui.spacer();
                if self.settings_tab == SettingsTab::Permissions {
                    if ui
                        .button("刷新检测")
                        .icon(IconName::Refresh)
                        .small()
                        .clicked()
                    {
                        self.refresh_permissions();
                        self.pending_toast = Some(String::from("已刷新权限状态"));
                    }
                }
            });

        ui.separator();

        ui.scroll()
            .fill()
            .px(24)
            .py(16)
            .gap(14)
            .children(|ui| match self.settings_tab {
                SettingsTab::Appearance => {
                    ui.column()
                        .w_fill()
                        .p(16)
                        .gap(10)
                        .bg_muted()
                        .rounded(10)
                        .children(|ui| {
                            ui.heading("晴空淡雅主题");
                            ui.row().gap(10).items_center().children(|ui| {
                                for (pid, _) in PaletteId::ALL {
                                    if ui
                                        .add(ThemeSwatch {
                                            palette: pid,
                                            selected: self.palette == pid,
                                        })
                                        .clicked()
                                    {
                                        self.palette = pid;
                                        retheme = true;
                                        config_dirty = true;
                                    }
                                }
                            });
                            if ui.select(&mut self.palette, &PaletteId::ALL).changed() {
                                retheme = true;
                                config_dirty = true;
                            }
                            ui.text(self.palette.description()).text_sm().muted();
                            if ui
                                .switch(
                                    &mut self.config.liquid_glass,
                                    "浮岛高光描边（更柔和的大圆角玻璃卡片质感）",
                                )
                                .changed()
                            {
                                config_dirty = true;
                            }
                        });

                    ui.column()
                        .w_fill()
                        .p(16)
                        .gap(10)
                        .bg_muted()
                        .rounded(10)
                        .children(|ui| {
                            ui.heading("窗口透明度与排版密度");
                            ui.row().w_fill().gap(12).items_center().children(|ui| {
                                ui.row().w(108).children(|ui| {
                                    ui.text("窗口不透明度").text_sm();
                                });
                                if ui
                                    .slider(&mut self.config.window_opacity, 0.70..=1.0)
                                    .step(0.02)
                                    .changed()
                                {
                                    macos::set_window_opacity(self.config.window_opacity);
                                    config_dirty = true;
                                }
                                ui.text(format!("{:.0}%", self.config.window_opacity * 100.0))
                                    .text_sm()
                                    .muted();
                                if (self.config.window_opacity - 1.0).abs() > 0.005 {
                                    if ui.button("100%").ghost().small().clicked() {
                                        self.config.window_opacity = 1.0;
                                        macos::set_window_opacity(1.0);
                                        config_dirty = true;
                                    }
                                }
                            });
                            ui.row().w_fill().gap(12).items_center().children(|ui| {
                                ui.row().w(108).children(|ui| {
                                    ui.text("正文字号").text_sm();
                                });
                                if ui
                                    .slider(&mut self.font_size, 12.0..=16.0)
                                    .step(1.0)
                                    .changed()
                                {
                                    retheme = true;
                                    config_dirty = true;
                                }
                                ui.text(format!("{:.0} px", self.font_size)).text_sm().muted();
                            });
                            ui.row().w_fill().gap(12).items_center().children(|ui| {
                                ui.row().w(108).children(|ui| {
                                    ui.text("界面密度").text_sm();
                                });
                                if ui.select(&mut self.density, &Density::ALL).changed() {
                                    retheme = true;
                                    config_dirty = true;
                                }
                            });
                            if ui
                                .switch(
                                    &mut self.config.show_in_dock,
                                    "后台与划词气泡模式下也常驻程序坞（默认仅打开主窗口时显示）",
                                )
                                .changed()
                            {
                                macos::set_force_dock_icon(self.config.show_in_dock);
                                config_dirty = true;
                            }
                        });
                }

                SettingsTab::Engine => {
                    ui.column()
                        .w_fill()
                        .p(16)
                        .gap(10)
                        .bg_muted()
                        .rounded(10)
                        .children(|ui| {
                            ui.heading("显示与划词行为");
                            ui.row().w_fill().gap(12).items_center().children(|ui| {
                                ui.row().w(108).children(|ui| {
                                    ui.text("当前界面形态").text_sm();
                                });
                                let prev_mode = self.display_mode;
                                if ui.select(&mut self.display_mode, &DisplayMode::ALL).changed()
                                    && self.display_mode != prev_mode
                                {
                                    mode_switched = Some(self.display_mode);
                                    config_dirty = true;
                                }
                            });
                            ui.row().w_fill().gap(12).items_center().children(|ui| {
                                ui.row().w(108).children(|ui| {
                                    ui.text("⌥D 划词弹出").text_sm();
                                });
                                if ui
                                    .select(&mut self.config.hotkey_popup_mode, &DisplayMode::ALL)
                                    .changed()
                                {
                                    config_dirty = true;
                                }
                            });
                            if ui
                                .switch(
                                    &mut self.config.auto_selection_icon,
                                    "跨应用划词/双击自动弹出悬浮小图标（点击即译）",
                                )
                                .changed()
                            {
                                selection_badge::set_enabled(self.config.auto_selection_icon);
                                config_dirty = true;
                            }
                            if ui
                                .switch(&mut self.auto_dict_card, "划单词自动显示精简词典卡片")
                                .changed()
                            {
                                config_dirty = true;
                            }
                            if ui
                                .switch(
                                    &mut self.config.auto_copy_result,
                                    "翻译完成后自动复制译文到剪贴板",
                                )
                                .changed()
                            {
                                config_dirty = true;
                            }
                            if ui
                                .switch(
                                    &mut self.config.auto_gloss,
                                    "翻译时默认开启原文逐词高亮与短句拆解",
                                )
                                .changed()
                            {
                                self.gloss_open = self.config.auto_gloss;
                                config_dirty = true;
                            }
                            if ui
                                .switch(&mut self.config.always_on_top, "主窗口始终置顶悬浮")
                                .changed()
                            {
                                macos::set_window_floating(self.config.always_on_top);
                                config_dirty = true;
                            }
                            if ui
                                .switch(
                                    &mut self.hide_on_close,
                                    "关闭窗口时隐藏到菜单栏后台（不退出）",
                                )
                                .changed()
                            {
                                config_dirty = true;
                            }
                        });

                    ui.column()
                        .w_fill()
                        .p(16)
                        .gap(10)
                        .bg_muted()
                        .rounded(10)
                        .children(|ui| {
                            ui.heading("语音朗读（TTS · 跨平台可配）");
                            ui.row().w_fill().gap(12).items_center().children(|ui| {
                                ui.row().w(108).children(|ui| {
                                    ui.text("朗读引擎").text_sm();
                                });
                                if ui
                                    .select(&mut self.config.tts_provider, &TtsProvider::ALL)
                                    .changed()
                                {
                                    config_dirty = true;
                                }
                            });
                            if self.config.tts_provider == TtsProvider::System {
                                ui.text(format!("当前系统引擎：{}", tts::system_tts_label()))
                                    .text_sm()
                                    .muted();
                            }
                            if self.config.tts_provider != TtsProvider::Disabled {
                                ui.row().w_fill().gap(12).items_center().children(|ui| {
                                    ui.row().w(108).children(|ui| {
                                        ui.text("朗读语速").text_sm();
                                    });
                                    if ui
                                        .slider(&mut self.config.tts_rate, 140.0..=260.0)
                                        .step(10.0)
                                        .changed()
                                    {
                                        config_dirty = true;
                                    }
                                    ui.text(format!("{:.0} 词/分", self.config.tts_rate))
                                        .text_sm()
                                        .muted();
                                    if ui
                                        .button("试听")
                                        .icon(IconName::Volume)
                                        .small()
                                        .clicked()
                                    {
                                        self.speak("Helio translates effortlessly across platforms.");
                                    }
                                });
                            }
                            if self.config.tts_provider == TtsProvider::OpenAiApi {
                                ui.row().w_fill().gap(12).items_center().children(|ui| {
                                    ui.row().w(108).children(|ui| {
                                        ui.text("TTS Base URL").text_sm();
                                    });
                                    if ui
                                        .text_input(&mut self.config.tts_api_base)
                                        .w_fill()
                                        .small()
                                        .placeholder("留空默认复用翻译接口（如 https://api.openai.com/v1）")
                                        .changed()
                                    {
                                        config_dirty = true;
                                    }
                                });
                                ui.row().w_fill().gap(12).items_center().children(|ui| {
                                    ui.row().w(108).children(|ui| {
                                        ui.text("TTS API Key").text_sm();
                                    });
                                    if ui
                                        .text_input(&mut self.config.tts_api_key)
                                        .w_fill()
                                        .small()
                                        .password()
                                        .placeholder("留空自动复用翻译 API Key")
                                        .changed()
                                    {
                                        config_dirty = true;
                                    }
                                });
                                ui.row().w_fill().gap(12).items_center().children(|ui| {
                                    ui.row().w(108).children(|ui| {
                                        ui.text("模型 / 音色").text_sm();
                                    });
                                    if ui
                                        .text_input(&mut self.config.tts_model)
                                        .w(150)
                                        .small()
                                        .placeholder("tts-1 / kokoro")
                                        .changed()
                                    {
                                        config_dirty = true;
                                    }
                                    if ui
                                        .text_input(&mut self.config.tts_voice)
                                        .w(130)
                                        .small()
                                        .placeholder("alloy / nova")
                                        .changed()
                                    {
                                        config_dirty = true;
                                    }
                                });
                            }
                        });

                    ui.column()
                        .w_fill()
                        .p(16)
                        .gap(10)
                        .bg_muted()
                        .rounded(10)
                        .children(|ui| {
                            ui.heading("截图识别（OCR · 跨平台可配）");
                            ui.row().w_fill().gap(12).items_center().children(|ui| {
                                ui.row().w(108).children(|ui| {
                                    ui.text("识别引擎").text_sm();
                                });
                                if ui
                                    .select(&mut self.config.ocr_provider, &OcrProvider::ALL)
                                    .changed()
                                {
                                    config_dirty = true;
                                }
                            });
                            ui.text(format!(
                                "本机原生引擎：{}（Windows 自动用 WinRT OCR，或切换多模态视觉模型全平台通用）",
                                ocr::system_ocr_label()
                            ))
                            .text_sm()
                            .muted();
                            if self.config.ocr_provider != OcrProvider::SystemNative {
                                ui.row().w_fill().gap(12).items_center().children(|ui| {
                                    ui.row().w(108).children(|ui| {
                                        ui.text("视觉模型").text_sm();
                                    });
                                    if ui
                                        .text_input(&mut self.config.ocr_model)
                                        .w_fill()
                                        .small()
                                        .placeholder("留空自动跟随翻译引擎（B 站 35B / 智谱 glm-4.6v-flash），可填 gpt-4o-mini / Qwen2.5-VL")
                                        .changed()
                                    {
                                        config_dirty = true;
                                    }
                                });
                                ui.row().w_fill().gap(12).items_center().children(|ui| {
                                    ui.row().w(108).children(|ui| {
                                        ui.text("OCR Base URL").text_sm();
                                    });
                                    if ui
                                        .text_input(&mut self.config.ocr_api_base)
                                        .w_fill()
                                        .small()
                                        .placeholder("留空自动复用翻译接口地址")
                                        .changed()
                                    {
                                        config_dirty = true;
                                    }
                                });
                                ui.row().w_fill().gap(12).items_center().children(|ui| {
                                    ui.row().w(108).children(|ui| {
                                        ui.text("OCR API Key").text_sm();
                                    });
                                    if ui
                                        .text_input(&mut self.config.ocr_api_key)
                                        .w_fill()
                                        .small()
                                        .password()
                                        .placeholder("留空自动复用翻译 API Key")
                                        .changed()
                                    {
                                        config_dirty = true;
                                    }
                                });
                            }
                        });

                    ui.column()
                        .w_fill()
                        .p(14)
                        .gap(8)
                        .bg_muted()
                        .rounded(10)
                        .children(|ui| {
                            ui.heading("场景术语库预设（翻译时自动注入约束）");
                            if ui
                                .switch(
                                    &mut self.config.preset_rust_dev,
                                    "Rust / 前端开发术语（crate、trait、borrow checker 等）",
                                )
                                .changed()
                            {
                                config_dirty = true;
                            }
                            if ui
                                .switch(
                                    &mut self.config.preset_ai_paper,
                                    "AI / 论文精读术语（transformer、hallucination、latency 等）",
                                )
                                .changed()
                            {
                                config_dirty = true;
                            }
                            if ui
                                .switch(
                                    &mut self.config.preset_jp_acg,
                                    "日语 ACG 轻语境术语（先輩、推し、尊い 等）",
                                )
                                .changed()
                            {
                                config_dirty = true;
                            }
                        });

                    ui.column()
                        .w_fill()
                        .p(16)
                        .gap(8)
                        .bg_muted()
                        .rounded(10)
                        .children(|ui| {
                            ui.heading("应用黑名单（以下前台应用中按 ⌥D 自动忽略）");
                            ui.flow().gap(8).children(|ui| {
                                for app_name in AppConfig::KNOWN_BLACKLIST_CANDIDATES {
                                    let active = self.config.is_blacklisted(app_name);
                                    let label = if active {
                                        format!("✓ {app_name}")
                                    } else {
                                        app_name.to_string()
                                    };
                                    let btn = if active {
                                        ui.button(label).primary().small()
                                    } else {
                                        ui.button(label).small()
                                    };
                                    if btn.clicked() {
                                        self.config.toggle_blacklist(app_name);
                                    }
                                }
                                // Also display any custom user-added blacklisted apps so they can be removed in 1 click
                                let custom_apps: Vec<String> = self
                                    .config
                                    .blacklist_apps
                                    .iter()
                                    .filter(|a| {
                                        !AppConfig::KNOWN_BLACKLIST_CANDIDATES
                                            .iter()
                                            .any(|k| k.eq_ignore_ascii_case(a))
                                    })
                                    .cloned()
                                    .collect();
                                for custom_app in custom_apps {
                                    if ui
                                        .button(format!("✓ {custom_app} ×"))
                                        .primary()
                                        .small()
                                        .clicked()
                                    {
                                        self.config.toggle_blacklist(&custom_app);
                                    }
                                }
                            });
                            ui.row().pt(4).gap(8).items_center().children(|ui| {
                                let add_resp = ui
                                    .text_input(&mut self.custom_blacklist_input)
                                    .w(210)
                                    .small()
                                    .placeholder("自定义应用名，如 Blender…")
                                    .response();
                                let clicked_add = ui.button("添加").small().clicked();
                                if (add_resp.submitted() || clicked_add)
                                    && !self.custom_blacklist_input.trim().is_empty()
                                {
                                    let name = self.custom_blacklist_input.trim().to_string();
                                    self.config.add_blacklist(&name);
                                    self.custom_blacklist_input.clear();
                                    self.pending_toast = Some(format!("已将 {name} 加入黑名单"));
                                }
                            });
                        });

                    ui.column()
                        .w_fill()
                        .p(16)
                        .gap(8)
                        .bg_muted()
                        .rounded(10)
                        .children(|ui| {
                            ui.heading("翻译引擎（B 站免费 / 智谱免费 / OpenAI 兼容）");
                            ui.row().w_fill().gap(12).items_center().children(|ui| {
                                ui.row().w(108).children(|ui| {
                                    ui.text("服务商").text_sm();
                                });
                                if ui
                                    .select(
                                        &mut self.config.translate_provider,
                                        &TranslateProvider::ALL,
                                    )
                                    .changed()
                                {
                                    config_dirty = true;
                                }
                            });

                            match self.config.translate_provider {
                                TranslateProvider::BilibiliIndex => {
                                    ui.row().w_fill().gap(12).items_center().children(|ui| {
                                        ui.row().w(108).children(|ui| {
                                            ui.text("模型策略").text_sm();
                                        });
                                        if ui.select(&mut self.model, &ModelChoice::ALL).changed() {
                                            config_dirty = true;
                                        }
                                    });
                                    ui.text("API 地址（默认直连免费免 Key 的 B 站 Index-Translate 公开端点）")
                                        .text_sm()
                                        .muted();
                                    let base_resp = ui
                                        .text_input(&mut self.api_base)
                                        .w_fill()
                                        .placeholder(DEFAULT_API_BASE)
                                        .response();
                                    if base_resp.changed() {
                                        self.api_dirty = true;
                                    }
                                    if base_resp.submitted() {
                                        config_dirty = true;
                                        self.api_dirty = false;
                                    }
                                    ui.text("API Key（B 站公开端点留空即可）")
                                        .text_sm()
                                        .muted();
                                    let key_resp = ui
                                        .text_input(&mut self.api_key)
                                        .w_fill()
                                        .password()
                                        .placeholder("可选")
                                        .response();
                                    if key_resp.changed() {
                                        self.api_dirty = true;
                                    }
                                    if key_resp.submitted() {
                                        config_dirty = true;
                                        self.api_dirty = false;
                                    }
                                }
                                TranslateProvider::ZhipuFree => {
                                    ui.text(format!(
                                        "端点：{ZHIPU_API_BASE} · 长期免费（自动关闭思考模式提速，截图视觉兜底默认 {ZHIPU_DEFAULT_VISION_MODEL}）"
                                    ))
                                    .text_sm()
                                    .muted();
                                    ui.row().w_fill().gap(12).items_center().children(|ui| {
                                        ui.row().w(108).children(|ui| {
                                            ui.text("智谱免费模型").text_sm();
                                        });
                                        let m_resp = ui
                                            .text_input(&mut self.config.zhipu_model)
                                            .w_fill()
                                            .small()
                                            .placeholder(ZHIPU_DEFAULT_TEXT_MODEL)
                                            .response();
                                        if m_resp.changed() {
                                            self.api_dirty = true;
                                        }
                                        if m_resp.submitted() {
                                            config_dirty = true;
                                            self.api_dirty = false;
                                        }
                                    });
                                    ui.flow().gap(6).children(|ui| {
                                        for m in ZHIPU_FREE_MODELS {
                                            let active = self.config.zhipu_model.trim() == m;
                                            let label = if m == ZHIPU_DEFAULT_TEXT_MODEL {
                                                format!("{m}（推荐）")
                                            } else {
                                                m.to_string()
                                            };
                                            let btn = if active {
                                                ui.button(label).primary().small()
                                            } else {
                                                ui.button(label).small()
                                            };
                                            if btn.clicked() {
                                                self.config.zhipu_model = m.to_string();
                                                config_dirty = true;
                                            }
                                        }
                                    });
                                    ui.row().w_fill().gap(12).items_center().children(|ui| {
                                        ui.row().w(108).children(|ui| {
                                            ui.text("智谱 API Key").text_sm();
                                        });
                                        let zkey_resp = ui
                                            .text_input(&mut self.config.zhipu_api_key)
                                            .w_fill()
                                            .small()
                                            .password()
                                            .placeholder("粘贴你的智谱开放平台 API Key（切回 B 站也会保留）")
                                            .response();
                                        if zkey_resp.changed() {
                                            self.api_dirty = true;
                                        }
                                        if zkey_resp.submitted() {
                                            config_dirty = true;
                                            self.api_dirty = false;
                                        }
                                    });
                                }
                                TranslateProvider::CustomOpenAi => {
                                    ui.text("API Base URL（兼容 OpenAI / DeepSeek / 通义 / Ollama 等 /v1 端点）")
                                        .text_sm()
                                        .muted();
                                    let base_resp = ui
                                        .text_input(&mut self.api_base)
                                        .w_fill()
                                        .small()
                                        .placeholder("https://api.openai.com/v1")
                                        .response();
                                    if base_resp.changed() {
                                        self.api_dirty = true;
                                    }
                                    if base_resp.submitted() {
                                        config_dirty = true;
                                        self.api_dirty = false;
                                    }
                                    ui.row().w_fill().gap(12).items_center().children(|ui| {
                                        ui.row().w(108).children(|ui| {
                                            ui.text("模型名称").text_sm();
                                        });
                                        let m_resp = ui
                                            .text_input(&mut self.config.custom_model)
                                            .w_fill()
                                            .small()
                                            .placeholder("如 gpt-4o-mini / deepseek-chat / qwen-mt-turbo")
                                            .response();
                                        if m_resp.changed() {
                                            self.api_dirty = true;
                                        }
                                        if m_resp.submitted() {
                                            config_dirty = true;
                                            self.api_dirty = false;
                                        }
                                    });
                                    ui.row().w_fill().gap(12).items_center().children(|ui| {
                                        ui.row().w(108).children(|ui| {
                                            ui.text("API Key").text_sm();
                                        });
                                        let key_resp = ui
                                            .text_input(&mut self.api_key)
                                            .w_fill()
                                            .small()
                                            .password()
                                            .placeholder("填写该服务商的 API Key")
                                            .response();
                                        if key_resp.changed() {
                                            self.api_dirty = true;
                                        }
                                        if key_resp.submitted() {
                                            config_dirty = true;
                                            self.api_dirty = false;
                                        }
                                    });
                                }
                            }

                            ui.row().pt(4).gap(8).items_center().children(|ui| {
                                let save_btn = if self.api_dirty {
                                    ui.button("保存引擎配置").primary().small()
                                } else {
                                    ui.button("保存引擎配置").small()
                                };
                                if save_btn.clicked() {
                                    config_dirty = true;
                                    self.api_dirty = false;
                                    self.pending_toast = Some(String::from("已保存翻译引擎配置"));
                                }
                                if ui
                                    .button(if self.api_testing { "测试中…" } else { "测试连接" })
                                    .small()
                                    .loading(self.api_testing)
                                    .clicked()
                                {
                                    self.api_testing = true;
                                    let (base, key, model_override, _) = self.active_engine();
                                    let bridge = self.bridge.clone();
                                    self.rt.spawn(async move {
                                        let res =
                                            test_api_connection(&base, &key, &model_override).await;
                                        bridge.push(AsyncEvent::ApiTestFinished(res));
                                    });
                                }
                                if self.config.translate_provider == TranslateProvider::ZhipuFree {
                                    if ui.button("免费获取智谱 Key").ghost().small().clicked() {
                                        macos::open_url(ZHIPU_API_KEYS_URL);
                                    }
                                } else if ui.button("恢复 B 站免费端点").ghost().small().clicked() {
                                    self.config.translate_provider =
                                        TranslateProvider::BilibiliIndex;
                                    self.api_base = DEFAULT_API_BASE.to_string();
                                    self.api_key.clear();
                                    self.api_dirty = false;
                                    config_dirty = true;
                                    self.pending_toast = Some(String::from("已恢复默认公开端点"));
                                }
                            });
                        });
                }

                SettingsTab::Permissions => {
                    ui.column()
                        .w_fill()
                        .p(16)
                        .gap(8)
                        .bg_muted()
                        .rounded(10)
                        .children(|ui| {
                            ui.heading("快捷键速查");
                            ui.grid_cols(2).w_fill().gap(8).children(|ui| {
                                for (key, desc) in [
                                    ("⌥D", "跨应用抓取选中文本翻译"),
                                    ("⌥S", "区域框选截图原位换字"),
                                    ("⌘↩", "立即触发翻译"),
                                    ("⌘⇧C", "一键复制当前译文"),
                                    ("⌘1 ~ ⌘4 / ⌘,", "快速切换各功能页面与设置"),
                                    ("Esc", "收起极简悬浮窗到后台"),
                                ] {
                                    ui.row().gap(8).items_center().children(|ui| {
                                        ui.badge(key);
                                        ui.text(desc).text_sm().muted();
                                    });
                                }
                            });
                        });

                    ui.column()
                        .w_fill()
                        .p(16)
                        .gap(6)
                        .bg_muted()
                        .rounded(10)
                        .children(|ui| {
                            ui.row().w_fill().items_center().gap(8).children(|ui| {
                                ui.heading("1. 辅助功能（用于 ⌥D 跨应用划词抓取）");
                                ui.spacer();
                                if self.perm_accessibility {
                                    ui.badge("已授权 ✓").primary();
                                } else {
                                    ui.badge("未授权");
                                }
                            });
                            ui.text("① 点击「弹出系统授权」或打开「系统设置 → 隐私与安全性 → 辅助功能」勾选 Helio")
                                .text_sm()
                                .muted();
                            ui.text("② 开发版重新打包后若开关看着是开的但仍显示未授权，选中旧 Helio 点「-」删除后重新「+」添加即可")
                                .text_sm()
                                .muted();
                            ui.row().pt(4).gap(8).children(|ui| {
                                if ui.button("弹出系统授权").primary().small().clicked() {
                                    self.perm_accessibility =
                                        macos::prompt_accessibility_permission();
                                }
                                if ui.button("打开辅助功能设置").small().clicked() {
                                    macos::open_privacy_settings(macos::PrivacyPane::Accessibility);
                                }
                            });
                        });

                    ui.column()
                        .w_fill()
                        .p(14)
                        .gap(6)
                        .bg_muted()
                        .rounded(10)
                        .children(|ui| {
                            ui.row().w_fill().items_center().gap(8).children(|ui| {
                                ui.heading("2. 屏幕录制（用于 ⌥S 截图翻译）");
                                ui.spacer();
                                if self.perm_screen_recording {
                                    ui.badge("已授权 ✓").primary();
                                } else {
                                    ui.badge("需授权或重启");
                                }
                            });
                            ui.text("macOS 会缓存当前进程的屏幕录制状态，勾选允许后点击「重启 Helio」即刻生效。")
                                .text_sm()
                                .muted();
                            ui.row().pt(4).gap(8).children(|ui| {
                                if ui.button("请求屏幕录制权限").primary().small().clicked() {
                                    macos::request_screen_recording_prompt();
                                    macos::open_privacy_settings(macos::PrivacyPane::ScreenCapture);
                                }
                                if ui.button("重启 Helio 使生效").small().clicked() {
                                    macos::relaunch_self();
                                }
                            });
                        });

                    ui.column()
                        .w_fill()
                        .p(14)
                        .gap(6)
                        .bg_muted()
                        .rounded(10)
                        .children(|ui| {
                            ui.heading("3. 自动化 · System Events（辅助触发 ⌘C 取词）");
                            ui.text("自动备份剪贴板 → 模拟 ⌘C → 读取并立刻还原剪贴板，不会覆盖你原本复制的内容。")
                                .text_sm()
                                .muted();
                            ui.row().pt(4).gap(8).children(|ui| {
                                if ui.button("弹出系统授权框").small().clicked() {
                                    macos::trigger_automation_prompt();
                                    self.pending_toast =
                                        Some(String::from("请在系统弹窗中点击「允许」"));
                                }
                                if ui.button("打开自动化设置").ghost().small().clicked() {
                                    macos::open_privacy_settings(macos::PrivacyPane::Automation);
                                }
                            });
                        });

                    ui.column()
                        .w_fill()
                        .p(16)
                        .gap(8)
                        .bg_muted()
                        .rounded(10)
                        .children(|ui| {
                            ui.heading("本地数据与配置重置");
                            ui.text("配置、历史记录与生词本均纯本地存储在 ~/.config/helio/，不上传任何个人隐私。")
                                .text_sm()
                                .muted();
                            ui.row().pt(4).gap(8).children(|ui| {
                                if ui.button("在访达中打开配置文件夹").small().clicked() {
                                    macos::open_config_dir();
                                }
                                if ui.button("恢复全部默认设置").ghost().small().clicked() {
                                    let def = AppConfig::default();
                                    self.palette = def.palette;
                                    self.font_size = def.font_size;
                                    self.density = def.density;
                                    self.display_mode = def.display_mode;
                                    self.model = def.model;
                                    self.style = def.style;
                                    self.auto_dict_card = def.auto_dict_card;
                                    self.hide_on_close = def.hide_on_close;
                                    self.api_base = def.api_base.clone();
                                    self.api_key = def.api_key.clone();
                                    self.config = def;
                                    self.config.save();
                                    macos::set_window_opacity(1.0);
                                    macos::set_window_floating(false);
                                    macos::set_force_dock_icon(self.config.show_in_dock);
                                    selection_badge::set_enabled(self.config.auto_selection_icon);
                                    retheme = true;
                                    self.pending_toast = Some(String::from("已恢复全部默认设置"));
                                }
                            });
                        });
                }
            });

        if retheme {
            let (light, dark) = self.current_themes();
            ui.set_themes(light, dark);
            ui.set_appearance(self.palette.appearance());
            macos::apply_native_liquid_glass(
                self.config.liquid_glass,
                self.palette.appearance() == Appearance::Dark,
            );
        }
        if let Some(m) = mode_switched {
            match m {
                DisplayMode::Editorial => {
                    macos::resize_window_to(840.0, 600.0, self.config.always_on_top);
                }
                DisplayMode::Compact => {
                    macos::resize_window_to(420.0, 320.0, true);
                }
            }
        }
        if config_dirty {
            self.save_config();
        }
    }

    // =========================================================================
    // FULL PLAN 3+4 FUSED SHELL (40px Traffic-Light Strip + 56px Slim Rail + Native Blurred Liquid Glass)
    // =========================================================================
    fn render_editorial_shell(&mut self, ui: &mut Ui<'_>) {
        let lg = self.config.liquid_glass;
        let glass = glass_tokens(self.palette);

        let page_title = match self.rail_page {
            RailPage::Translate => "翻译与精读",
            RailPage::Screenshot => "截图原位翻译",
            RailPage::History => "翻译历史",
            RailPage::Vocab => "生词本",
            RailPage::Settings => "偏好设置",
        };

        ui.column().fill().children(|ui| {
            // 32px clean top drag strip matching standard 28pt macOS transparent titlebar (ZERO click interception below!)
            ui.row()
                .w_fill()
                .h(32)
                .pl(78)
                .pr(14)
                .gap(6)
                .items_center()
                .children(|ui| {
                    ui.text("Helio").text_sm().font_semibold().muted();
                    ui.text("·").text_sm().muted();
                    ui.text(page_title).text_sm().muted();
                });

            ui.row().fill().children(|ui| {
                // Slim 56px sky-blue icon rail
                self.render_icon_rail(ui);

                // Right: ONE floating frosted glass / porcelain paper sheet framed cleanly by live macOS blur
                ui.column().fill().pb(10).pr(10).children(|ui| {
                    let sheet = ui.column().fill();
                    let sheet = if lg {
                        sheet
                            .bg(glass.sheet_bg)
                            .rounded(18)
                            .border(1.2, glass.sheet_rim)
                            .shadow(24, 6, glass.sheet_shadow)
                    } else {
                        sheet.bg_surface().rounded(14).bordered().shadow_sm()
                    };
                    sheet.children(|ui| match self.rail_page {
                        RailPage::Translate => self.render_translate_page(ui),
                        RailPage::Screenshot => self.render_screenshot_page(ui),
                        RailPage::History => self.render_history_page(ui),
                        RailPage::Vocab => self.render_vocab_page(ui),
                        RailPage::Settings => self.render_settings_page(ui),
                    });
                });
            });
        });
    }

    // =========================================================================
    // COMPACT FLOATING BUBBLE 2.0 (Tonal Layering · Zero Rigid Table Lines)
    // =========================================================================
    fn render_compact_shell(&mut self, ui: &mut Ui<'_>) {
        let theme = ui.theme();
        let starred = self.vocab.contains(self.source.trim());

        ui.column().fill().bg_surface().children(|ui| {
            // Soft palette-tinted header strip (Sky / Mist / Mint / Paper / Midnight) with mini mascot
            ui.row()
                .w_fill()
                .h(40)
                .px(12)
                .bg(theme.background)
                .items_center()
                .gap(4)
                .children(|ui| {
                    if let Some(icon) = &self.app_icon {
                        ui.image(icon).size(18.0, 18.0);
                    }
                    self.render_lang_source_btn(ui);
                    if ui
                        .button("互换")
                        .icon(IconName::ArrowLeftRight)
                        .icon_only()
                        .ghost()
                        .small()
                        .tooltip("互换源语言与目标语言")
                        .clicked()
                    {
                        self.swap_languages();
                    }
                    self.render_lang_target_btn(ui);

                    ui.spacer();

                    let pin_btn = if self.config.always_on_top {
                        ui.button("已钉住")
                            .icon(IconName::Pin)
                            .icon_only()
                            .primary()
                            .small()
                            .tooltip("已钉住置顶（取消后点外部自动收起）")
                    } else {
                        ui.button("钉住")
                            .icon(IconName::Pin)
                            .icon_only()
                            .ghost()
                            .small()
                            .tooltip("钉住悬浮窗（点击外部不自动收起）")
                    };
                    if pin_btn.clicked() {
                        self.config.always_on_top = !self.config.always_on_top;
                        macos::set_window_floating(true);
                        macos::set_compact_auto_dismiss(!self.config.always_on_top);
                        self.save_config();
                        self.pending_toast = Some(if self.config.always_on_top {
                            String::from("已钉住气泡（点击外部不收起）")
                        } else {
                            String::from("已取消钉住（点击外部自动收起）")
                        });
                    }

                    if self.dict_card.is_none() {
                        let btn = if self.gloss_open {
                            ui.button("逐词")
                                .primary()
                                .small()
                                .loading(self.gloss_loading)
                        } else {
                            ui.button("逐词").ghost().small()
                        };
                        if btn.clicked() {
                            self.gloss_open = !self.gloss_open;
                            if self.gloss_open {
                                self.start_gloss();
                            }
                        }
                    }

                    if ui
                        .button("展开")
                        .icon(IconName::Expand)
                        .icon_only()
                        .ghost()
                        .small()
                        .tooltip("展开完整精读视图")
                        .clicked()
                    {
                        self.enter_editorial();
                    }
                });

            // Single subtle divider separating tinted header from clean floating white body
            ui.separator();

            // Main content area: inset tonal source pill + crisp hero translation (ZERO extra lines!)
            ui.scroll()
                .fill()
                .px(16)
                .pt(12)
                .pb(6)
                .gap(10)
                .children(|ui| {
                    let inline_compact_gloss = self.gloss_open
                        && !self.gloss_items.is_empty()
                        && self.dict_card.is_none();
                    let preview = self.source.trim().replace('\n', " ");

                    if inline_compact_gloss {
                        ui.column()
                            .w_fill()
                            .px(10)
                            .py(8)
                            .bg_muted()
                            .rounded(9)
                            .children(|ui| {
                                self.render_inline_source_gloss(ui, true);
                            });
                    } else if !preview.is_empty() {
                        ui.row()
                            .w_fill()
                            .pl(10)
                            .pr(4)
                            .py(4)
                            .bg_muted()
                            .rounded(8)
                            .items_center()
                            .gap(6)
                            .children(|ui| {
                                ui.text(&preview).text_sm().muted().truncate();
                                ui.spacer();
                                if ui
                                    .button("朗读原文")
                                    .icon(IconName::Volume)
                                    .icon_only()
                                    .ghost()
                                    .small()
                                    .tooltip("离线朗读原文")
                                    .clicked()
                                {
                                    self.speak(&self.source);
                                }
                            });
                    }

                    ui.column().w_fill().px(2).gap(10).children(|ui| {
                        if self.gloss_open && self.dict_card.is_none() {
                            if self.gloss_loading {
                                ui.text("正在解析逐词高亮…").text_sm().muted();
                            } else if self.gloss_error.is_some() {
                                let danger = ui.theme().danger;
                                ui.row().w_fill().items_center().gap(6).children(|ui| {
                                    ui.text("逐词解析失败").text_sm().text_color(danger);
                                    ui.spacer();
                                    if ui.button("重试逐词").ghost().small().clicked() {
                                        self.start_gloss();
                                    }
                                });
                            }
                        }
                        self.render_hero_translation(ui);
                    });
                });

            // Clean borderless floating action footer with crisp vector icons & confident Copy CTA
            ui.row()
                .w_fill()
                .h(40)
                .px(12)
                .pb(4)
                .items_center()
                .gap(4)
                .children(|ui| {
                    let star_btn = if starred {
                        ui.button("已收藏")
                            .icon(IconName::Star)
                            .icon_only()
                            .primary()
                            .small()
                            .tooltip("从生词本移除")
                    } else {
                        ui.button("收藏")
                            .icon(IconName::Star)
                            .icon_only()
                            .ghost()
                            .small()
                            .tooltip("收藏到生词本")
                    };
                    if star_btn.clicked() {
                        self.toggle_star_current();
                    }

                    if !self.result.trim().is_empty() {
                        if ui
                            .button("朗读译文")
                            .icon(IconName::Volume)
                            .icon_only()
                            .ghost()
                            .small()
                            .tooltip("离线朗读译文")
                            .clicked()
                        {
                            self.speak(&self.result);
                        }
                    }

                    if ui
                        .button("替换")
                        .icon(IconName::Replace)
                        .ghost()
                        .small()
                        .tooltip("将译文直接粘贴替换原应用选中文本")
                        .clicked()
                    {
                        if !self.result.trim().is_empty() {
                            macos::replace_selection_with_text(&self.result);
                        }
                    }

                    let more = ui
                        .button("更多")
                        .icon(IconName::More)
                        .icon_only()
                        .ghost()
                        .small()
                        .tooltip("更多操作")
                        .response();
                    ui.dropdown_menu(&more).children(|ui| {
                        if ui
                            .menu_item("从剪贴板翻译")
                            .icon(IconName::Clipboard)
                            .clicked()
                        {
                            if let Some(txt) = macos::read_clipboard_text() {
                                self.source = txt;
                                self.start_translation();
                            }
                        }
                        if ui
                            .menu_item("截图原位翻译 (⌥S)")
                            .icon(IconName::Crop)
                            .clicked()
                        {
                            self.enter_editorial();
                            self.trigger_screenshot_capture();
                        }
                        if ui
                            .menu_item("重新翻译")
                            .icon(IconName::Refresh)
                            .clicked()
                        {
                            self.start_translation();
                        }
                    });

                    ui.spacer();

                    if ui
                        .button("复制")
                        .icon(IconName::Copy)
                        .small()
                        .tooltip("复制译文 (⌘⇧C)")
                        .clicked()
                    {
                        if !self.result.trim().is_empty() {
                            ui.copy_text(&self.result);
                            self.pending_toast = Some(String::from("已复制译文"));
                        }
                    }
                });
        });
    }

    fn handle_shortcuts(&mut self, ui: &mut Ui<'_>) {
        // ⌘Return: translate immediately (page-aware so Screenshot page never triggers text translation)
        if ui.shortcut_pressed(Shortcut::command(Key::Enter)) {
            if self.display_mode == DisplayMode::Compact || self.rail_page == RailPage::Translate {
                self.start_translation();
            } else if self.rail_page == RailPage::Screenshot && self.shot.orig_png.is_some() {
                self.retranslate_current_screenshot();
            }
        }
        // ⌘⇧C: quick copy translation (page-aware between Text and Screenshot)
        if ui.shortcut_pressed(Shortcut::command('c').shift()) {
            let on_shot = self.display_mode == DisplayMode::Editorial
                && self.rail_page == RailPage::Screenshot;
            if on_shot {
                if !self.shot.result.trim().is_empty() {
                    ui.copy_text(&self.shot.result);
                    self.pending_toast = Some(String::from("已复制截图译文 (⌘⇧C)"));
                }
            } else if !self.result.trim().is_empty() {
                ui.copy_text(&self.result);
                self.pending_toast = Some(String::from("已复制译文 (⌘⇧C)"));
            }
        }
        // ⌘1..⌘4 & ⌘,: switch rail pages cleanly
        if ui.shortcut_pressed(Shortcut::command('1')) {
            self.enter_editorial();
            self.rail_page = RailPage::Translate;
        } else if ui.shortcut_pressed(Shortcut::command('2')) {
            self.enter_editorial();
            self.rail_page = RailPage::Screenshot;
        } else if ui.shortcut_pressed(Shortcut::command('3')) {
            self.enter_editorial();
            self.rail_page = RailPage::History;
        } else if ui.shortcut_pressed(Shortcut::command('4')) {
            self.enter_editorial();
            self.rail_page = RailPage::Vocab;
        } else if ui.shortcut_pressed(Shortcut::command(',')) {
            self.refresh_permissions();
            self.enter_editorial();
            self.rail_page = RailPage::Settings;
        }
        // Esc: hide Compact floating popover to background immediately (or exit editing/constraints)
        if ui.shortcut_pressed(Shortcut::new(Key::Escape)) {
            if self.display_mode == DisplayMode::Compact && self.hide_on_close {
                macos::hide_windows_to_background();
            } else if self.source_editing {
                self.source_editing = false;
            } else if self.constraints_open {
                self.constraints_open = false;
            }
        }
    }
}

impl App for HelioApp {
    fn ui(&mut self, ui: &mut Ui<'_>) {
        if !self.waker_bound {
            self.bridge.set_waker(ui.waker());
            self.waker_bound = true;
        }
        if self.tray.is_none() {
            self.tray = HelioTray::init(self.bridge.clone());
            selection_badge::init(self.bridge.clone(), self.config.auto_selection_icon);
            macos::schedule_startup_memory_trim();
        }
        if !self.titlebar_applied {
            let is_compact = self.display_mode == DisplayMode::Compact;
            macos::set_compact_window_chrome(is_compact);
            macos::set_force_dock_icon(self.config.show_in_dock);
            if !is_compact {
                macos::set_dock_icon_visible(true);
            }
            macos::apply_unified_titlebar();
            macos::apply_native_liquid_glass(
                self.config.liquid_glass,
                self.palette.appearance() == Appearance::Dark,
            );
            macos::set_window_opacity(self.config.window_opacity);
            self.titlebar_applied = true;
        }
        if !self.floating_applied {
            if self.display_mode == DisplayMode::Compact {
                macos::set_compact_window_chrome(true);
                macos::mark_compact_shown();
                macos::set_compact_auto_dismiss(!self.config.always_on_top);
                let h = self.desired_compact_height();
                self.last_compact_height = h;
                macos::resize_window_to(396.0, h, true);
            } else if self.config.always_on_top {
                macos::set_window_floating(true);
            }
            self.floating_applied = true;
        }
        self.drain_events();
        // Auto-reclaim large screenshot image buffers after 3 min away from Screenshot page
        if self.shot.has_heavy_buffers() && !self.shot.streaming {
            let viewing_shot = self.display_mode == DisplayMode::Editorial
                && self.rail_page == RailPage::Screenshot
                && macos::is_any_window_visible();
            if viewing_shot {
                self.shot.last_activity = Some(std::time::Instant::now());
            } else if let Some(last) = self.shot.last_activity {
                if last.elapsed() >= std::time::Duration::from_secs(180) {
                    self.shot.clear_image_buffers();
                }
            }
        }
        self.sync_compact_bubble_height();
        self.handle_shortcuts(ui);

        if let Some(txt) = self.pending_auto_copy.take() {
            ui.copy_text(&txt);
            self.pending_toast = Some(String::from("已自动复制译文"));
        }
        if let Some(msg) = self.pending_toast.take() {
            ui.toast(msg);
        }

        match self.display_mode {
            DisplayMode::Editorial => self.render_editorial_shell(ui),
            DisplayMode::Compact => self.render_compact_shell(ui),
        }
    }

    fn close_requested(&mut self, _window: Window) -> bool {
        if self.hide_on_close && macos::is_any_window_visible() {
            macos::hide_windows_to_background();
            false
        } else {
            true
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn screenshot_session_defaults_are_clean_and_isolated() {
        let shot = ScreenshotSession::new();
        assert_eq!(shot.req_id, 0);
        assert_eq!(shot.target_lang, LangCode::Zh);
        let g1 = next_screenshot_capture_gen();
        let g2 = next_screenshot_capture_gen();
        assert!(g2 > g1);
        assert_eq!(current_screenshot_capture_gen(), g2);

        // Verify O(1) PNG IHDR dimension parser
        let mut fake_ihdr = Vec::new();
        fake_ihdr.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        fake_ihdr.extend_from_slice(&13u32.to_be_bytes());
        fake_ihdr.extend_from_slice(b"IHDR");
        fake_ihdr.extend_from_slice(&1440u32.to_be_bytes());
        fake_ihdr.extend_from_slice(&900u32.to_be_bytes());
        assert_eq!(png_dimensions(&fake_ihdr), Some((1440, 900)));
        assert_eq!(png_dimensions(b"not a png"), None);
        assert!(shot.orig_png.is_none());
        assert!(shot.rendered_png.is_none());
        assert!(shot.ocr_blocks.is_empty());
        assert!(shot.result.is_empty());
        assert!(!shot.streaming);
    }

    #[test]
    fn resample_rgba_area_preserves_solid_color_and_exact_dimensions() {
        // 8x4 solid opaque sky-blue image downsampled to 4x2
        let mut src = Vec::with_capacity(8 * 4 * 4);
        for _ in 0..(8 * 4) {
            src.extend_from_slice(&[56, 146, 240, 255]);
        }
        let dst = resample_rgba_area(&src, 8, 4, 4, 2);
        assert_eq!(dst.len(), 4 * 2 * 4);
        for px in dst.chunks_exact(4) {
            assert_eq!(px, &[56, 146, 240, 255]);
        }
    }
}
