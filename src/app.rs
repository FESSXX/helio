use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use cpui::{
    App, Appearance, Bitmap, CursorIcon, FileDialog, IconName, Key, Rect, Response, Shortcut,
    Style, Theme, Ui, Waker, Widget, Window,
};
use serde::{Deserialize, Serialize};
use tokio::runtime::Runtime;
use tokio::sync::Semaphore;
use tokio::task::JoinHandle;

use crate::config::{AppConfig, OcrProvider, TTS_SUPPORTED_LANGS, TranslateProvider, TtsProvider};
use crate::doc::{DocFormat, ExportMode, LoadedDocument, SegmentStatus};
use crate::history::HistoryStore;
use crate::macos;
use crate::ocr;
use crate::selection_badge;
use crate::theme::{Density, PaletteId, build_themes, glass_tokens, pos_badge_colors};
use crate::translate::{
    ClauseItem, DEFAULT_API_BASE, DictCard, GlossAnalysis, GlossItem, GlossStreamDelta, LangCode,
    ModelChoice, TranslateRequest, ZHIPU_DEFAULT_VISION_MODEL, detect_language, fetch_dict_card,
    is_single_word, smart_target_for, stream_translate, stream_translate_image, stream_word_gloss,
    test_api_connection,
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
    Doc,
    History,
    Vocab,
    Settings,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DocViewFilter {
    Bilingual,
    TargetOnly,
    ErrorsOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TtsTarget {
    Source,
    Result,
    DictWord,
    GlossWord(usize),
    GlossClause(usize),
    HistoryItem(usize),
    VocabItem(usize),
    SettingsPreviewEn,
    SettingsPreviewZh,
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

/// Events pushed from Tokio background tasks, global hotkeys, or Menu Bar tray into the UI thread.
/// Text translation events and Screenshot OCR events are strictly separated so concurrent tasks
/// can NEVER overwrite each other's results, status, errors, or saved history.
pub enum AsyncEvent {
    HotkeyGrabbedText(String),
    HotkeyDirectReplace(String),
    DirectReplaceFinished {
        source: String,
        target_label: String,
        translated: String,
    },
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
    GlossWordDelta { req_id: u64, item: GlossItem },
    GlossClauseDelta { req_id: u64, clause: ClauseItem },
    GlossProgress {
        req_id: u64,
        current: usize,
        total: usize,
    },
    GlossFinished {
        req_id: u64,
        source_text: String,
        target_lang: LangCode,
        analysis: GlossAnalysis,
    },
    GlossError { req_id: u64, message: String },
    // --- Screenshot OCR Trigger Events (routed cleanly into unified Translate workspace) ---
    ScreenshotCaptured { capture_gen: u64, png_bytes: Vec<u8> },
    ScreenshotCancelled { capture_gen: u64, message: String },
    OcrSourceReady {
        req_id: u64,
        source_text: String,
        engine_badge: String,
    },
    // --- Document Translation Events ---
    DocLoaded {
        job_id: u64,
        doc: LoadedDocument,
    },
    DocLoadError {
        job_id: u64,
        message: String,
    },
    DocSegmentStarted {
        job_id: u64,
        seg_id: usize,
    },
    DocSegmentDone {
        job_id: u64,
        seg_id: usize,
        translated: String,
    },
    DocSegmentError {
        job_id: u64,
        seg_id: usize,
        message: String,
    },
    DocJobFinished {
        job_id: u64,
    },
    // --- General ---
    ApiTestFinished(Result<u128, String>),
    TtsState {
        req_gen: u64,
        busy: bool,
        label: String,
    },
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

fn is_cjk_char(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3000..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xAC00..=0xD7AF | 0xFF00..=0xFFEF
    )
}

/// Merge Apple Vision OCR text blocks into clean, readable lines & paragraphs:
/// - Groups fragments on the same visual line sorted left-to-right (smart CJK vs Latin spacing)
/// - Preserves paragraph breaks when vertical gaps exceed 0.75× line height
fn merge_ocr_blocks_to_text(blocks: &[macos::OcrBlock]) -> String {
    if blocks.is_empty() {
        return String::new();
    }
    let mut lines: Vec<(f64, f64, Vec<&macos::OcrBlock>)> = Vec::new();
    for b in blocks {
        let cy = b.y + b.h * 0.5;
        if let Some(line) = lines
            .iter_mut()
            .find(|(lcy, lh, _)| (cy - *lcy).abs() <= lh.min(b.h) * 0.55)
        {
            line.2.push(b);
            line.0 = (line.0 + cy) * 0.5;
            line.1 = line.1.max(b.h);
        } else {
            lines.push((cy, b.h.max(1.0), vec![b]));
        }
    }
    lines.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut out = String::new();
    let mut prev_bottom: Option<f64> = None;
    let mut prev_h: f64 = 0.0;

    for (_, lh, mut segs) in lines {
        segs.sort_by(|a, b| a.x.total_cmp(&b.x));
        let mut line_text = String::new();
        for seg in &segs {
            let piece = seg.text.trim();
            if piece.is_empty() {
                continue;
            }
            if !line_text.is_empty() {
                let prev_ch = line_text.chars().last().unwrap_or(' ');
                let next_ch = piece.chars().next().unwrap_or(' ');
                if !is_cjk_char(prev_ch) && !is_cjk_char(next_ch) {
                    line_text.push(' ');
                }
            }
            line_text.push_str(piece);
        }
        if line_text.is_empty() {
            continue;
        }
        let line_top = segs.iter().map(|s| s.y).fold(f64::INFINITY, f64::min);
        let line_bottom = segs
            .iter()
            .map(|s| s.y + s.h)
            .fold(f64::NEG_INFINITY, f64::max);
        if let Some(pb) = prev_bottom {
            let gap = line_top - pb;
            if gap > prev_h.max(lh) * 0.75 {
                out.push_str("\n\n");
            } else {
                out.push('\n');
            }
        }
        out.push_str(&line_text);
        prev_bottom = Some(line_bottom);
        prev_h = lh;
    }
    out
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

struct DocSession {
    job_id: u64,
    doc: Option<LoadedDocument>,
    loading_file: bool,
    load_error: Option<String>,
    translating: bool,
    target_lang: LangCode,
    view_filter: DocViewFilter,
    pending_export_mode: Option<ExportMode>,
    last_exported_path: Option<PathBuf>,
    active_task: Option<JoinHandle<()>>,
}

impl DocSession {
    fn new() -> Self {
        Self {
            job_id: 0,
            doc: None,
            loading_file: false,
            load_error: None,
            translating: false,
            target_lang: LangCode::Zh,
            view_filter: DocViewFilter::Bilingual,
            pending_export_mode: None,
            last_exported_path: None,
            active_task: None,
        }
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
    source_focused: bool,
    source_hovered: bool,
    source_textarea_h: f32,
    source_textarea_rows: u32,
    source_lang: LangCode,
    target_lang: LangCode,
    model: ModelChoice,
    style: TranslateStyle,
    glossary: String,
    instruction: String,
    constraints_open: bool,

    result: String,
    status: String,
    last_engine_label: String,
    error_msg: Option<String>,
    partial_interrupted: bool,
    streaming: bool,
    req_id: u64,
    active_task: Option<JoinHandle<()>>,
    active_gloss_task: Option<JoinHandle<()>>,
    direct_replace_task: Option<JoinHandle<()>>,

    // Word Dictionary Card
    dict_card: Option<DictCard>,
    dict_loading: bool,

    // In-Place Source Word-by-Word Hover/Sticky Gloss + Clause Breakdown State
    gloss_open: bool,
    gloss_loading: bool,
    gloss_progress: Option<(usize, usize)>,
    gloss_error: Option<String>,
    gloss_items: Vec<GlossItem>,
    gloss_clauses: Vec<ClauseItem>,
    gloss_source_snapshot: String,
    gloss_hover_idx: Option<usize>,
    gloss_open_idx: Option<usize>,
    gloss_cache: VecDeque<((String, LangCode), GlossAnalysis)>,
    ocr_badge: String,

    // Document translation workspace (MD / TXT / SRT / VTT / DOCX / PDF)
    doc_session: DocSession,

    // History, Vocabulary book & live permissions
    history: HistoryStore,
    history_query: String,
    vocab: VocabStore,
    vocab_query: String,
    custom_blacklist_input: String,
    api_testing: bool,
    tts_loading: bool,
    tts_req_gen: u64,
    tts_status: String,
    tts_active_target: Option<TtsTarget>,
    tts_lang_voices_open: bool,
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
            source_focused: false,
            source_hovered: false,
            source_textarea_h: 0.0,
            source_textarea_rows: 3,
            source_lang: LangCode::Auto,
            target_lang: LangCode::Zh,
            glossary: String::new(),
            instruction: String::new(),
            constraints_open: false,
            result: String::new(),
            status: String::new(),
            last_engine_label: String::new(),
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
            gloss_progress: None,
            gloss_error: None,
            gloss_items: Vec::new(),
            gloss_clauses: Vec::new(),
            gloss_source_snapshot: String::new(),
            gloss_hover_idx: None,
            gloss_open_idx: None,
            gloss_cache: VecDeque::with_capacity(16),
            ocr_badge: String::new(),
            doc_session: DocSession::new(),
            direct_replace_task: None,
            history: HistoryStore::load(),
            history_query: String::new(),
            vocab: VocabStore::load(),
            vocab_query: String::new(),
            custom_blacklist_input: String::new(),
            api_testing: false,
            tts_loading: false,
            tts_req_gen: 0,
            tts_status: String::new(),
            tts_active_target: None,
            tts_lang_voices_open: false,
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

    fn speak_target(&mut self, target: TtsTarget, text: &str, hint: Option<LangCode>) {
        self.tts_active_target = Some(target);
        tts::speak_with_lang(text, hint, &self.config, &self.rt, &self.bridge);
    }

    fn is_tts_busy(&self, target: TtsTarget) -> bool {
        self.tts_loading && self.tts_active_target == Some(target)
    }

    fn source_lang_hint(&self) -> Option<LangCode> {
        if self.source_lang == LangCode::Auto {
            None
        } else {
            Some(self.source_lang)
        }
    }

    fn gloss_lang_hint(&self) -> Option<LangCode> {
        if self.gloss_targets_translation() {
            Some(self.target_lang)
        } else {
            self.source_lang_hint()
        }
    }

    fn tts_tooltip(&self, subject: &str) -> String {
        match self.config.tts_provider {
            TtsProvider::System => format!("离线朗读{subject}"),
            TtsProvider::FishAudio => format!("Fish Audio 朗读{subject}"),
            TtsProvider::QwenTts => format!("Qwen-TTS 朗读{subject}"),
            TtsProvider::OpenAiApi => format!("云端朗读{subject}"),
            TtsProvider::Disabled => String::from("语音朗读已关闭（可在设置中开启）"),
        }
    }

    fn clause_tts_hint(&self) -> &'static str {
        match self.config.tts_provider {
            TtsProvider::System => "点击短句离线朗读",
            TtsProvider::FishAudio => "点击短句 · Fish Audio 朗读",
            TtsProvider::QwenTts => "点击短句 · Qwen-TTS 朗读",
            TtsProvider::OpenAiApi => "点击短句 · 云端朗读",
            TtsProvider::Disabled => "语音朗读已关闭",
        }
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

    /// Pure engine resolver: maps `(config, custom_api_base, custom_api_key)` to
    /// `(api_base, api_key, text_model_override, default_vision_model)`.
    /// Keeps built-in providers (including `BilibiliIndex`) strictly isolated from
    /// `CustomOpenAi`'s `api_base` and `api_key`.
    fn resolve_engine(
        cfg: &AppConfig,
        custom_api_base: &str,
        custom_api_key: &str,
    ) -> (String, String, String, String) {
        let p = cfg.translate_provider;
        match p {
            TranslateProvider::BilibiliIndex => (
                DEFAULT_API_BASE.to_string(),
                String::new(),
                String::new(),
                String::from("Index-Translate-35B-A3B"),
            ),
            TranslateProvider::GoogleFree | TranslateProvider::MyMemoryFree => (
                p.api_base_url().to_string(),
                String::new(),
                p.short_name().to_string(),
                String::from("Index-Translate-35B-A3B"),
            ),
            TranslateProvider::ZhipuFree => (
                p.api_base_url().to_string(),
                cfg.provider_key(p),
                cfg.provider_model(p),
                ZHIPU_DEFAULT_VISION_MODEL.to_string(),
            ),
            TranslateProvider::SiliconFlowFree
            | TranslateProvider::ModelScopeFree
            | TranslateProvider::BailianTokenPlan
            | TranslateProvider::GroqFree
            | TranslateProvider::GeminiFree
            | TranslateProvider::OpenRouterFree => {
                let model = cfg.provider_model(p);
                (
                    p.api_base_url().to_string(),
                    cfg.provider_key(p),
                    model.clone(),
                    model,
                )
            }
            TranslateProvider::CustomOpenAi => {
                let model = cfg.custom_model.trim().to_string();
                (
                    custom_api_base.trim().to_string(),
                    custom_api_key.trim().to_string(),
                    model.clone(),
                    model,
                )
            }
        }
    }

    /// Resolve active translation engine `(api_base, api_key, text_model_override, default_vision_model)`
    /// based on `self.config.translate_provider`.
    fn active_engine(&self) -> (String, String, String, String) {
        Self::resolve_engine(&self.config, &self.api_base, &self.api_key)
    }

    fn provider_short_tag(p: TranslateProvider) -> &'static str {
        match p {
            TranslateProvider::BilibiliIndex => "B站",
            TranslateProvider::GoogleFree => "Google",
            TranslateProvider::MyMemoryFree => "MyMemory",
            TranslateProvider::ZhipuFree => "智谱",
            TranslateProvider::SiliconFlowFree => "硅基",
            TranslateProvider::ModelScopeFree => "魔搭",
            TranslateProvider::BailianTokenPlan => "百炼",
            TranslateProvider::GroqFree => "Groq",
            TranslateProvider::GeminiFree => "Gemini",
            TranslateProvider::OpenRouterFree => "OpenRouter",
            TranslateProvider::CustomOpenAi => "自定义",
        }
    }

    /// Shorten a raw model ID for clean inline pill display (e.g. `vendor/deepseek-v4.1-flash` -> `deepseek-v4.1-flash`).
    fn compact_model_name(raw: &str, max_chars: usize) -> String {
        let trimmed = raw.trim();
        let clean = trimmed
            .strip_prefix("Index-Translate-")
            .map(|s| s.strip_suffix("-A3B").unwrap_or(s))
            .unwrap_or_else(|| trimmed.rsplit('/').next().unwrap_or(trimmed));
        let count = clean.chars().count();
        if count <= max_chars || max_chars <= 1 {
            clean.to_string()
        } else {
            let prefix: String = clean.chars().take(max_chars - 1).collect();
            format!("{prefix}…")
        }
    }

    fn is_provider_configured(&self, p: TranslateProvider) -> bool {
        match p {
            TranslateProvider::BilibiliIndex
            | TranslateProvider::GoogleFree
            | TranslateProvider::MyMemoryFree => true,
            TranslateProvider::CustomOpenAi => !self.api_base.trim().is_empty(),
            _ => !self.config.provider_key(p).is_empty(),
        }
    }

    fn format_engine_pill_label(
        cfg: &AppConfig,
        model: ModelChoice,
        custom_base: &str,
        compact: bool,
    ) -> String {
        let p = cfg.translate_provider;
        match p {
            TranslateProvider::BilibiliIndex => {
                let tier = match model {
                    ModelChoice::Auto => "智能",
                    ModelChoice::Fast2B => "2B",
                    ModelChoice::Balanced9B => "9B",
                    ModelChoice::Flagship35B => "35B",
                };
                if compact {
                    format!("B站·{tier}")
                } else {
                    format!("B站 · {tier}")
                }
            }
            TranslateProvider::GoogleFree => {
                if compact {
                    String::from("Google")
                } else {
                    String::from("Google 翻译")
                }
            }
            TranslateProvider::MyMemoryFree => String::from("MyMemory"),
            TranslateProvider::ZhipuFree
            | TranslateProvider::SiliconFlowFree
            | TranslateProvider::ModelScopeFree
            | TranslateProvider::BailianTokenPlan
            | TranslateProvider::GroqFree
            | TranslateProvider::GeminiFree
            | TranslateProvider::OpenRouterFree => {
                let tag = Self::provider_short_tag(p);
                if compact {
                    tag.to_string()
                } else {
                    let m = Self::compact_model_name(&cfg.provider_model(p), 16);
                    format!("{tag} · {m}")
                }
            }
            TranslateProvider::CustomOpenAi => {
                if custom_base.trim().is_empty() {
                    String::from("自定义(未配)")
                } else if !cfg.custom_model.trim().is_empty() {
                    if compact {
                        Self::compact_model_name(&cfg.custom_model, 12)
                    } else {
                        format!(
                            "自定义 · {}",
                            Self::compact_model_name(&cfg.custom_model, 18)
                        )
                    }
                } else if compact {
                    String::from("自定义")
                } else {
                    String::from("自定义 OpenAI")
                }
            }
        }
    }

    /// Exact post-resolution badge shown during and after a translation (e.g. `B站 · 35B`, `自定义 · deepseek-v4.1-flash`).
    fn format_resolved_engine_badge(cfg: &AppConfig, resolved_model: &str) -> String {
        let p = cfg.translate_provider;
        match p {
            TranslateProvider::BilibiliIndex => {
                format!("B站 · {}", Self::compact_model_name(resolved_model, 16))
            }
            TranslateProvider::GoogleFree => String::from("Google 翻译"),
            TranslateProvider::MyMemoryFree => String::from("MyMemory"),
            TranslateProvider::ZhipuFree
            | TranslateProvider::SiliconFlowFree
            | TranslateProvider::ModelScopeFree
            | TranslateProvider::BailianTokenPlan
            | TranslateProvider::GroqFree
            | TranslateProvider::GeminiFree
            | TranslateProvider::OpenRouterFree => {
                format!(
                    "{} · {}",
                    Self::provider_short_tag(p),
                    Self::compact_model_name(resolved_model, 24)
                )
            }
            TranslateProvider::CustomOpenAi => {
                let m = resolved_model.trim();
                if m.is_empty() {
                    String::from("自定义 OpenAI")
                } else {
                    format!("自定义 · {}", Self::compact_model_name(m, 24))
                }
            }
        }
    }

    fn active_engine_pill_label(&self, compact: bool) -> String {
        Self::format_engine_pill_label(&self.config, self.model, &self.api_base, compact)
    }

    fn active_engine_summary_line(&self) -> String {
        let p = self.config.translate_provider;
        let (base, _, model_override, _) = self.active_engine();
        let model_desc = match p {
            TranslateProvider::BilibiliIndex => match self.model {
                ModelChoice::Auto => String::from("智能分流 (2B/35B)"),
                ModelChoice::Fast2B => String::from("Index-Translate-2B"),
                ModelChoice::Balanced9B => String::from("Index-Translate-9B"),
                ModelChoice::Flagship35B => String::from("Index-Translate-35B-A3B"),
            },
            TranslateProvider::GoogleFree | TranslateProvider::MyMemoryFree => {
                String::from("内置免 Key 直连")
            }
            _ if !model_override.is_empty() => model_override,
            _ => String::from("默认模型"),
        };
        let endpoint = if base.is_empty() {
            String::from("未填写端点")
        } else {
            base
        };
        format!("{} · {}  →  {}", p.short_name(), model_desc, endpoint)
    }

    fn active_engine_tooltip(&self) -> String {
        format!(
            "当前引擎：{}\n点击一键切换引擎或模型",
            self.active_engine_summary_line()
        )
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
        self.gloss_loading = false;
        self.gloss_progress = None;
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
        let engine_badge = Self::format_resolved_engine_badge(&self.config, &chosen_model);
        self.last_engine_label = engine_badge.clone();
        self.status = format!("{engine_badge} · 翻译中…");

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
        // Run streaming gloss in parallel when glossing foreign source text!
        // Defer until `TextStreamFinished` when:
        // 1. Translating Chinese -> Foreign (ZH->EN/JA/...), because gloss should analyze the
        //    foreign translation (`self.result`) with Chinese definitions & phonetics!
        // 2. ZhipuFree (strict 1-concurrency free tier).
        if self.gloss_open
            && !self.gloss_targets_translation()
            && self.config.translate_provider != TranslateProvider::ZhipuFree
        {
            self.start_gloss();
        }
    }

    /// Resolve which text Intensive Study ("精读拆解") should break down and which language
    /// its gloss definitions should be written in:
    /// - Chinese -> Foreign (e.g. ZH->EN/JA): study the **foreign translation** with **Chinese** explanations
    ///   & foreign phonetics/readings so users learn the English/Japanese vocabulary instead of Chinese!
    /// - Foreign -> Chinese (or Foreign -> Foreign): study the **source text** with `target_lang` explanations.
    fn resolve_gloss_subject(
        source: &str,
        result: &str,
        source_lang: LangCode,
        target_lang: LangCode,
    ) -> (String, LangCode, bool) {
        let src_trimmed = source.trim();
        let eff_src = if source_lang == LangCode::Auto {
            detect_language(src_trimmed)
        } else {
            source_lang
        };
        if eff_src == LangCode::Zh && target_lang != LangCode::Zh {
            (result.trim().to_string(), LangCode::Zh, true)
        } else {
            (src_trimmed.to_string(), target_lang, false)
        }
    }

    fn gloss_targets_translation(&self) -> bool {
        let src_trimmed = self.source.trim();
        if src_trimmed.is_empty() {
            return false;
        }
        let eff_src = if self.source_lang == LangCode::Auto {
            detect_language(src_trimmed)
        } else {
            self.source_lang
        };
        eff_src == LangCode::Zh && self.target_lang != LangCode::Zh
    }

    fn start_gloss(&mut self) {
        let (text, explain_lang, uses_translation) = Self::resolve_gloss_subject(
            &self.source,
            &self.result,
            self.source_lang,
            self.target_lang,
        );
        if text.is_empty()
            || (uses_translation && self.streaming)
            || (self.gloss_source_snapshot == text
                && self.gloss_error.is_none()
                && !self.gloss_items.is_empty())
        {
            return;
        }
        // Instant 0ms hit from 16-entry in-memory LRU gloss cache
        if let Some(pos) = self
            .gloss_cache
            .iter()
            .position(|((k, lang), _)| *lang == explain_lang && k == &text)
        {
            if let Some(entry) = self.gloss_cache.remove(pos) {
                let analysis = entry.1.clone();
                self.gloss_cache.push_front(entry);
                self.gloss_loading = false;
                self.gloss_progress = None;
                self.gloss_error = None;
                self.gloss_source_snapshot = text;
                self.gloss_items = analysis.words;
                self.gloss_clauses = analysis.clauses;
                self.gloss_hover_idx = None;
                self.gloss_open_idx = None;
                return;
            }
        }
        if let Some(handle) = self.active_gloss_task.take() {
            handle.abort();
        }
        self.gloss_loading = true;
        self.gloss_progress = None;
        self.gloss_error = None;
        self.gloss_items.clear();
        self.gloss_clauses.clear();
        self.gloss_hover_idx = None;
        self.gloss_open_idx = None;
        self.gloss_source_snapshot = text.clone();

        let req_id = self.req_id;
        let (api_base, api_key, model_override, _) = self.active_engine();
        let bridge = self.bridge.clone();

        self.active_gloss_task = Some(self.rt.spawn(async move {
            let b_delta = bridge.clone();
            match stream_word_gloss(
                &api_base,
                &api_key,
                &model_override,
                &text,
                explain_lang,
                move |delta| match delta {
                    GlossStreamDelta::Word(item) => {
                        b_delta.push(AsyncEvent::GlossWordDelta { req_id, item });
                    }
                    GlossStreamDelta::Clause(clause) => {
                        b_delta.push(AsyncEvent::GlossClauseDelta { req_id, clause });
                    }
                    GlossStreamDelta::Progress { current, total } => {
                        b_delta.push(AsyncEvent::GlossProgress {
                            req_id,
                            current,
                            total,
                        });
                    }
                },
            )
            .await
            {
                Ok(analysis) => bridge.push(AsyncEvent::GlossFinished {
                    req_id,
                    source_text: text,
                    target_lang: explain_lang,
                    analysis,
                }),
                Err(message) => bridge.push(AsyncEvent::GlossError { req_id, message }),
            }
        }));
    }

    fn trigger_screenshot_capture(&mut self) {
        self.rail_page = RailPage::Translate;
        let capture_gen = next_screenshot_capture_gen();
        self.status = String::from("框选区域中…");
        self.error_msg = None;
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

    /// Unified Screenshot OCR → Full-Context Translation right inside the main Translate workspace!
    /// Bumps `self.req_id` & aborts any previous task so `⌥D` selection and `⌥S` screenshot never
    /// clobber or interleave; drops PNG bytes immediately after OCR for zero image RAM retention.
    fn start_image_translation(&mut self, png_bytes: Vec<u8>) {
        if let Some(handle) = self.active_task.take() {
            handle.abort();
        }
        if let Some(handle) = self.active_gloss_task.take() {
            handle.abort();
        }
        self.rail_page = RailPage::Translate;
        self.req_id += 1;
        let req_id = self.req_id;

        self.source.clear();
        self.result.clear();
        self.dict_card = None;
        self.dict_loading = false;
        self.gloss_items.clear();
        self.gloss_clauses.clear();
        self.gloss_source_snapshot.clear();
        self.gloss_hover_idx = None;
        self.gloss_open_idx = None;
        self.gloss_loading = false;
        self.gloss_progress = None;
        self.gloss_error = None;
        self.ocr_badge.clear();
        self.error_msg = None;
        self.partial_interrupted = false;
        self.streaming = true;

        let ocr_provider = self.config.ocr_provider;
        self.last_engine_label = self.active_engine_pill_label(false);
        self.status = match ocr_provider {
            OcrProvider::Auto | OcrProvider::SystemNative => String::from("正在高精度识别截图文字…"),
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
        let source_lang = self.source_lang;
        let preferred_target = self.target_lang;
        let model = self.model;
        let instruction = self.effective_instruction();
        let glossary = self.config.merged_glossary(&self.glossary);
        let bridge = self.bridge.clone();

        self.active_task = Some(self.rt.spawn(async move {
            // Pipeline 1 (OS-native accurate OCR): Apple Vision / Windows WinRT / Linux Tesseract
            if ocr_provider != OcrProvider::VisionLlm {
                let t_ocr = std::time::Instant::now();
                let ocr_res = {
                    let bytes_clone = png_bytes.clone();
                    tokio::task::spawn_blocking(move || ocr::run_system_native_ocr(&bytes_clone))
                        .await
                        .unwrap_or_else(|e| Err(format!("OCR 线程异常: {e}")))
                };
                let ocr_ms = t_ocr.elapsed().as_millis();

                let extracted = match ocr_res {
                    Ok(ocr::NativeOcrOutcome::PositionedBlocks(blocks)) if !blocks.is_empty() => {
                        Ok(merge_ocr_blocks_to_text(&blocks))
                    }
                    Ok(ocr::NativeOcrOutcome::PlainText(plain)) if !plain.trim().is_empty() => {
                        Ok(plain.trim().to_string())
                    }
                    Err(e) => Err(format!("原生离线 OCR 失败：{e}")),
                    _ => Err(String::from("系统原生 OCR 未识别到文字")),
                };

                match extracted {
                    Ok(source_text) if !source_text.trim().is_empty() => {
                        drop(png_bytes);
                        macos::trim_idle_memory();

                        bridge.push(AsyncEvent::OcrSourceReady {
                            req_id,
                            source_text: source_text.clone(),
                            engine_badge: format!(
                                "{} · {}ms",
                                ocr::system_ocr_short_label(),
                                ocr_ms
                            ),
                        });

                        let effective_target =
                            smart_target_for(&source_text, preferred_target, source_lang);
                        let target_label = effective_target.short_label().to_string();
                        let source_snapshot = source_text.clone();
                        let req = TranslateRequest {
                            api_base,
                            api_key,
                            model_override,
                            text: source_text,
                            source_lang,
                            target_lang: effective_target,
                            model,
                            glossary,
                            instruction,
                        };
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
                            Err(message) => {
                                bridge.push(AsyncEvent::TextStreamError { req_id, message })
                            }
                        }
                        return;
                    }
                    Err(err_msg) if ocr_provider == OcrProvider::SystemNative => {
                        drop(png_bytes);
                        macos::trim_idle_memory();
                        bridge.push(AsyncEvent::TextStreamError {
                            req_id,
                            message: err_msg,
                        });
                        return;
                    }
                    _ => {}
                }
            }

            // Pipeline 2 (Vision LLM fallback / explicit VisionLlm mode)
            bridge.push(AsyncEvent::OcrSourceReady {
                req_id,
                source_text: String::new(),
                engine_badge: format!("视觉模型 · {}", ocr_model),
            });
            let target_label = preferred_target.short_label().to_string();
            let b_chunk = bridge.clone();
            let outcome = stream_translate_image(
                ocr_api_base,
                ocr_api_key,
                ocr_model,
                &png_bytes,
                preferred_target,
                move |delta| {
                    b_chunk.push(AsyncEvent::TextStreamChunk {
                        req_id,
                        delta: delta.to_string(),
                    });
                },
            )
            .await;
            drop(png_bytes);
            macos::trim_idle_memory();

            match outcome {
                Ok(final_text) => bridge.push(AsyncEvent::TextStreamFinished {
                    req_id,
                    source_snapshot: String::from("[截图识别]"),
                    target_label,
                    final_text,
                }),
                Err(message) => bridge.push(AsyncEvent::TextStreamError { req_id, message }),
            }
        }));
    }

    fn handle_smart_clipboard(&mut self) {
        match macos::read_clipboard_smart() {
            Some(macos::ClipboardContent::ImagePng(png_bytes)) => {
                let _ = next_screenshot_capture_gen();
                if self.display_mode == DisplayMode::Compact {
                    self.enter_editorial();
                }
                self.start_image_translation(png_bytes);
            }
            Some(macos::ClipboardContent::Text(txt)) => {
                self.source = txt;
                self.ocr_badge.clear();
                self.start_translation();
            }
            None => {
                self.pending_toast = Some(String::from("剪贴板中暂无文字或图片"));
            }
        }
    }

    fn start_direct_replace(&mut self, text: String) {
        let trimmed = text.trim().to_string();
        if trimmed.is_empty() {
            return;
        }
        if let Some(handle) = self.direct_replace_task.take() {
            handle.abort();
        }
        let target_lang = smart_target_for(&trimmed, self.target_lang, self.source_lang);
        let target_label = target_lang.short_label().to_string();
        let (api_base, api_key, model_override, _) = self.active_engine();
        let instruction = self.effective_instruction();
        let glossary = self.config.merged_glossary(&self.glossary);
        let model = self.model;
        let source_lang = self.source_lang;
        let bridge = self.bridge.clone();

        self.direct_replace_task = Some(self.rt.spawn(async move {
            let req = TranslateRequest {
                api_base,
                api_key,
                model_override,
                text: trimmed.clone(),
                source_lang,
                target_lang,
                model,
                glossary,
                instruction,
            };
            match stream_translate(req, |_| {}).await {
                Ok(final_text) if !final_text.trim().is_empty() => {
                    macos::paste_text_into_active_app(&final_text);
                    bridge.push(AsyncEvent::DirectReplaceFinished {
                        source: trimmed,
                        target_label,
                        translated: final_text,
                    });
                }
                Ok(_) => {}
                Err(err) => {
                    bridge.push(AsyncEvent::ToastMessage(format!("直接翻译替换失败：{err}")));
                }
            }
        }));
    }

    // =========================================================================
    // DOCUMENT TRANSLATION ORCHESTRATION (MD / TXT / SRT / VTT / DOCX / PDF)
    // =========================================================================
    fn load_document_from_path(&mut self, path: PathBuf) {
        if self.display_mode == DisplayMode::Compact {
            self.enter_editorial();
        }
        self.rail_page = RailPage::Doc;
        if let Some(t) = self.doc_session.active_task.take() {
            t.abort();
        }
        self.doc_session.job_id += 1;
        let job_id = self.doc_session.job_id;
        self.doc_session.loading_file = true;
        self.doc_session.translating = false;
        self.doc_session.load_error = None;
        self.doc_session.last_exported_path = None;
        self.doc_session.view_filter = DocViewFilter::Bilingual;

        let bridge = self.bridge.clone();
        self.rt.spawn(async move {
            let res = tokio::task::spawn_blocking(move || LoadedDocument::load(&path)).await;
            match res {
                Ok(Ok(doc)) => bridge.push(AsyncEvent::DocLoaded { job_id, doc }),
                Ok(Err(message)) => bridge.push(AsyncEvent::DocLoadError { job_id, message }),
                Err(e) => bridge.push(AsyncEvent::DocLoadError {
                    job_id,
                    message: format!("后台解析文档失败: {e}"),
                }),
            }
        });
    }

    fn stop_doc_translation(&mut self) {
        self.doc_session.job_id += 1;
        if let Some(t) = self.doc_session.active_task.take() {
            t.abort();
        }
        self.doc_session.translating = false;
        if let Some(doc) = &mut self.doc_session.doc {
            for seg in &mut doc.segments {
                if matches!(seg.status, SegmentStatus::Translating) {
                    seg.status = SegmentStatus::Pending;
                }
            }
        }
        self.pending_toast = Some(String::from("已暂停文档翻译（已译段落已保留）"));
    }

    fn start_doc_translation(&mut self, only_pending_or_error: bool) {
        let Some(doc) = &mut self.doc_session.doc else {
            return;
        };
        let doc_format = doc.format;
        if let Some(t) = self.doc_session.active_task.take() {
            t.abort();
        }

        let mut work: Vec<(usize, String)> = Vec::new();
        for seg in &mut doc.segments {
            let should_run = if only_pending_or_error {
                !matches!(seg.status, SegmentStatus::Done)
            } else {
                true
            };
            if should_run {
                seg.status = SegmentStatus::Pending;
                if !only_pending_or_error {
                    seg.translated.clear();
                }
                work.push((seg.id, seg.source.clone()));
            }
        }
        if work.is_empty() {
            self.pending_toast = Some(String::from("全部段落已完成翻译 ✓"));
            return;
        }

        self.doc_session.job_id += 1;
        let job_id = self.doc_session.job_id;
        self.doc_session.translating = true;
        self.doc_session.last_exported_path = None;

        let (api_base, api_key, model_override, _) = self.active_engine();
        let target_lang = self.doc_session.target_lang;
        let model = self.model;
        let glossary = self.config.merged_glossary(&self.glossary);
        let style_instr = self.effective_instruction();
        let doc_extra = match doc_format {
            DocFormat::Markdown => "保持 Markdown 行内格式（如 `代码`、**加粗**、[链接](url) 与表格竖线 |）完整，不要添加额外说明",
            DocFormat::Srt | DocFormat::Vtt => "作为影视字幕精准自然翻译，简练流畅，仅输出字幕译文",
            _ => "保持段落语义连贯与专业准确，直接输出译文，不要添加额外解释",
        };
        let instruction = if style_instr.is_empty() {
            doc_extra.to_string()
        } else {
            format!("{style_instr}\n{doc_extra}")
        };
        let concurrency = if self.config.translate_provider == TranslateProvider::ZhipuFree {
            1
        } else {
            3
        };
        let bridge = self.bridge.clone();

        self.doc_session.active_task = Some(self.rt.spawn(async move {
            let sem = Arc::new(Semaphore::new(concurrency));
            let mut handles = Vec::with_capacity(work.len());
            for (seg_id, source) in work {
                let Ok(permit) = sem.clone().acquire_owned().await else {
                    break;
                };
                let api_base = api_base.clone();
                let api_key = api_key.clone();
                let model_override = model_override.clone();
                let glossary = glossary.clone();
                let instruction = instruction.clone();
                let bridge = bridge.clone();

                handles.push(tokio::spawn(async move {
                    let _permit = permit;
                    bridge.push(AsyncEvent::DocSegmentStarted { job_id, seg_id });
                    let req = TranslateRequest {
                        api_base,
                        api_key,
                        model_override,
                        text: source,
                        source_lang: LangCode::Auto,
                        target_lang,
                        model,
                        glossary,
                        instruction,
                    };
                    match stream_translate(req, |_| {}).await {
                        Ok(translated) => bridge.push(AsyncEvent::DocSegmentDone {
                            job_id,
                            seg_id,
                            translated,
                        }),
                        Err(message) => bridge.push(AsyncEvent::DocSegmentError {
                            job_id,
                            seg_id,
                            message,
                        }),
                    }
                }));
            }
            for h in handles {
                let _ = h.await;
            }
            macos::trim_idle_memory();
            bridge.push(AsyncEvent::DocJobFinished { job_id });
        }));
    }

    fn retry_doc_segment(&mut self, seg_id: usize) {
        let Some(doc) = &mut self.doc_session.doc else {
            return;
        };
        let Some(seg) = doc.segments.get_mut(seg_id) else {
            return;
        };
        let source = seg.source.clone();
        seg.status = SegmentStatus::Translating;

        let job_id = self.doc_session.job_id;
        let (api_base, api_key, model_override, _) = self.active_engine();
        let target_lang = self.doc_session.target_lang;
        let model = self.model;
        let glossary = self.config.merged_glossary(&self.glossary);
        let instruction = self.effective_instruction();
        let bridge = self.bridge.clone();

        self.rt.spawn(async move {
            let req = TranslateRequest {
                api_base,
                api_key,
                model_override,
                text: source,
                source_lang: LangCode::Auto,
                target_lang,
                model,
                glossary,
                instruction,
            };
            match stream_translate(req, |_| {}).await {
                Ok(translated) => bridge.push(AsyncEvent::DocSegmentDone {
                    job_id,
                    seg_id,
                    translated,
                }),
                Err(message) => bridge.push(AsyncEvent::DocSegmentError {
                    job_id,
                    seg_id,
                    message,
                }),
            }
        });
    }

    fn drain_events(&mut self) {
        for ev in self.bridge.drain() {
            match ev {
                AsyncEvent::HotkeyGrabbedText(text) => {
                    self.source = text;
                    self.ocr_badge.clear();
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
                AsyncEvent::HotkeyDirectReplace(text) => {
                    self.start_direct_replace(text);
                }
                AsyncEvent::DirectReplaceFinished {
                    source,
                    target_label,
                    translated,
                } => {
                    self.history.record(&source, &translated, &target_label);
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
                    // Trigger deferred gloss when:
                    // - Translating Chinese -> Foreign (glosses the newly completed foreign translation!)
                    // - ZhipuFree (strict 1-concurrency free tier)
                    if self.gloss_open
                        && self.dict_card.is_none()
                        && (self.gloss_targets_translation()
                            || self.config.translate_provider == TranslateProvider::ZhipuFree)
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
                    self.last_engine_label.clear();
                    self.status.clear();
                }
                AsyncEvent::DictError { req_id, message } if req_id == self.req_id => {
                    self.dict_loading = false;
                    self.auto_dict_card = false;
                    self.error_msg = Some(format!("词典解析回退: {message}"));
                    self.start_translation();
                    self.auto_dict_card = true;
                }
                AsyncEvent::GlossWordDelta { req_id, item } if req_id == self.req_id => {
                    self.gloss_error = None;
                    self.gloss_items.push(item);
                }
                AsyncEvent::GlossClauseDelta { req_id, clause } if req_id == self.req_id => {
                    self.gloss_error = None;
                    self.gloss_clauses.push(clause);
                }
                AsyncEvent::GlossProgress {
                    req_id,
                    current,
                    total,
                } if req_id == self.req_id => {
                    self.gloss_progress = Some((current, total));
                }
                AsyncEvent::GlossFinished {
                    req_id,
                    source_text,
                    target_lang,
                    analysis,
                } if req_id == self.req_id => {
                    self.gloss_loading = false;
                    self.gloss_progress = None;
                    self.gloss_error = None;
                    if self.gloss_items.is_empty() {
                        self.gloss_items = analysis.words.clone();
                    }
                    if self.gloss_clauses.is_empty() {
                        self.gloss_clauses = analysis.clauses.clone();
                    }
                    self.gloss_cache.retain(|((k, l), _)| !(*l == target_lang && k == &source_text));
                    self.gloss_cache.push_front(((source_text, target_lang), analysis));
                    if self.gloss_cache.len() > 16 {
                        self.gloss_cache.pop_back();
                    }
                }
                AsyncEvent::GlossError { req_id, message } if req_id == self.req_id => {
                    self.gloss_loading = false;
                    self.gloss_progress = None;
                    self.gloss_error = Some(message.clone());
                    self.pending_toast = Some(format!("精读解析失败：{message}"));
                }
                // --- Screenshot OCR Trigger (unified into main Translate workspace!) ---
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
                    self.status = message;
                }
                AsyncEvent::OcrSourceReady {
                    req_id,
                    source_text,
                    engine_badge,
                } if req_id == self.req_id => {
                    self.source = source_text;
                    self.ocr_badge = engine_badge.clone();
                    if engine_badge.starts_with("视觉模型") {
                        self.last_engine_label = engine_badge;
                    }
                    self.status = format!("{} · 翻译中…", self.last_engine_label);
                    if self.config.auto_gloss {
                        self.gloss_open = true;
                    }
                    if self.gloss_open
                        && !self.gloss_targets_translation()
                        && self.config.translate_provider != TranslateProvider::ZhipuFree
                    {
                        self.start_gloss();
                    }
                }
                // --- Document Translation Events ---
                AsyncEvent::DocLoaded { job_id, doc } if job_id == self.doc_session.job_id => {
                    self.doc_session.loading_file = false;
                    self.doc_session.load_error = None;
                    let sample: String = doc
                        .segments
                        .iter()
                        .take(3)
                        .map(|s| s.source.as_str())
                        .collect::<Vec<_>>()
                        .join(" ");
                    self.doc_session.target_lang =
                        smart_target_for(&sample, self.doc_session.target_lang, LangCode::Auto);
                    let count = doc.segments.len();
                    let name = doc.file_name.clone();
                    self.doc_session.doc = Some(doc);
                    self.pending_toast = Some(format!("已载入「{name}」共 {count} 段，点击开始翻译"));
                }
                AsyncEvent::DocLoadError { job_id, message }
                    if job_id == self.doc_session.job_id =>
                {
                    self.doc_session.loading_file = false;
                    self.doc_session.load_error = Some(message);
                }
                AsyncEvent::DocSegmentStarted { job_id, seg_id }
                    if job_id == self.doc_session.job_id =>
                {
                    if let Some(doc) = &mut self.doc_session.doc {
                        if let Some(seg) = doc.segments.get_mut(seg_id) {
                            seg.status = SegmentStatus::Translating;
                        }
                    }
                }
                AsyncEvent::DocSegmentDone {
                    job_id,
                    seg_id,
                    translated,
                } if job_id == self.doc_session.job_id => {
                    if let Some(doc) = &mut self.doc_session.doc {
                        if let Some(seg) = doc.segments.get_mut(seg_id) {
                            seg.translated = translated;
                            seg.status = SegmentStatus::Done;
                        }
                    }
                }
                AsyncEvent::DocSegmentError {
                    job_id,
                    seg_id,
                    message,
                } if job_id == self.doc_session.job_id => {
                    if let Some(doc) = &mut self.doc_session.doc {
                        if let Some(seg) = doc.segments.get_mut(seg_id) {
                            seg.status = SegmentStatus::Error(message);
                        }
                    }
                }
                AsyncEvent::DocJobFinished { job_id } if job_id == self.doc_session.job_id => {
                    self.doc_session.translating = false;
                    if let Some(doc) = &self.doc_session.doc {
                        let done = doc.done_count();
                        let total = doc.segments.len();
                        let errs = doc.error_count();
                        self.pending_toast = Some(if errs == 0 {
                            format!("文档翻译完成 ✓（{done}/{total} 段）")
                        } else {
                            format!("翻译结束：{done}/{total} 段成功，{errs} 段失败可重试")
                        });
                    }
                }
                // --- General ---
                AsyncEvent::ApiTestFinished(res) => {
                    self.api_testing = false;
                    self.pending_toast = Some(match res {
                        Ok(ms) => format!("端点连接正常 ✓（响应 {ms} ms）"),
                        Err(e) => format!("测试失败：{e}"),
                    });
                }
                AsyncEvent::TtsState {
                    req_gen,
                    busy,
                    label,
                } => {
                    if req_gen >= self.tts_req_gen {
                        self.tts_req_gen = req_gen;
                        self.tts_loading = busy;
                        self.tts_status = if busy { label } else { String::new() };
                        if !busy {
                            self.tts_active_target = None;
                        }
                    }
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

    /// One-click engine & model quick switcher shared across Translate, Compact bubble, and Document pages.
    fn render_engine_switcher_btn(
        &mut self,
        ui: &mut Ui<'_>,
        compact: bool,
        auto_retranslate: bool,
    ) {
        let pill_label = self.active_engine_pill_label(compact);
        let tip = self.active_engine_tooltip();
        let cur = self.config.translate_provider;
        let trigger = ui
            .button(pill_label)
            .icon_end(IconName::ChevronDown)
            .ghost()
            .small()
            .tooltip(tip)
            .response();

        let mut switched = false;
        let mut open_engine_settings: Option<TranslateProvider> = None;

        ui.dropdown_menu(&trigger).children(|ui| {
            // Section 1: Sub-model choices for the currently active provider (1-click model switch!)
            match cur {
                TranslateProvider::BilibiliIndex => {
                    ui.menu_label("当前模型（B站 Index-Translate）");
                    for (choice, label) in ModelChoice::ALL {
                        let item_label = if self.model == choice {
                            format!("✓ {label}")
                        } else {
                            format!("   {label}")
                        };
                        if ui.menu_item(item_label).clicked() {
                            self.model = choice;
                            switched = true;
                        }
                    }
                    ui.menu_separator();
                }
                p if p.is_free_with_key() && !p.preset_models().is_empty() => {
                    ui.menu_label(format!("当前模型（{}）", p.short_name()));
                    let cur_model = self.config.provider_model(p);
                    for &preset in p.preset_models() {
                        let short = Self::compact_model_name(preset, 28);
                        let item_label = if cur_model == preset {
                            format!("✓ {short}")
                        } else {
                            format!("   {short}")
                        };
                        if ui.menu_item(item_label).clicked() {
                            *self.config.provider_model_mut(p) = preset.to_string();
                            switched = true;
                        }
                    }
                    ui.menu_separator();
                }
                _ => {}
            }

            // Section 2: Keyless zero-config engines (always ready)
            ui.menu_label("免 Key 引擎");
            for (prov, label) in TranslateProvider::KEYLESS_GROUP {
                let item_label = if cur == prov {
                    format!("✓ {label}")
                } else {
                    format!("   {label}")
                };
                if ui.menu_item(item_label).clicked() {
                    self.config.translate_provider = prov;
                    switched = true;
                }
            }

            // Section 3: Configured free-key providers + Custom OpenAI
            ui.menu_separator();
            ui.menu_label("自定义与已配密钥引擎");

            for (prov, label) in TranslateProvider::FREE_KEY_GROUP {
                if !self.is_provider_configured(prov) && cur != prov {
                    continue;
                }
                let short_m = Self::compact_model_name(&self.config.provider_model(prov), 18);
                let item_label = if cur == prov {
                    format!("✓ {label} · {short_m}")
                } else {
                    format!("   {label} · {short_m}")
                };
                if ui.menu_item(item_label).clicked() {
                    self.config.translate_provider = prov;
                    switched = true;
                }
            }

            let custom_ready = self.is_provider_configured(TranslateProvider::CustomOpenAi);
            let custom_label = if !custom_ready {
                String::from("   自定义 OpenAI（去配置…）")
            } else {
                let m = Self::compact_model_name(&self.config.custom_model, 20);
                let suffix = if m.is_empty() {
                    String::from("自定义 OpenAI")
                } else {
                    format!("自定义 OpenAI · {m}")
                };
                if cur == TranslateProvider::CustomOpenAi {
                    format!("✓ {suffix}")
                } else {
                    format!("   {suffix}")
                }
            };
            if ui.menu_item(custom_label).clicked() {
                if custom_ready {
                    self.config.translate_provider = TranslateProvider::CustomOpenAi;
                    switched = true;
                } else {
                    open_engine_settings = Some(TranslateProvider::CustomOpenAi);
                }
            }

            ui.menu_separator();
            if ui
                .menu_item("管理全部引擎与密钥…")
                .icon(IconName::Settings)
                .clicked()
            {
                open_engine_settings = Some(self.config.translate_provider);
            }
        });

        if switched {
            self.api_dirty = false;
            self.save_config();
            let now_label = self.active_engine_pill_label(false);
            self.pending_toast = Some(format!("已切换引擎：{now_label}"));
            if auto_retranslate && !self.source.trim().is_empty() {
                self.start_translation();
            }
        } else if let Some(target_prov) = open_engine_settings {
            self.config.translate_provider = target_prov;
            self.enter_editorial();
            self.rail_page = RailPage::Settings;
            self.settings_tab = SettingsTab::Engine;
        }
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
                        IconName::FileText,
                        "文档翻译 (⌘2)",
                        self.rail_page == RailPage::Doc,
                    ) {
                        self.rail_page = RailPage::Doc;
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
                    if !card.source.is_empty() {
                        ui.badge(&card.source);
                    }
                    ui.spacer();
                    let dict_busy = self.is_tts_busy(TtsTarget::DictWord);
                    if ui
                        .button(if dict_busy { "合成中…" } else { "朗读" })
                        .icon(IconName::Volume)
                        .small()
                        .loading(dict_busy)
                        .tooltip(self.tts_tooltip("单词"))
                        .clicked()
                    {
                        self.speak_target(TtsTarget::DictWord, &card.word, None);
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

                if !card.forms.is_empty() {
                    ui.text(format!("词形变化：{}", card.forms))
                        .text_sm()
                        .muted();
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
                        let word_busy = self.is_tts_busy(TtsTarget::GlossWord(idx));
                        if ui
                            .button("朗读")
                            .icon(IconName::Volume)
                            .icon_only()
                            .ghost()
                            .small()
                            .loading(word_busy)
                            .tooltip(self.tts_tooltip("此词"))
                            .clicked()
                        {
                            let hint = self.gloss_lang_hint();
                            self.speak_target(TtsTarget::GlossWord(idx), &item.src, hint);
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
            self.source_lang = LangCode::Auto;
            if detect_language(&word) != LangCode::Zh {
                self.target_lang = LangCode::Zh;
            }
            self.source = word;
            self.start_translation();
        }
    }

    /// Unified "精读拆解" card grouping word-by-word interactive gloss AND clause breakdown
    /// together in ONE cohesive study block right beneath the translation.
    fn render_unified_study_section(&mut self, ui: &mut Ui<'_>, compact: bool) {
        if !self.gloss_open || self.dict_card.is_some() {
            return;
        }
        let waiting_for_translation =
            self.streaming && self.gloss_targets_translation() && !self.gloss_loading;
        if !self.gloss_loading
            && !waiting_for_translation
            && self.gloss_error.is_none()
            && self.gloss_items.is_empty()
            && self.gloss_clauses.is_empty()
        {
            return;
        }

        let is_dark = ui.theme().is_dark();
        let word_count = self.gloss_items.len();
        let clause_count = self.gloss_clauses.len();
        let clauses = self.gloss_clauses.clone();
        let pad: f32 = if compact { 10.0 } else { 14.0 };
        let mut want_retry = false;
        let study_title = if self.gloss_targets_translation() {
            format!("{}精读拆解", self.target_lang.short_label())
        } else {
            String::from("精读拆解")
        };

        ui.column()
            .w_fill()
            .p(pad)
            .gap(if compact { 8 } else { 10 })
            .bg_muted()
            .rounded(if compact { 10 } else { 12 })
            .children(|ui| {
                // Unified Card Header
                ui.row().w_fill().items_center().gap(8).children(|ui| {
                    ui.text(&study_title).text_sm().font_semibold();
                    if waiting_for_translation {
                        ui.text("等待译文完成后拆解…").text_sm().muted();
                    } else if self.gloss_loading {
                        let loading_label = match self.gloss_progress {
                            Some((cur, tot)) if tot > 1 => {
                                if word_count > 0 || clause_count > 0 {
                                    format!("解析中（第 {cur}/{tot} 段 · {word_count} 词）…")
                                } else {
                                    format!("解析中（第 {cur}/{tot} 段）…")
                                }
                            }
                            _ => {
                                if word_count > 0 {
                                    format!("解析中（{word_count} 词）…")
                                } else {
                                    String::from("解析中…")
                                }
                            }
                        };
                        ui.text(loading_label).text_sm().muted();
                    } else if let Some(ref err_msg) = self.gloss_error {
                        let danger = ui.theme().danger;
                        let brief: String = err_msg.chars().take(28).collect();
                        ui.text(format!("解析中断：{brief}")).text_sm().text_color(danger);
                    } else {
                        let meta = match (word_count, clause_count) {
                            (w, c) if w > 0 && c > 0 => format!("{w} 词 · {c} 短句"),
                            (w, 0) if w > 0 => format!("{w} 词"),
                            (0, c) if c > 0 => format!("{c} 短句"),
                            _ => String::new(),
                        };
                        if !meta.is_empty() {
                            ui.text(meta).text_sm().muted();
                        }
                    }

                    ui.spacer();

                    if self.gloss_error.is_some() {
                        if ui.button("重试").ghost().small().clicked() {
                            want_retry = true;
                        }
                    } else if !compact {
                        ui.text("悬停查词 · 点击发声").text_sm().muted();
                    }
                });

                // Part 1: Word-by-word interactive gloss chips
                if !self.gloss_items.is_empty() {
                    ui.column()
                        .w_fill()
                        .px(if compact { 9 } else { 12 })
                        .py(if compact { 7 } else { 9 })
                        .gap(6)
                        .bg_surface()
                        .rounded(9)
                        .children(|ui| {
                            if !compact {
                                ui.text("逐词释义").text_sm().muted();
                            }
                            self.render_inline_source_gloss(ui, compact);
                        });
                } else if waiting_for_translation {
                    ui.text(format!(
                        "译文生成完毕后将自动拆解{}词汇与短句…",
                        self.target_lang.short_label()
                    ))
                    .text_sm()
                    .muted();
                } else if self.gloss_loading {
                    ui.text("正在流式拆解词汇与短句…").text_sm().muted();
                }

                // Part 2: Clause / short-sentence breakdown right below in the SAME card
                if !clauses.is_empty() {
                    ui.column().w_fill().gap(6).children(|ui| {
                        if !compact {
                            ui.row().w_fill().items_center().children(|ui| {
                                ui.text("短句意群").text_sm().muted();
                                ui.spacer();
                                ui.text(self.clause_tts_hint()).text_sm().muted();
                            });
                        }

                        for (c_idx, clause) in clauses.iter().enumerate() {
                            let (role_bg, role_fg) = pos_badge_colors(&clause.role, is_dark);
                            let hover_bg = ui.theme().secondary;
                            let clause_busy = self.is_tts_busy(TtsTarget::GlossClause(c_idx));
                            let (_, resp) = ui
                                .column()
                                .w_fill()
                                .px(if compact { 9 } else { 11 })
                                .py(if compact { 6 } else { 8 })
                                .gap(3)
                                .bg_surface()
                                .rounded(9)
                                .hover(|s| s.bg(hover_bg))
                                .children_with_response(|ui| {
                                    ui.row().w_fill().items_center().gap(6).children(|ui| {
                                        if !clause.role.is_empty() {
                                            ui.row()
                                                .px(6)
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
                                        if clause_busy && !self.tts_status.is_empty() {
                                            ui.spacer();
                                            ui.text(&self.tts_status).text_sm().muted();
                                        }
                                    });
                                    ui.text(&clause.tgt).text_sm().muted();
                                });
                            if resp.hovered() {
                                ui.set_cursor(CursorIcon::Pointer);
                            }
                            if resp.clicked() {
                                let hint = self.gloss_lang_hint();
                                self.speak_target(TtsTarget::GlossClause(c_idx), &clause.src, hint);
                            }
                        }
                    });
                }
            });

        if want_retry {
            let (text, explain_lang, _) = Self::resolve_gloss_subject(
                &self.source,
                &self.result,
                self.source_lang,
                self.target_lang,
            );
            self.gloss_cache
                .retain(|((k, l), _)| !(*l == explain_lang && k == &text));
            self.gloss_source_snapshot.clear();
            self.gloss_error = None;
            self.start_gloss();
        }
    }

    // =========================================================================
    // SHEET PAGES (All live seamlessly inside ONE floating white sheet!)
    // =========================================================================
    fn render_translate_page(&mut self, ui: &mut Ui<'_>) {
        let (win_w, win_h) = ui.window_size();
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

        // Zone 1 (FIXED): Always-editable Source Input with fixed height, crisp rounded frame &
        // inner scrolling + clean single-line Action Toolbar (never wraps!)
        // Compute frame width strictly from `win_w` (never from child rect) so layout can NEVER feedback-grow,
        // and keep `box_h` strictly fixed regardless of text length so typing/pasting never jumps height!
        let theme = ui.theme();
        // Inset the inner scroll viewport strictly inside the rounded corners so its rectangular clip
        // never paints over the 4 rounded border arcs.
        let frame_pad: f32 = (theme.radius * 0.38 + 1.5).ceil().max(4.0);
        let exact_frame_w = (win_w - 66.0 - hpad * 2.0).max(200.0);
        let inner_w = (exact_frame_w - 2.0 * frame_pad).max(180.0);
        let text_measure_w = (inner_w - 22.0).max(160.0);
        let font_sz = theme.font_size;
        let chars_per_line = (text_measure_w / (font_sz * 0.98)).max(12.0);
        let fixed_rows: u32 = if win_h >= 500.0 { 4 } else { 3 };
        let mut est_lines: u32 = 0;
        let mut has_wrap = false;
        for line in self.source.split('\n') {
            let units: f32 = line
                .chars()
                .map(|c| if c.is_ascii() { 0.58 } else { 1.04 })
                .sum();
            let wrapped = (units / chars_per_line).ceil().max(1.0) as u32;
            if wrapped > 1 {
                has_wrap = true;
            }
            est_lines = est_lines.saturating_add(wrapped);
        }
        if est_lines > fixed_rows || (has_wrap && est_lines >= fixed_rows) {
            est_lines = est_lines.saturating_add(1);
        }
        let line_advance = (font_sz * 1.5).round().max(20.0);
        let inner_rows = est_lines.max(fixed_rows).min(80);
        let base_textarea_h =
            theme.control_height + (fixed_rows.saturating_sub(1) as f32) * line_advance;
        let base_clip_h = (base_textarea_h - 6.0).max(40.0);
        let est_inner_h =
            theme.control_height + (inner_rows.saturating_sub(1) as f32) * line_advance;
        let inner_textarea_h = if inner_rows == fixed_rows {
            base_textarea_h
        } else if self.source_textarea_rows == inner_rows && self.source_textarea_h > 10.0 {
            self.source_textarea_h
        } else {
            est_inner_h
        };
        // Trim 3px on each edge of inner TextInput so all 4 of its own borders + focus ring sit
        // strictly outside the clip rect; only our outer fixed frame's border & focus ring render.
        let clip_h = (inner_textarea_h - 6.0).max(base_clip_h);
        let box_h = base_clip_h + 2.0 * frame_pad;

        let frame_border = if self.source_focused {
            theme.accent
        } else if self.source_hovered {
            theme.border_strong
        } else {
            theme.border
        };
        let mut frame_style = Style::column()
            .w(exact_frame_w)
            .min_w(0)
            .h(box_h)
            .p(frame_pad)
            .rounded(theme.radius)
            .bg(theme.surface)
            .border(1, frame_border);
        if self.source_focused {
            frame_style = frame_style.ring(3, theme.ring);
        }

        ui.column()
            .w_fill()
            .px(hpad)
            .pt(14)
            .pb(12)
            .gap(10)
            .children(|ui| {
                ui.container(frame_style).children(|ui| {
                    ui.scroll().fill().children(|ui| {
                        ui.container(Style::column().w(inner_w).h(clip_h).overflow_hidden())
                            .children(|ui| {
                                ui.container(
                                    Style::column()
                                        .w(inner_w + 6.0)
                                        .offset(-3.0, -3.0),
                                )
                                .children(|ui| {
                                    let resp = ui
                                        .textarea(&mut self.source)
                                        .multiline(inner_rows)
                                        .w_fill()
                                        .placeholder("输入或粘贴原文，或在任意应用中按 ⌥D 划词抓取…")
                                        .response();
                                    self.source_focused = resp.focused();
                                    self.source_hovered = resp.hovered();
                                    if resp.rect().h > 10.0 {
                                        self.source_textarea_h = resp.rect().h;
                                        self.source_textarea_rows = inner_rows;
                                    }
                                });
                            });
                    });
                });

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
                    if ui
                        .button("截图")
                        .icon(IconName::Crop)
                        .ghost()
                        .small()
                        .tooltip("框选截图识别文字并翻译 (⌥S)")
                        .clicked()
                    {
                        self.trigger_screenshot_capture();
                    }
                    if ui
                        .button("剪贴板")
                        .icon(IconName::Clipboard)
                        .ghost()
                        .small()
                        .tooltip("智能识别剪贴板中的文字或截图图片并翻译")
                        .clicked()
                    {
                        self.handle_smart_clipboard();
                    }
                    let src_busy = self.is_tts_busy(TtsTarget::Source);
                    if ui
                        .button("朗读")
                        .icon(IconName::Volume)
                        .icon_only()
                        .ghost()
                        .small()
                        .loading(src_busy)
                        .tooltip(self.tts_tooltip("原文"))
                        .clicked()
                    {
                        let src_text = self.source.clone();
                        let hint = self.source_lang_hint();
                        self.speak_target(TtsTarget::Source, &src_text, hint);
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
                        self.gloss_progress = None;
                        self.gloss_error = None;
                        self.partial_interrupted = false;
                        self.source.clear();
                        self.result.clear();
                        self.ocr_badge.clear();
                        self.dict_card = None;
                        self.gloss_items.clear();
                        self.gloss_clauses.clear();
                        self.gloss_hover_idx = None;
                        self.gloss_open_idx = None;
                        self.error_msg = None;
                        self.last_engine_label.clear();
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

                    ui.spacer();

                    if self.is_tts_busy(TtsTarget::Source) && !self.tts_status.is_empty() && !narrow
                    {
                        ui.badge(&self.tts_status);
                    }

                    self.render_engine_switcher_btn(ui, narrow, true);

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

        // Zone 2 (ONLY THIS SCROLLS): Editorial Translation + Unified "精读拆解" (逐词 + 短句)
        ui.scroll()
            .fill()
            .px(hpad)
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
                        } else if !self.last_engine_label.is_empty() && self.dict_card.is_none() {
                            ui.badge(&self.last_engine_label);
                        }
                        if !self.ocr_badge.is_empty() && !narrow {
                            ui.badge(&self.ocr_badge);
                        }
                        ui.spacer();
                        if !self.result.trim().is_empty() {
                            let res_busy = self.is_tts_busy(TtsTarget::Result);
                            if res_busy && !self.tts_status.is_empty() {
                                ui.text(&self.tts_status).text_sm().muted();
                            }
                            if ui
                                .button("朗读译文")
                                .icon(IconName::Volume)
                                .icon_only()
                                .ghost()
                                .small()
                                .loading(res_busy)
                                .tooltip(self.tts_tooltip("译文"))
                                .clicked()
                            {
                                let res_text = self.result.clone();
                                let tgt = self.target_lang;
                                self.speak_target(TtsTarget::Result, &res_text, Some(tgt));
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

                // Unified Study Card: Word-by-Word Interactive Gloss + Clause Breakdown in ONE block
                self.render_unified_study_section(ui, false);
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
                        if self.gloss_open { "收起拆解" } else { "精读" }
                    } else if self.gloss_open {
                        "收起精读拆解"
                    } else {
                        "精读拆解（逐词·短句）"
                    };
                    let g_btn = if self.gloss_open {
                        ui.button(g_label).primary().small().loading(self.gloss_loading)
                    } else {
                        ui.button(g_label).small()
                    };
                    if g_btn.clicked() {
                        self.gloss_open = !self.gloss_open;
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

    fn render_doc_lang_target_btn(&mut self, ui: &mut Ui<'_>) {
        let trigger = ui
            .button(self.doc_session.target_lang.short_label())
            .icon_end(IconName::ChevronDown)
            .ghost()
            .small()
            .response();
        ui.dropdown_menu(&trigger).children(|ui| {
            for (code, name) in LangCode::TARGET_OPTIONS {
                let item_label = if self.doc_session.target_lang == code {
                    format!("✓ {name}")
                } else {
                    format!("   {name}")
                };
                if ui.menu_item(item_label).clicked() {
                    self.doc_session.target_lang = code;
                }
            }
        });
    }

    fn doc_target_file_tag(lang: LangCode) -> &'static str {
        match lang {
            LangCode::Zh => "zh",
            LangCode::En => "en",
            LangCode::Ja => "ja",
            LangCode::Ko => "ko",
            LangCode::Fr => "fr",
            LangCode::De => "de",
            LangCode::Auto => "translated",
        }
    }

    fn render_doc_page(&mut self, ui: &mut Ui<'_>) {
        // Consume native open/save dialog results first
        if let Some(paths) = ui.file_dialog_result("doc_open") {
            if let Some(path) = paths.first().cloned() {
                self.load_document_from_path(path);
            }
        }
        if let Some(paths) = ui.file_dialog_result("doc_save") {
            if let Some(out_path) = paths.first().cloned() {
                let mode = self
                    .doc_session
                    .pending_export_mode
                    .take()
                    .unwrap_or(ExportMode::Bilingual);
                if let Some(doc) = &self.doc_session.doc {
                    match doc.export_to_path(&out_path, mode) {
                        Ok(()) => {
                            let fname = out_path
                                .file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or("文档")
                                .to_string();
                            self.doc_session.last_exported_path = Some(out_path);
                            self.pending_toast = Some(format!("已导出「{fname}」✓"));
                        }
                        Err(e) => {
                            self.pending_toast = Some(format!("导出失败：{e}"));
                        }
                    }
                }
            }
        }

        let (win_w, _) = ui.window_size();
        let narrow = win_w < 640.0;
        let very_narrow = win_w < 540.0;
        let hpad: f32 = if narrow { 12.0 } else { 24.0 };

        let mut want_open_dialog = false;
        let mut want_start_all = false;
        let mut want_resume = false;
        let mut want_stop = false;
        let mut want_clear = false;
        let mut want_export: Option<ExportMode> = None;
        let mut want_copy_all: Option<ExportMode> = None;
        let mut retry_seg_id: Option<usize> = None;

        let doc_meta = self.doc_session.doc.as_ref().map(|d| {
            (
                d.file_name.clone(),
                d.format,
                d.segments.len(),
                d.done_count(),
                d.error_count(),
                d.total_chars(),
            )
        });

        // Unified 48px Sheet Top Bar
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
                self.render_doc_lang_target_btn(ui);
                self.render_engine_switcher_btn(ui, narrow, false);

                if let Some((_, fmt, total, _, _, _)) = &doc_meta {
                    if !very_narrow {
                        ui.badge(format!("{} · {} 段", fmt.badge(), total));
                    }
                }

                ui.spacer();

                if ui
                    .button(if narrow { "打开" } else { "选择文件" })
                    .icon(IconName::FolderOpen)
                    .small()
                    .tooltip("选择本地文档（支持 MD / TXT / SRT / VTT / DOCX / PDF）")
                    .clicked()
                {
                    want_open_dialog = true;
                }

                if let Some((_, _, total, done, errs, _)) = doc_meta {
                    if self.doc_session.translating {
                        if ui
                            .button("停止")
                            .icon(IconName::Stop)
                            .small()
                            .tooltip("暂停文档翻译，已译段落会保留")
                            .clicked()
                        {
                            want_stop = true;
                        }
                    } else if done > 0 && done < total {
                        if ui
                            .button(if errs > 0 { "重试/继续" } else { "继续翻译" })
                            .icon(IconName::Play)
                            .primary()
                            .small()
                            .clicked()
                        {
                            want_resume = true;
                        }
                    } else if done == total && total > 0 {
                        if ui
                            .button("重新翻译")
                            .icon(IconName::Refresh)
                            .small()
                            .clicked()
                        {
                            want_start_all = true;
                        }
                    } else if ui
                        .button("开始翻译")
                        .icon(IconName::Play)
                        .primary()
                        .small()
                        .clicked()
                    {
                        want_start_all = true;
                    }
                }
            });

        ui.separator();

        // Live drag-over hint banner when dragging a file over Helio
        if ui.files_hovering() {
            ui.row()
                .w_fill()
                .px(hpad)
                .py(10)
                .bg_muted()
                .items_center()
                .gap(8)
                .children(|ui| {
                    ui.badge("拖放导入").primary();
                    ui.text("松开鼠标即可载入文档（支持 MD / TXT / SRT / VTT / DOCX / PDF）")
                        .text_sm()
                        .font_semibold();
                });
            ui.separator();
        }

        // Document summary & progress strip when a document is loaded
        if let Some((ref fname, fmt, total, done, errs, chars)) = doc_meta {
            ui.column()
                .w_fill()
                .px(hpad)
                .py(12)
                .gap(8)
                .children(|ui| {
                    ui.row().w_fill().items_center().gap(8).children(|ui| {
                        ui.text(fname).font_semibold().truncate();
                        ui.badge(fmt.badge());
                        if !very_narrow {
                            ui.text(format!("{done}/{total} 段 · 约 {chars} 字"))
                                .text_sm()
                                .muted();
                        }
                        if errs > 0 {
                            ui.badge(format!("{errs} 段失败"));
                        }
                        ui.spacer();
                        if !self.doc_session.translating {
                            if ui
                                .button("清空")
                                .icon(IconName::Trash)
                                .icon_only()
                                .ghost()
                                .small()
                                .tooltip("关闭当前文档")
                                .clicked()
                            {
                                want_clear = true;
                            }
                        }
                    });

                    if total > 0 && (self.doc_session.translating || done > 0) {
                        let frac = (done as f64 / total as f64).clamp(0.0, 1.0);
                        ui.progress(frac);
                    }

                    ui.row().w_fill().items_center().gap(6).children(|ui| {
                        let filters = [
                            (DocViewFilter::Bilingual, "双语对照"),
                            (DocViewFilter::TargetOnly, "仅看译文"),
                        ];
                        for (f, label) in filters {
                            let active = self.doc_session.view_filter == f;
                            let btn = if active {
                                ui.button(label).small()
                            } else {
                                ui.button(label).ghost().small()
                            };
                            if btn.clicked() {
                                self.doc_session.view_filter = f;
                            }
                        }
                        if errs > 0 {
                            let active = self.doc_session.view_filter == DocViewFilter::ErrorsOnly;
                            let lbl = format!("失败段 ({errs})");
                            let btn = if active {
                                ui.button(lbl).small()
                            } else {
                                ui.button(lbl).ghost().small()
                            };
                            if btn.clicked() {
                                self.doc_session.view_filter = DocViewFilter::ErrorsOnly;
                            }
                        }
                        ui.spacer();
                        if errs > 0 && !self.doc_session.translating {
                            if ui
                                .button("重试失败段")
                                .icon(IconName::Refresh)
                                .ghost()
                                .small()
                                .clicked()
                            {
                                want_resume = true;
                            }
                        }
                    });
                });
            ui.separator();
        }

        // Scrollable Body: Empty dropzone OR live paragraph-by-paragraph bilingual preview
        ui.scroll()
            .fill()
            .px(hpad)
            .py(16)
            .gap(10)
            .children(|ui| {
                if self.doc_session.loading_file {
                    ui.column()
                        .w_fill()
                        .py(36)
                        .gap(10)
                        .items_center()
                        .children(|ui| {
                            ui.text("正在解析文档结构与段落…").font_semibold();
                            ui.text("PDF 文件通过 macOS 原生 PDFKit 提取并自动重排断行")
                                .text_sm()
                                .muted();
                        });
                    return;
                }

                if let Some(err) = self.doc_session.load_error.clone() {
                    let danger = ui.theme().danger;
                    ui.row()
                        .w_fill()
                        .p(12)
                        .bg_muted()
                        .rounded(10)
                        .items_center()
                        .gap(8)
                        .children(|ui| {
                            ui.text(err).text_sm().text_color(danger);
                        });
                }

                if let Some(doc) = &self.doc_session.doc {
                    let filter = self.doc_session.view_filter;
                    let mut shown = 0usize;
                    for seg in &doc.segments {
                        if filter == DocViewFilter::ErrorsOnly
                            && !matches!(seg.status, SegmentStatus::Error(_))
                        {
                            continue;
                        }
                        shown += 1;
                        let seg_id = seg.id;
                        let seg_label = seg.label.clone();
                        let seg_src = seg.source.clone();
                        let seg_tr = seg.translated.clone();
                        let seg_status = seg.status.clone();

                        ui.column()
                            .w_fill()
                            .px(14)
                            .py(11)
                            .gap(6)
                            .bg_muted()
                            .rounded(10)
                            .children(|ui| {
                                ui.row().w_fill().items_center().gap(6).children(|ui| {
                                    ui.badge(&seg_label);
                                    match &seg_status {
                                        SegmentStatus::Pending => {
                                            ui.text("待翻译").text_sm().muted();
                                        }
                                        SegmentStatus::Translating => {
                                            ui.badge("翻译中…").primary();
                                        }
                                        SegmentStatus::Done => {}
                                        SegmentStatus::Error(_) => {
                                            let danger = ui.theme().danger;
                                            ui.text("翻译失败").text_sm().text_color(danger);
                                        }
                                    }
                                    ui.spacer();
                                    if matches!(seg_status, SegmentStatus::Error(_)) {
                                        if ui
                                            .button("重试")
                                            .icon(IconName::Refresh)
                                            .ghost()
                                            .small()
                                            .clicked()
                                        {
                                            retry_seg_id = Some(seg_id);
                                        }
                                    }
                                    if !seg_tr.trim().is_empty() {
                                        if ui
                                            .button("复制")
                                            .icon(IconName::Copy)
                                            .icon_only()
                                            .ghost()
                                            .small()
                                            .tooltip("复制此段译文")
                                            .clicked()
                                        {
                                            ui.copy_text(&seg_tr);
                                            self.pending_toast =
                                                Some(String::from("已复制该段译文"));
                                        }
                                    }
                                });

                                if filter != DocViewFilter::TargetOnly {
                                    ui.text(&seg_src).text_sm().muted();
                                }

                                match &seg_status {
                                    SegmentStatus::Done if !seg_tr.trim().is_empty() => {
                                        ui.text(&seg_tr).text_size(self.font_size as f32);
                                    }
                                    SegmentStatus::Translating => {
                                        ui.text("正在生成该段译文…").text_sm().muted();
                                    }
                                    SegmentStatus::Error(err) => {
                                        let danger = ui.theme().danger;
                                        ui.text(err).text_sm().text_color(danger);
                                    }
                                    _ => {
                                        if filter == DocViewFilter::TargetOnly {
                                            ui.text("（尚未翻译）").text_sm().muted();
                                        }
                                    }
                                }
                            });
                    }
                    if shown == 0 {
                        ui.text("当前筛选条件下没有匹配段落 ✓").muted();
                    }
                } else {
                    // Clean Editorial Empty State & Dropzone
                    ui.column()
                        .w_fill()
                        .py(22)
                        .px(16)
                        .gap(12)
                        .items_center()
                        .children(|ui| {
                            if let Some(icon) = &self.app_icon {
                                ui.image(icon).size(44.0, 44.0);
                            }
                            ui.heading("文档双语翻译与原格式导出");
                            ui.text("将文件直接拖入 Helio 窗口，或点击下方按钮选择本地文档")
                                .text_sm()
                                .muted();
                            ui.flow().gap(6).children(|ui| {
                                for fmt in ["MD", "TXT", "SRT", "VTT", "DOCX", "PDF"] {
                                    ui.badge(fmt);
                                }
                            });
                            if ui
                                .button("选择本地文档…")
                                .icon(IconName::FolderOpen)
                                .primary()
                                .clicked()
                            {
                                want_open_dialog = true;
                            }
                            ui.column()
                                .w_fill()
                                .p(14)
                                .gap(5)
                                .bg_muted()
                                .rounded(10)
                                .children(|ui| {
                                    ui.text("• Markdown：自动保护代码块、YAML Frontmatter、标题与列表结构")
                                        .text_sm()
                                        .muted();
                                    ui.text("• Word (.docx)：纯原生 XML 替换，完整保留字体样式、表格与图片")
                                        .text_sm()
                                        .muted();
                                    ui.text("• 字幕 (.srt / .vtt)：严格保留序号与时间轴，一键导出双语字幕")
                                        .text_sm()
                                        .muted();
                                    ui.text("• PDF：复用 macOS 原生 PDFKit 零膨胀提取并智能重排断行，导出双语 MD")
                                        .text_sm()
                                        .muted();
                                });
                        });
                }
            });

        // Unified 48px Export Footer when a document is loaded
        if let Some((_, fmt, _, done, _, _)) = doc_meta {
            ui.separator();
            ui.row()
                .w_fill()
                .h(48)
                .px(hpad)
                .gap(if narrow { 6 } else { 8 })
                .items_center()
                .children(|ui| {
                    if let Some(exported) = self.doc_session.last_exported_path.clone() {
                        if ui
                            .button("在访达中显示")
                            .icon(IconName::FolderOpen)
                            .ghost()
                            .small()
                            .clicked()
                        {
                            macos::reveal_in_finder(&exported);
                        }
                    } else {
                        let export_hint = match fmt {
                            DocFormat::Docx => "导出保留原 Word 排版 (.docx)",
                            DocFormat::Pdf => "导出为整洁 Markdown (.md)",
                            DocFormat::Srt | DocFormat::Vtt => "导出保留时间轴字幕",
                            _ => "导出保留原文排版结构",
                        };
                        if !very_narrow {
                            ui.text(export_hint).text_sm().muted().truncate();
                        }
                    }

                    ui.spacer();

                    if ui
                        .button(if narrow { "复制" } else { "复制译文" })
                        .icon(IconName::Copy)
                        .ghost()
                        .small()
                        .disabled(done == 0)
                        .clicked()
                    {
                        want_copy_all = Some(ExportMode::TargetOnly);
                    }

                    if ui
                        .button(if narrow { "双语导出" } else { "导出双语" })
                        .icon(IconName::Download)
                        .small()
                        .disabled(done == 0)
                        .tooltip("导出原文 + 译文对照文件")
                        .clicked()
                    {
                        want_export = Some(ExportMode::Bilingual);
                    }

                    let exp_target = ui
                        .button(if narrow { "译文导出" } else { "导出译文" })
                        .icon(IconName::Download)
                        .small()
                        .disabled(done == 0)
                        .tooltip("导出纯译文文件");
                    let exp_target = if done > 0 && !self.doc_session.translating {
                        exp_target.primary()
                    } else {
                        exp_target
                    };
                    if exp_target.clicked() {
                        want_export = Some(ExportMode::TargetOnly);
                    }
                });
        }

        // Execute deferred UI actions cleanly outside borrow closures
        if want_open_dialog {
            let dialog = FileDialog::open_file()
                .title("选择要翻译的文档")
                .filter("支持文档", &["md", "markdown", "txt", "srt", "vtt", "docx", "pdf"]);
            ui.show_file_dialog("doc_open", dialog);
        }
        if want_stop {
            self.stop_doc_translation();
        }
        if want_start_all {
            self.start_doc_translation(false);
        }
        if want_resume {
            self.start_doc_translation(true);
        }
        if want_clear {
            self.doc_session.job_id += 1;
            if let Some(t) = self.doc_session.active_task.take() {
                t.abort();
            }
            self.doc_session.doc = None;
            self.doc_session.translating = false;
            self.doc_session.load_error = None;
            self.doc_session.last_exported_path = None;
        }
        if let Some(seg_id) = retry_seg_id {
            self.retry_doc_segment(seg_id);
        }
        if let Some(mode) = want_copy_all {
            if let Some(doc) = &self.doc_session.doc {
                let text = doc.render_copy_text(mode);
                ui.copy_text(&text);
                self.pending_toast = Some(String::from("已复制全文译文"));
            }
        }
        if let Some(mode) = want_export {
            if let Some(doc) = &self.doc_session.doc {
                self.doc_session.pending_export_mode = Some(mode);
                let tag = Self::doc_target_file_tag(self.doc_session.target_lang);
                let fname = doc.suggested_export_filename(tag, mode);
                let ext = doc.format.export_extension();
                let mut dialog = FileDialog::save_file()
                    .title(match mode {
                        ExportMode::Bilingual => "导出双语对照文档",
                        ExportMode::TargetOnly => "导出译文文档",
                    })
                    .file_name(fname)
                    .filter(doc.format.badge(), &[ext]);
                if let Some(parent) = doc.path.parent() {
                    dialog = dialog.directory(parent);
                }
                ui.show_file_dialog("doc_save", dialog);
            }
        }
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
                                        let hist_busy =
                                            self.is_tts_busy(TtsTarget::HistoryItem(*orig_idx));
                                        if ui
                                            .button("朗读")
                                            .icon(IconName::Volume)
                                            .icon_only()
                                            .ghost()
                                            .small()
                                            .loading(hist_busy)
                                            .tooltip(self.tts_tooltip("原文"))
                                            .clicked()
                                        {
                                            self.speak_target(
                                                TtsTarget::HistoryItem(*orig_idx),
                                                &item.source,
                                                None,
                                            );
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
            self.gloss_progress = None;
            self.gloss_error = None;
            self.partial_interrupted = false;
            self.ocr_badge.clear();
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
                                        let vocab_busy =
                                            self.is_tts_busy(TtsTarget::VocabItem(*orig_idx));
                                        if ui
                                            .button("朗读")
                                            .icon(IconName::Volume)
                                            .icon_only()
                                            .ghost()
                                            .small()
                                            .loading(vocab_busy)
                                            .tooltip(self.tts_tooltip(""))
                                            .clicked()
                                        {
                                            self.speak_target(
                                                TtsTarget::VocabItem(*orig_idx),
                                                &item.word,
                                                None,
                                            );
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
                                    let en_busy = self.is_tts_busy(TtsTarget::SettingsPreviewEn);
                                    if ui
                                        .button("试听英文")
                                        .icon(IconName::Volume)
                                        .small()
                                        .loading(en_busy)
                                        .clicked()
                                    {
                                        self.speak_target(
                                            TtsTarget::SettingsPreviewEn,
                                            "Helio translates effortlessly across platforms.",
                                            Some(LangCode::En),
                                        );
                                    }
                                    let zh_busy = self.is_tts_busy(TtsTarget::SettingsPreviewZh);
                                    if ui
                                        .button("试听中文")
                                        .icon(IconName::Volume)
                                        .ghost()
                                        .small()
                                        .loading(zh_busy)
                                        .clicked()
                                    {
                                        self.speak_target(
                                            TtsTarget::SettingsPreviewZh,
                                            "你好，这是 Helio 跨平台语音朗读测试。",
                                            Some(LangCode::Zh),
                                        );
                                    }
                                });
                                if (self.is_tts_busy(TtsTarget::SettingsPreviewEn)
                                    || self.is_tts_busy(TtsTarget::SettingsPreviewZh))
                                    && !self.tts_status.is_empty()
                                {
                                    ui.text(&self.tts_status).text_sm().muted();
                                }
                            }
                            if self.config.tts_provider == TtsProvider::FishAudio {
                                ui.text("使用 Fish Audio 官方 REST 接口（POST /v1/tts），支持多语种拟真语音与自定义克隆音色。")
                                    .text_sm()
                                    .muted();
                                ui.row().w_fill().gap(12).items_center().children(|ui| {
                                    ui.row().w(108).children(|ui| {
                                        ui.text("Fish API Key").text_sm();
                                    });
                                    if ui
                                        .text_input(&mut self.config.fish_api_key)
                                        .w_fill()
                                        .small()
                                        .password()
                                        .placeholder("粘贴你的 Fish Audio API Key")
                                        .changed()
                                    {
                                        config_dirty = true;
                                    }
                                });
                                ui.row().w_fill().gap(12).items_center().children(|ui| {
                                    ui.row().w(108).children(|ui| {
                                        ui.text("语音模型").text_sm();
                                    });
                                    if ui
                                        .text_input(&mut self.config.fish_model)
                                        .w_fill()
                                        .small()
                                        .placeholder(tts::FISH_AUDIO_DEFAULT_MODEL)
                                        .changed()
                                    {
                                        config_dirty = true;
                                    }
                                });
                                let cur_fish_model = if self.config.fish_model.trim().is_empty() {
                                    tts::FISH_AUDIO_DEFAULT_MODEL.to_string()
                                } else {
                                    self.config.fish_model.trim().to_string()
                                };
                                ui.flow().w_fill().gap(6).children(|ui| {
                                    for &m in tts::FISH_AUDIO_PRESET_MODELS.iter() {
                                        let active = cur_fish_model == m;
                                        let label = if m == tts::FISH_AUDIO_DEFAULT_MODEL {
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
                                            self.config.fish_model = m.to_string();
                                            config_dirty = true;
                                        }
                                    }
                                });
                                ui.row().w_fill().gap(12).items_center().children(|ui| {
                                    ui.row().w(108).children(|ui| {
                                        ui.text("默认音色 ID").text_sm();
                                    });
                                    if ui
                                        .text_input(&mut self.config.fish_reference_id)
                                        .w_fill()
                                        .small()
                                        .placeholder("所有语种共用的默认音色 ID 或 fish.audio/m/... 链接（留空用官方默认）")
                                        .changed()
                                    {
                                        config_dirty = true;
                                    }
                                });
                                ui.row().w_fill().gap(12).items_center().children(|ui| {
                                    ui.row().w(108).children(|ui| {
                                        ui.text("API 端点（可选）").text_sm();
                                    });
                                    if ui
                                        .text_input(&mut self.config.fish_api_base)
                                        .w_fill()
                                        .small()
                                        .placeholder("留空默认 https://api.fish.audio（支持自定义反代）")
                                        .changed()
                                    {
                                        config_dirty = true;
                                    }
                                });
                                ui.row().pt(2).gap(8).items_center().children(|ui| {
                                    if ui
                                        .button("获取 Fish API Key ↗")
                                        .icon(IconName::ExternalLink)
                                        .small()
                                        .clicked()
                                    {
                                        macos::open_url(tts::FISH_AUDIO_KEYS_URL);
                                    }
                                    if ui
                                        .button("浏览 Fish 音色库 ↗")
                                        .icon(IconName::ExternalLink)
                                        .ghost()
                                        .small()
                                        .clicked()
                                    {
                                        macos::open_url(tts::FISH_AUDIO_VOICES_URL);
                                    }
                                });
                            }
                            if self.config.tts_provider == TtsProvider::QwenTts {
                                let is_token_plan_tts = self
                                    .config
                                    .qwen_tts_api_base
                                    .to_ascii_lowercase()
                                    .contains("maas.aliyuncs.com")
                                    || self
                                        .config
                                        .qwen_tts_model
                                        .trim()
                                        .to_ascii_lowercase()
                                        .starts_with("qwen-audio-");
                                ui.text("支持阿里云百炼标准 DashScope（qwen3-tts-flash）与 Token Plan（qwen-audio-3.0-tts-plus）。")
                                    .text_sm()
                                    .muted();
                                ui.row().w_fill().gap(12).items_center().children(|ui| {
                                    ui.row().w(108).children(|ui| {
                                        ui.text("百炼 API Key").text_sm();
                                    });
                                    if ui
                                        .text_input(&mut self.config.qwen_tts_api_key)
                                        .w_fill()
                                        .small()
                                        .password()
                                        .placeholder("填百炼 Key（若选 Token Plan 且下方翻译已填 Key 可留空自动复用）")
                                        .changed()
                                    {
                                        config_dirty = true;
                                    }
                                });
                                ui.row().w_fill().gap(12).items_center().children(|ui| {
                                    ui.row().w(108).children(|ui| {
                                        ui.text("语音模型").text_sm();
                                    });
                                    let model_ph = if is_token_plan_tts {
                                        tts::QWEN_TOKEN_PLAN_DEFAULT_MODEL
                                    } else {
                                        tts::QWEN_TTS_DEFAULT_MODEL
                                    };
                                    if ui
                                        .text_input(&mut self.config.qwen_tts_model)
                                        .w_fill()
                                        .small()
                                        .placeholder(model_ph)
                                        .changed()
                                    {
                                        config_dirty = true;
                                    }
                                });
                                let cur_qwen_model = if self.config.qwen_tts_model.trim().is_empty() {
                                    if is_token_plan_tts {
                                        tts::QWEN_TOKEN_PLAN_DEFAULT_MODEL.to_string()
                                    } else {
                                        tts::QWEN_TTS_DEFAULT_MODEL.to_string()
                                    }
                                } else {
                                    self.config.qwen_tts_model.trim().to_string()
                                };
                                let model_presets: &[&str] = if is_token_plan_tts {
                                    &tts::QWEN_TOKEN_PLAN_PRESET_MODELS
                                } else {
                                    &tts::QWEN_TTS_PRESET_MODELS
                                };
                                let default_m = if is_token_plan_tts {
                                    tts::QWEN_TOKEN_PLAN_DEFAULT_MODEL
                                } else {
                                    tts::QWEN_TTS_DEFAULT_MODEL
                                };
                                ui.flow().w_fill().gap(6).children(|ui| {
                                    for &m in model_presets {
                                        let active = cur_qwen_model == m;
                                        let label = if m == default_m {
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
                                            self.config.qwen_tts_model = m.to_string();
                                            config_dirty = true;
                                        }
                                    }
                                });
                                ui.row().w_fill().gap(12).items_center().children(|ui| {
                                    ui.row().w(108).children(|ui| {
                                        ui.text("默认音色").text_sm();
                                    });
                                    let voice_ph = if is_token_plan_tts {
                                        tts::QWEN_TOKEN_PLAN_DEFAULT_VOICE
                                    } else {
                                        tts::QWEN_TTS_DEFAULT_VOICE
                                    };
                                    if ui
                                        .text_input(&mut self.config.qwen_tts_voice)
                                        .w_fill()
                                        .small()
                                        .placeholder(voice_ph)
                                        .changed()
                                    {
                                        config_dirty = true;
                                    }
                                });
                                let cur_qwen_voice = if self.config.qwen_tts_voice.trim().is_empty() {
                                    if is_token_plan_tts {
                                        tts::QWEN_TOKEN_PLAN_DEFAULT_VOICE.to_string()
                                    } else {
                                        tts::QWEN_TTS_DEFAULT_VOICE.to_string()
                                    }
                                } else {
                                    self.config.qwen_tts_voice.trim().to_string()
                                };
                                let voice_presets: &[(&str, &str)] = if is_token_plan_tts {
                                    &tts::QWEN_TOKEN_PLAN_PRESET_VOICES
                                } else {
                                    &tts::QWEN_TTS_PRESET_VOICES
                                };
                                ui.flow().w_fill().gap(6).children(|ui| {
                                    for &(v_id, v_label) in voice_presets {
                                        let active = cur_qwen_voice == v_id;
                                        let btn = if active {
                                            ui.button(v_label).primary().small()
                                        } else {
                                            ui.button(v_label).small()
                                        };
                                        if btn.clicked() {
                                            self.config.qwen_tts_voice = v_id.to_string();
                                            config_dirty = true;
                                        }
                                    }
                                });
                                ui.row().w_fill().gap(12).items_center().children(|ui| {
                                    ui.row().w(108).children(|ui| {
                                        ui.text("地域 / 端点").text_sm();
                                    });
                                    if ui
                                        .text_input(&mut self.config.qwen_tts_api_base)
                                        .w_fill()
                                        .small()
                                        .placeholder("留空默认北京 https://dashscope.aliyuncs.com")
                                        .changed()
                                    {
                                        config_dirty = true;
                                    }
                                });
                                ui.flow().w_fill().pt(2).gap(6).children(|ui| {
                                    let low_base = self.config.qwen_tts_api_base.to_ascii_lowercase();
                                    let is_tp_cn = low_base.contains("token-plan.cn-beijing");
                                    let is_tp_intl = low_base.contains("token-plan.ap-southeast-1");
                                    let is_ds_intl = low_base.contains("dashscope-intl");
                                    let is_ds_cn = !is_tp_cn && !is_tp_intl && !is_ds_intl;

                                    let presets = [
                                        (is_ds_cn, "DashScope 北京", tts::QWEN_TTS_DEFAULT_BASE, false),
                                        (is_ds_intl, "DashScope 新加坡", tts::QWEN_TTS_INTL_BASE, false),
                                        (is_tp_cn, "Token Plan 北京", tts::QWEN_TTS_TOKEN_PLAN_CN_BASE, true),
                                        (is_tp_intl, "Token Plan 新加坡", tts::QWEN_TTS_TOKEN_PLAN_INTL_BASE, true),
                                    ];
                                    for (active, label, url, is_tp) in presets {
                                        let btn = if active {
                                            ui.button(label).primary().small()
                                        } else {
                                            ui.button(label).small()
                                        };
                                        if btn.clicked() {
                                            self.config.qwen_tts_api_base = url.to_string();
                                            if is_tp {
                                                self.config.qwen_tts_model =
                                                    tts::QWEN_TOKEN_PLAN_DEFAULT_MODEL.to_string();
                                                let v = self.config.qwen_tts_voice.trim().to_ascii_lowercase();
                                                if v.is_empty()
                                                    || matches!(
                                                        v.as_str(),
                                                        "cherry" | "ethan" | "serena" | "chelsie" | "jennifer" | "ryan" | "ono_anna" | "sohee"
                                                    )
                                                {
                                                    self.config.qwen_tts_voice =
                                                        tts::QWEN_TOKEN_PLAN_DEFAULT_VOICE.to_string();
                                                }
                                            } else {
                                                if self
                                                    .config
                                                    .qwen_tts_model
                                                    .trim()
                                                    .to_ascii_lowercase()
                                                    .starts_with("qwen-audio-")
                                                {
                                                    self.config.qwen_tts_model =
                                                        tts::QWEN_TTS_DEFAULT_MODEL.to_string();
                                                }
                                                let v = self.config.qwen_tts_voice.trim().to_ascii_lowercase();
                                                if v.is_empty() || v.starts_with("long") || v.starts_with("loong") {
                                                    self.config.qwen_tts_voice =
                                                        tts::QWEN_TTS_DEFAULT_VOICE.to_string();
                                                }
                                            }
                                            config_dirty = true;
                                        }
                                    }
                                    if ui
                                        .button("获取百炼 API Key ↗")
                                        .icon(IconName::ExternalLink)
                                        .ghost()
                                        .small()
                                        .clicked()
                                    {
                                        macos::open_url(tts::QWEN_TTS_KEYS_URL);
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
                            if matches!(
                                self.config.tts_provider,
                                TtsProvider::FishAudio
                                    | TtsProvider::QwenTts
                                    | TtsProvider::OpenAiApi
                            ) {
                                ui.separator();
                                ui.row().w_fill().items_center().gap(6).children(|ui| {
                                    ui.text("启用云端 TTS 的语种").text_sm().font_semibold();
                                    ui.spacer();
                                    if ui.button("全选").ghost().small().clicked() {
                                        self.config.tts_cloud_langs = TTS_SUPPORTED_LANGS
                                            .iter()
                                            .map(|(k, _)| (*k).to_string())
                                            .collect();
                                        config_dirty = true;
                                    }
                                    if ui.button("仅外语").ghost().small().clicked() {
                                        self.config.tts_cloud_langs = TTS_SUPPORTED_LANGS
                                            .iter()
                                            .filter(|(k, _)| *k != "zh")
                                            .map(|(k, _)| (*k).to_string())
                                            .collect();
                                        config_dirty = true;
                                    }
                                });
                                ui.flow().w_fill().gap(6).children(|ui| {
                                    for &(l_key, l_name) in TTS_SUPPORTED_LANGS.iter() {
                                        let enabled = self.config.is_cloud_tts_lang_enabled(l_key);
                                        let label = if enabled {
                                            format!("{l_name} ✓")
                                        } else {
                                            l_name.to_string()
                                        };
                                        let btn = if enabled {
                                            ui.button(label).primary().small()
                                        } else {
                                            ui.button(label).small()
                                        };
                                        if btn.clicked() {
                                            self.config.toggle_cloud_tts_lang(l_key);
                                            config_dirty = true;
                                        }
                                    }
                                });
                                if ui
                                    .switch(
                                        &mut self.config.tts_fallback_offline,
                                        "未选语种自动回退系统离线朗读（本机无对应离线语音时提示无法朗读）",
                                    )
                                    .changed()
                                {
                                    config_dirty = true;
                                }
                                let pkey = match self.config.tts_provider {
                                    TtsProvider::FishAudio => "fish",
                                    TtsProvider::QwenTts => "qwen",
                                    _ => "openai",
                                };
                                let enabled_langs: Vec<(&str, &str)> = TTS_SUPPORTED_LANGS
                                    .iter()
                                    .copied()
                                    .filter(|(k, _)| self.config.is_cloud_tts_lang_enabled(k))
                                    .collect();
                                if enabled_langs.is_empty() {
                                    ui.text("当前未勾选任何云端语种，朗读将按上方策略回退离线或提示无法朗读。")
                                        .text_sm()
                                        .muted();
                                } else {
                                    let override_count = enabled_langs
                                        .iter()
                                        .filter(|(k, _)| {
                                            self.config.tts_lang_voice(pkey, k).is_some()
                                        })
                                        .count();
                                    let toggle_label = if self.tts_lang_voices_open {
                                        String::from("收起分语种单独音色 ▲")
                                    } else if override_count > 0 {
                                        format!(
                                            "分语种单独覆盖音色（已单独配置 {override_count} 个，其余沿用上方默认音色）▼"
                                        )
                                    } else {
                                        String::from(
                                            "高级：为不同语种单独指定音色（默认全部共用上方默认音色）▼",
                                        )
                                    };
                                    ui.row().w_fill().items_center().children(|ui| {
                                        if ui.button(toggle_label).ghost().small().clicked() {
                                            self.tts_lang_voices_open = !self.tts_lang_voices_open;
                                        }
                                    });
                                    if self.tts_lang_voices_open {
                                        let is_tp_qwen = self.config.tts_provider
                                            == TtsProvider::QwenTts
                                            && tts::is_qwen_token_plan_mode(
                                                &self.config.qwen_tts_api_base,
                                                &self.config.qwen_tts_model,
                                            );
                                        for row_langs in enabled_langs.chunks(3) {
                                            ui.row().w_fill().gap(8).items_center().children(|ui| {
                                                for &(l_key, l_name) in row_langs {
                                                    let ph = match (
                                                        self.config.tts_provider,
                                                        is_tp_qwen,
                                                        l_key,
                                                    ) {
                                                        (TtsProvider::FishAudio, _, _) => {
                                                            format!("留空复用默认 · {l_name} ID")
                                                        }
                                                        (TtsProvider::QwenTts, true, _) => {
                                                            String::from("如 longanlingxin / longanlufeng")
                                                        }
                                                        (TtsProvider::QwenTts, false, "en") => {
                                                            String::from("如 Jennifer / Ryan")
                                                        }
                                                        (TtsProvider::QwenTts, false, "ja") => {
                                                            String::from("如 Ono_Anna")
                                                        }
                                                        (TtsProvider::QwenTts, false, "ko") => {
                                                            String::from("如 Sohee")
                                                        }
                                                        (TtsProvider::QwenTts, false, _) => {
                                                            String::from("如 Cherry / Ethan")
                                                        }
                                                        (_, _, "en") => String::from("如 nova"),
                                                        (_, _, "ja") => String::from("如 shimmer"),
                                                        _ => String::from("如 alloy"),
                                                    };
                                                    ui.text(l_name).text_sm().muted();
                                                    if ui
                                                        .text_input(
                                                            self.config
                                                                .tts_lang_voice_mut(pkey, l_key),
                                                        )
                                                        .w_fill()
                                                        .small()
                                                        .placeholder(ph)
                                                        .changed()
                                                    {
                                                        config_dirty = true;
                                                    }
                                                }
                                            });
                                        }
                                    }
                                }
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
                        .gap(10)
                        .bg_muted()
                        .rounded(10)
                        .children(|ui| {
                            ui.row().w_fill().items_center().gap(8).children(|ui| {
                                ui.heading("翻译引擎（免 Key 直连 / 免费自备 Key / OpenAI 兼容）");
                                ui.spacer();
                                if self.config.translate_provider.is_keyless() {
                                    ui.badge("免费 · 免 Key").primary();
                                } else if self.config.translate_provider.is_free_with_key() {
                                    ui.badge("免费 · 需自备 Key");
                                } else {
                                    ui.badge("自定义端点");
                                }
                            });

                            ui.row()
                                .w_fill()
                                .px(10)
                                .py(6)
                                .gap(6)
                                .bg_surface()
                                .rounded(8)
                                .items_center()
                                .children(|ui| {
                                    ui.badge("当前生效").primary();
                                    ui.text(self.active_engine_summary_line())
                                        .text_sm()
                                        .truncate();
                                });

                            // Group 1: Free & Keyless (zero signup)
                            ui.row().w_fill().items_center().gap(6).children(|ui| {
                                ui.text("免 Key 开箱即用").text_sm().font_semibold().muted();
                            });
                            ui.flow().w_fill().gap(6).children(|ui| {
                                for (prov, label) in TranslateProvider::KEYLESS_GROUP {
                                    let active = self.config.translate_provider == prov;
                                    let btn = if active {
                                        ui.button(label).primary().small()
                                    } else {
                                        ui.button(label).small()
                                    };
                                    if btn.clicked() {
                                        self.config.translate_provider = prov;
                                        config_dirty = true;
                                    }
                                }
                            });

                            // Group 2: Official Free Tier (requires user's own free API Key + one-click jump link!)
                            ui.row().w_fill().items_center().gap(6).pt(2).children(|ui| {
                                ui.text("官方免费额度（需自行获取免费 Key，下方提供直达入口）")
                                    .text_sm()
                                    .font_semibold()
                                    .muted();
                            });
                            ui.flow().w_fill().gap(6).children(|ui| {
                                for (prov, label) in TranslateProvider::FREE_KEY_GROUP {
                                    let active = self.config.translate_provider == prov;
                                    let configured = self.is_provider_configured(prov);
                                    let display = if configured {
                                        format!("{label} •")
                                    } else {
                                        label.to_string()
                                    };
                                    let btn = if active {
                                        ui.button(display).primary().small()
                                    } else {
                                        ui.button(display).small()
                                    };
                                    if btn.clicked() {
                                        self.config.translate_provider = prov;
                                        config_dirty = true;
                                    }
                                }
                                let custom_active =
                                    self.config.translate_provider == TranslateProvider::CustomOpenAi;
                                let custom_display =
                                    if self.is_provider_configured(TranslateProvider::CustomOpenAi)
                                    {
                                        "自定义 OpenAI •"
                                    } else {
                                        "自定义 OpenAI"
                                    };
                                let cbtn = if custom_active {
                                    ui.button(custom_display).primary().small()
                                } else {
                                    ui.button(custom_display).small()
                                };
                                if cbtn.clicked() {
                                    self.config.translate_provider = TranslateProvider::CustomOpenAi;
                                    config_dirty = true;
                                }
                            });

                            ui.separator();

                            let cur_provider = self.config.translate_provider;
                            ui.text(cur_provider.quota_summary()).text_sm().muted();

                            match cur_provider {
                                TranslateProvider::BilibiliIndex => {
                                    ui.text(format!("官方免 Key 端点：{DEFAULT_API_BASE}"))
                                        .text_sm()
                                        .muted();
                                    ui.row().w_fill().gap(12).items_center().children(|ui| {
                                        ui.row().w(108).children(|ui| {
                                            ui.text("模型策略").text_sm();
                                        });
                                        if ui.select(&mut self.model, &ModelChoice::ALL).changed() {
                                            config_dirty = true;
                                        }
                                    });
                                }
                                TranslateProvider::GoogleFree | TranslateProvider::MyMemoryFree => {
                                    ui.text("无需任何 API Key，点击「测试连接」即可验证当前网络直连延迟。")
                                        .text_sm()
                                        .muted();
                                }
                                p if p.is_free_with_key() => {
                                    ui.text(format!("官方兼容端点：{}", p.api_base_url()))
                                        .text_sm()
                                        .muted();
                                    ui.row().w_fill().gap(12).items_center().children(|ui| {
                                        ui.row().w(108).children(|ui| {
                                            ui.text("选用模型").text_sm();
                                        });
                                        let default_m = p.default_model();
                                        let m_resp = ui
                                            .text_input(self.config.provider_model_mut(p))
                                            .w_fill()
                                            .small()
                                            .placeholder(default_m)
                                            .response();
                                        if m_resp.changed() {
                                            self.api_dirty = true;
                                        }
                                        if m_resp.submitted() {
                                            config_dirty = true;
                                            self.api_dirty = false;
                                        }
                                    });
                                    let presets = p.preset_models();
                                    if !presets.is_empty() {
                                        let cur_m = self.config.provider_model(p);
                                        ui.flow().w_fill().gap(6).children(|ui| {
                                            for &m in presets {
                                                let active = cur_m == m;
                                                let label = if m == p.default_model() {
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
                                                    *self.config.provider_model_mut(p) =
                                                        m.to_string();
                                                    config_dirty = true;
                                                }
                                            }
                                        });
                                    }
                                    ui.row().w_fill().gap(12).items_center().children(|ui| {
                                        ui.row().w(108).children(|ui| {
                                            ui.text("API Key").text_sm();
                                        });
                                        let hint = format!(
                                            "粘贴你的 {} 免费 API Key（独立保存，切回其他服务不丢失）",
                                            p.short_name()
                                        );
                                        let k_resp = ui
                                            .text_input(self.config.provider_key_mut(p))
                                            .w_fill()
                                            .small()
                                            .password()
                                            .placeholder(hint)
                                            .response();
                                        if k_resp.changed() {
                                            self.api_dirty = true;
                                        }
                                        if k_resp.submitted() {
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
                                _ => {}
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
                                if let Some(url) = cur_provider.key_signup_url() {
                                    if ui
                                        .button(format!("免费获取 {} Key ↗", cur_provider.short_name()))
                                        .icon(IconName::ExternalLink)
                                        .primary()
                                        .small()
                                        .clicked()
                                    {
                                        macos::open_url(url);
                                    }
                                } else if cur_provider != TranslateProvider::BilibiliIndex {
                                    if ui.button("切回 B 站免费端点").ghost().small().clicked() {
                                        self.config.translate_provider =
                                            TranslateProvider::BilibiliIndex;
                                        self.api_dirty = false;
                                        config_dirty = true;
                                        self.pending_toast =
                                            Some(String::from("已切换为 B 站 Index-Translate 免 Key 端点"));
                                    }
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
                                    ("⌥R", "直接翻译选中文本并原位替换（不弹窗）"),
                                    ("⌥S", "区域框选截图文字识别与翻译"),
                                    ("⌘↩", "立即触发翻译"),
                                    ("⌘⇧C", "一键复制当前译文"),
                                    ("⌘1 ~ ⌘4 / ⌘,", "快速切换翻译/文档/历史/生词本与设置"),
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
            RailPage::Doc => "文档翻译",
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
                        RailPage::Doc => self.render_doc_page(ui),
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

            // Main content area: clean source pill -> hero translation -> unified 精读拆解 (逐词 + 短句)
            ui.scroll()
                .fill()
                .px(16)
                .pt(12)
                .pb(6)
                .gap(10)
                .children(|ui| {
                    let preview = self.source.trim().replace('\n', " ");

                    if !preview.is_empty() {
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
                                let compact_src_busy = self.is_tts_busy(TtsTarget::Source);
                                if ui
                                    .button("朗读原文")
                                    .icon(IconName::Volume)
                                    .icon_only()
                                    .ghost()
                                    .small()
                                    .loading(compact_src_busy)
                                    .tooltip(self.tts_tooltip("原文"))
                                    .clicked()
                                {
                                    let src_text = self.source.clone();
                                    let hint = self.source_lang_hint();
                                    self.speak_target(TtsTarget::Source, &src_text, hint);
                                }
                            });
                    }

                    ui.column().w_fill().px(2).gap(10).children(|ui| {
                        self.render_hero_translation(ui);
                        self.render_unified_study_section(ui, true);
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
                        let compact_res_busy = self.is_tts_busy(TtsTarget::Result);
                        if ui
                            .button("朗读译文")
                            .icon(IconName::Volume)
                            .icon_only()
                            .ghost()
                            .small()
                            .loading(compact_res_busy)
                            .tooltip(self.tts_tooltip("译文"))
                            .clicked()
                        {
                            let res_text = self.result.clone();
                            let tgt = self.target_lang;
                            self.speak_target(TtsTarget::Result, &res_text, Some(tgt));
                        }
                    }
                    if (self.is_tts_busy(TtsTarget::Source) || self.is_tts_busy(TtsTarget::Result))
                        && !self.tts_status.is_empty()
                    {
                        ui.text(&self.tts_status).text_sm().muted().truncate();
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
                            .menu_item("智能翻译剪贴板（文字/图片）")
                            .icon(IconName::Clipboard)
                            .clicked()
                        {
                            self.handle_smart_clipboard();
                        }
                        if ui
                            .menu_item("截图文字翻译 (⌥S)")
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

                    self.render_engine_switcher_btn(ui, true, true);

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
        // ⌘Return: translate immediately
        if ui.shortcut_pressed(Shortcut::command(Key::Enter)) {
            if self.display_mode == DisplayMode::Compact || self.rail_page == RailPage::Translate {
                self.start_translation();
            }
        }
        // ⌘⇧C: quick copy translation
        if ui.shortcut_pressed(Shortcut::command('c').shift()) && !self.result.trim().is_empty() {
            ui.copy_text(&self.result);
            self.pending_toast = Some(String::from("已复制译文 (⌘⇧C)"));
        }
        // ⌘1..⌘4 & ⌘,: switch rail pages cleanly
        if ui.shortcut_pressed(Shortcut::command('1')) {
            self.enter_editorial();
            self.rail_page = RailPage::Translate;
        } else if ui.shortcut_pressed(Shortcut::command('2')) {
            self.enter_editorial();
            self.rail_page = RailPage::Doc;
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
        // Esc: hide Compact floating popover to background immediately (or close constraints)
        if ui.shortcut_pressed(Shortcut::new(Key::Escape)) {
            if self.display_mode == DisplayMode::Compact && self.hide_on_close {
                macos::hide_windows_to_background();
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
        self.sync_compact_bubble_height();
        self.handle_shortcuts(ui);

        // Global Finder Drag-and-Drop: dropping a supported document anywhere onto Helio loads it directly!
        let dropped: Vec<PathBuf> = ui.dropped_files().to_vec();
        if let Some(first_supported) = dropped.iter().find(|p| DocFormat::is_supported_path(p)) {
            self.load_document_from_path(first_supported.clone());
        } else if !dropped.is_empty() {
            self.pending_toast = Some(String::from(
                "暂不支持该文件格式（支持 MD / TXT / SRT / VTT / DOCX / PDF）",
            ));
        }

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
    fn capture_gen_is_strictly_monotonic() {
        let g1 = next_screenshot_capture_gen();
        let g2 = next_screenshot_capture_gen();
        assert!(g2 > g1);
        assert_eq!(current_screenshot_capture_gen(), g2);
    }

    #[test]
    fn merge_ocr_blocks_groups_same_line_and_preserves_paragraphs() {
        let blocks = vec![
            macos::OcrBlock { text: "Hello".into(), x: 10.0, y: 10.0, w: 60.0, h: 20.0 },
            macos::OcrBlock { text: "world".into(), x: 80.0, y: 11.0, w: 60.0, h: 20.0 },
            macos::OcrBlock { text: "Second line".into(), x: 10.0, y: 36.0, w: 120.0, h: 20.0 },
            macos::OcrBlock { text: "New paragraph".into(), x: 10.0, y: 90.0, w: 140.0, h: 20.0 },
        ];
        assert_eq!(
            merge_ocr_blocks_to_text(&blocks),
            "Hello world\nSecond line\n\nNew paragraph"
        );
    }

    #[test]
    fn bilibili_provider_is_isolated_from_custom_openai_endpoint() {
        let mut cfg = AppConfig::default();
        cfg.translate_provider = TranslateProvider::CustomOpenAi;
        cfg.custom_model = "deepseek-v4.1-flash".to_string();
        let custom_base = "http://127.0.0.1:3425/v1";
        let custom_key = "sk-custom-secret";

        let (base, key, model, vision) = HelioApp::resolve_engine(&cfg, custom_base, custom_key);
        assert_eq!(base, custom_base);
        assert_eq!(key, custom_key);
        assert_eq!(model, "deepseek-v4.1-flash");
        assert_eq!(vision, "deepseek-v4.1-flash");

        // Switching back to BilibiliIndex must strictly route to DEFAULT_API_BASE with no API key,
        // even while CustomOpenAi's saved URL/key remain populated in memory/config.
        cfg.translate_provider = TranslateProvider::BilibiliIndex;
        let (base, key, model, vision) = HelioApp::resolve_engine(&cfg, custom_base, custom_key);
        assert_eq!(base, DEFAULT_API_BASE);
        assert!(key.is_empty());
        assert!(model.is_empty());
        assert_eq!(vision, "Index-Translate-35B-A3B");

        // Switching back to CustomOpenAi preserves the user's custom endpoint intact.
        cfg.translate_provider = TranslateProvider::CustomOpenAi;
        let (base, key, model, _) = HelioApp::resolve_engine(&cfg, custom_base, custom_key);
        assert_eq!(base, custom_base);
        assert_eq!(key, custom_key);
        assert_eq!(model, "deepseek-v4.1-flash");
    }

    #[test]
    fn engine_pill_and_resolved_badges_are_clear_and_concise() {
        assert_eq!(
            HelioApp::compact_model_name("Index-Translate-35B-A3B", 16),
            "35B"
        );
        assert_eq!(
            HelioApp::compact_model_name("bailian-token-plan/deepseek-v4.1-flash-1017", 20),
            "deepseek-v4.1-flash…"
        );

        let mut cfg = AppConfig::default();
        cfg.translate_provider = TranslateProvider::BilibiliIndex;
        assert_eq!(
            HelioApp::format_engine_pill_label(&cfg, ModelChoice::Auto, "", false),
            "B站 · 智能"
        );
        assert_eq!(
            HelioApp::format_resolved_engine_badge(&cfg, "Index-Translate-35B-A3B"),
            "B站 · 35B"
        );

        cfg.translate_provider = TranslateProvider::CustomOpenAi;
        cfg.custom_model = "bailian-token-plan/deepseek-v4.1-flash".to_string();
        assert_eq!(
            HelioApp::format_engine_pill_label(
                &cfg,
                ModelChoice::Auto,
                "http://127.0.0.1:3425/v1",
                false
            ),
            "自定义 · deepseek-v4.1-fla…"
        );
        assert_eq!(
            HelioApp::format_resolved_engine_badge(&cfg, &cfg.custom_model),
            "自定义 · deepseek-v4.1-flash"
        );
    }

    #[test]
    fn gloss_subject_targets_foreign_translation_for_zh_to_foreign() {
        // Chinese -> English: study the English translation with Chinese explanations!
        let (text, explain_lang, uses_translation) = HelioApp::resolve_gloss_subject(
            "现在海外市场还是蓝海",
            "The overseas market is still a blue ocean right now.",
            LangCode::Auto,
            LangCode::En,
        );
        assert_eq!(text, "The overseas market is still a blue ocean right now.");
        assert_eq!(explain_lang, LangCode::Zh);
        assert!(uses_translation);

        // Chinese -> Japanese: study the Japanese translation with Chinese explanations!
        let (text, explain_lang, uses_translation) = HelioApp::resolve_gloss_subject(
            "你好世界",
            "こんにちは世界",
            LangCode::Zh,
            LangCode::Ja,
        );
        assert_eq!(text, "こんにちは世界");
        assert_eq!(explain_lang, LangCode::Zh);
        assert!(uses_translation);

        // English -> Chinese: study the English source with Chinese explanations!
        let (text, explain_lang, uses_translation) = HelioApp::resolve_gloss_subject(
            "The overseas market is still a blue ocean.",
            "目前海外市场仍是蓝海。",
            LangCode::Auto,
            LangCode::Zh,
        );
        assert_eq!(text, "The overseas market is still a blue ocean.");
        assert_eq!(explain_lang, LangCode::Zh);
        assert!(!uses_translation);
    }
}
