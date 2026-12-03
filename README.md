<p align="center">
  <img src="assets/icon_256.png" width="96" height="96" alt="Helio Icon" />
</p>

<h1 align="center">Helio</h1>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a> · <a href="ROADMAP.md">Roadmap</a>
</p>

Lightweight native macOS **selection, screenshot OCR, and document translator** written in pure **Rust** with [CPUI](https://crates.io/crates/cpui) and a tiny native Swift helper (`Apple Vision` + `PDFKit`). Supports **Bilibili Index-Translate** (default free endpoint), **Zhipu BigModel Free** (`glm-4.7-flash`), and **any OpenAI-compatible API**.

## Highlights

- **Pure Rust, Zero WebView, ~32 MB Idle Footprint**: ~7.0 MB release binary, 0% idle CPU, native macOS Liquid Glass vibrancy (`NSVisualEffectView`), real-time window opacity (`70%–100%`), 5 high-contrast themes, and automatic idle memory trimming.
- **Unified Translate Workspace (`⌘1`) — Text, Selection, Screenshot OCR & Smart Clipboard**:
  - **Cross-App Selection (`⌥D`)**: Non-destructively grabs selected text (preserves clipboard via `changeCount` + app blacklist), snapping a compact floating bubble near your cursor or opening the full editorial sheet.
  - **Silent In-Place Translate & Replace (`⌥R`)**: Translates selected text directly in the active app and replaces it in place via native CoreGraphics `⌘V` — never pops up a window or steals focus, and preserves your clipboard.
  - **High-Accuracy Screenshot OCR (`⌥S`)**: Native transparent capture overlay with **automatic window & UI-block snapping** (scroll / `Tab` to drill through nested panels, single-click to lock, `Space`/`Return` to translate immediately, or drag for freeform selection), powered by macOS **VisionKit Live Text** (`mediaanalysisd`, ~117 ms per shot, **0 MB** persistent RAM) with automatic Apple Vision fallback. Feeds recognized text directly into the unified Translate workspace (drops PNG RAM immediately) so OCR results gain word gloss, style switching, glossary constraints, vocab starring, and history.
  - **Smart Text/Image Clipboard**: Clicking **Clipboard** automatically OCR-translates screenshots or translates plain/rich text.
- **Streaming Word-by-Word Highlight + Clause Breakdown**:
  - Live SSE line-by-line gloss streams words as they arrive (~1s to first word, auto-disabling slow hidden thinking chains on DeepSeek/Qwen/Bailian/GLM hybrid models) with an in-memory 0 ms LRU cache.
  - Hover any word directly on the original sentence for instant gloss tooltips; click to lock highlight with an anchored mini dictionary popover (IPA/Hiragana, offline TTS, star to vocab, or full dictionary card), plus structural clause breakdown below.
  - **Keyless Fast Dictionary Card**: Single-word EN↔ZH lookups hit Youdao's public dictionary API first (~200–350 ms, zero API key, US/UK IPA, word forms, and authoritative bilingual examples), seamlessly falling back to your configured LLM for rare words or other languages.
- **Native Document Translation (`⌘2`) — `MD / TXT / SRT / VTT / DOCX / PDF`**:
  - Global Finder drag-and-drop onto Helio (or native macOS file picker), concurrent paragraph translation with live progress bar, pause/resume, single-segment retry, and bilingual / target-only export.
  - **Markdown**: Preserves YAML frontmatter, fenced code blocks, headings, lists, blockquotes, and tables.
  - **Word (`.docx`)**: Pure-Rust XML `<w:t>` run rewriting preserves 100% of original styles, fonts, tables, and embedded images.
  - **Subtitles (`.srt` / `.vtt`)**: Preserves cue numbering and timestamps verbatim for bilingual or target-only subtitles.
  - **PDF**: Reuses macOS native `PDFKit` (zero extra binary bloat) with smart hyphenation & paragraph reflow, exporting clean bilingual or target-only Markdown.
- **Flexible Free Engines, TTS & Local Persistence**:
  - **Free · No API Key**: **Bilibili Index-Translate** (default), **Google Translate** (GTX + fallback), **MyMemory** (5,000 chars/day), plus **Youdao** keyless dictionary card.
  - **Free Tier · Own API Key (one-click signup links in Settings)**: **Zhipu BigModel** (`glm-4.7-flash`), **SiliconFlow** (`Qwen2.5-7B` / `Qwen3-8B`), **ModelScope** (~2,000 calls/day, `Qwen2.5-72B` / `DeepSeek-V3`), **Groq LPU** (`llama-3.3-70b-versatile`), **Google Gemini** (`gemini-2.5-flash`), **OpenRouter** (`openrouter/free`), plus **Custom OpenAI-compatible** endpoints.
  - Includes offline macOS `say` TTS, OpenAI TTS, glossary presets, translation history (`⌘3`), and vocabulary book (`⌘4`) stored locally in `~/.config/helio/`.

## Shortcuts

| Shortcut | Action |
| --- | --- |
| `⌥D` | Global cross-app selection translate |
| `⌥R` | Silent direct translate & replace selected text in place |
| `⌥S` | Region screenshot OCR & streaming translation |
| `⌘↩` | Translate immediately |
| `⌘⇧C` | Copy current translation |
| `⌘1` / `⌘2` / `⌘3` / `⌘4` / `⌘,` | Switch Translate / Documents / History / Vocab / Settings |
| `Esc` | Hide compact floating bubble to background |

## Build & Package (macOS)

```bash
# Run unit tests
cargo test

# Build release binary, compile native Swift Vision + PDFKit helper, and bundle dist/Helio.app
bash scripts/bundle_macos.sh

# Launch
open dist/Helio.app
```
