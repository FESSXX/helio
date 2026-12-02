<p align="center">
  <img src="assets/icon_256.png" width="96" height="96" alt="Helio Icon" />
</p>

<h1 align="center">Helio</h1>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
</p>

Lightweight native macOS selection & screenshot translator written in pure **Rust** with [CPUI](https://crates.io/crates/cpui) and powered by Bilibili's open [Index-Translate](https://github.com/bilibili/Index-Translate) API (plus any OpenAI-compatible endpoint).

## Highlights

- **Pure Rust, Zero WebView**: ~6.4 MB release binary, 0% idle CPU, crisp 100% opaque CPU rendering with real-time macOS window opacity (`70%–100%`), 5 high-contrast themes, and smooth CPUI sliding tab animations.
- **Cursor-Snapping Floating Selection Translation (`⌥D`)**: Grabs selected text across apps (with clipboard backup/restore & per-app blacklist), pops a floating bubble directly below your mouse cursor, supports Pin Always-on-Top and one-click **Replace Selection (`⌘V`)**.
- **In-Place Word Highlight + Short-Sentence Breakdown**: Hover any word directly on the original sentence for instant gloss tooltips; click to lock highlight with an anchored mini dictionary popover (IPA/Hiragana, offline TTS, star to vocabulary, or one-click full dictionary card), paired with clean structural clause breakdown underneath.
- **In-Place Screenshot Text Replacement (`⌥S` & Paste Image)**: Native Apple Vision OCR (`swift/helio_vision.swift`) locates text boxes, batch-translates via Index-Translate JSON preservation, and re-renders translated text directly over the original image with adaptive edge background sampling via CoreText (`原位换字 / 看原图 / 图译对照`, plus Save to Desktop).
- **Menu Bar Companion & Persistence**: Stays quietly in the macOS menu bar on window close; saves themes, glossary presets (Rust/Frontend, AI/Papers, Japanese ACG), app blacklist, translation history, and vocabulary book under `~/.config/helio/`.

## Build & Package (macOS)

```bash
# Run unit tests
cargo test

# Build release binary, compile native Swift Vision helper, and bundle dist/Helio.app
bash scripts/bundle_macos.sh

# Launch
open dist/Helio.app
```

## Shortcuts

- `⌥D` — Global cross-app selection translate
- `⌥S` — Global region screenshot & in-place text replacement
- `⌘↩` — Translate immediately
- `⌘⇧C` — Copy current translation
- `⌘1` / `⌘2` / `⌘3` / `⌘4` / `⌘,` — Switch Translate / Screenshot / History / Vocab / Settings
- `Esc` — Hide compact floating bubble to background
