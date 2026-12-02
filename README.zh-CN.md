<p align="center">
  <img src="assets/icon_256.png" width="96" height="96" alt="Helio Icon" />
</p>

<h1 align="center">Helio</h1>

<p align="center">
  基于纯 <strong>Rust</strong>（<a href="https://crates.io/crates/cpui">CPUI</a>）构建的轻量级 macOS 原生划词与截图翻译工具<br/>
  默认接入 Bilibili 开源的 <a href="https://github.com/bilibili/Index-Translate">Index-Translate</a> 接口，并兼容任意 OpenAI 协议模型
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

---

## 核心特性

- **纯 Rust、零 WebView、极低资源占用**
  - Release 可执行文件仅约 **6.4 MB**，无 Electron / Chromium 内存开销，静止时 CPU 接近 0%。
  - 完整保留 CPUI 原生流畅动效（滑块 Tab、悬浮反馈、弹窗过渡），支持 5 套高对比度配色主题（天青 / 雾蓝 / 薄荷 / 宣纸 / 暗夜）与原生窗口透明度实时调节（`70%–100%`）。
- **跨应用全局划词翻译（`⌥D`）**
  - 原生通过 macOS 辅助功能抓取当前选中文本，自动备份并恢复剪贴板，支持自定义应用黑名单（避免在终端/IDE 等场景误触发）。
  - 支持**紧凑浮窗**（自动跟随鼠标位置弹出、支持置顶与 `Esc` 秒隐藏）和**完整编辑视图**双模式切换，并支持一键**替换原文（`⌘V`）**。
- **原文逐词高亮精读 + 短句意群拆解**
  - 鼠标悬停原文任意单词即时浮现词性、音标/假名与释义；点击单词后**常亮锁定**并弹出锚定迷你词典卡片（离线朗读、一键收藏到生词本、展开完整词典卡片）。
  - 译文下方同步提供 **2–5 条短句与意群结构拆解**，点击任意意群卡片可直接离线朗读该片段。
  - 单词输入自动触发结构化词典卡片（音标、词性释义、双语例句、近义词）。
- **截图原位换字翻译（`⌥S` / 粘贴剪贴板图片）**
  - 内置原生 Swift Helper（`swift/helio_vision.swift`），调用 **Apple Vision OCR** 精确定位图片内文本块，通过 Index-Translate 批量翻译后使用 **CoreText + 边缘自适应背景采样** 将译文直接原位回填到原图上。
  - 支持「原位换字 / 看原图 / 图译对照」三种视图自由切换，以及一键保存译图到桌面。
- **丰富的本地偏好与菜单栏常驻**
  - 关闭窗口默认静默隐藏至 macOS 顶部菜单栏，全局快捷键持续生效。
  - 内置 3 套翻译术语/约束预设（Rust & 前端开发、AI 论文阅读、日语 ACG）、离线朗读语速调节（140–260 WPM）与试听、OpenAI 兼容接口配置及一键连通性/延迟测试。
  - 翻译历史（去重、检索、收藏、重译）与生词本（检索、朗读、点击查词、Markdown 导出）自动持久化保存在 `~/.config/helio/`。

## 快捷键一览

| 快捷键 | 功能说明 |
| --- | --- |
| `⌥D` | 全局跨应用划词翻译 |
| `⌥S` | 全局区域截图并原位换字翻译 |
| `⌘↩` | 立即翻译当前输入框内容 |
| `⌘⇧C` | 复制当前译文 |
| `⌘1` / `⌘2` / `⌘3` / `⌘4` | 切换 翻译 / 截图 / 历史 / 生词本 |
| `⌘,` | 打开偏好设置与 macOS 权限引导 |
| `Esc` | 紧凑浮窗模式下隐藏回后台（编辑模式下退出编辑/约束面板） |

## 权限说明（macOS）

首次使用跨应用划词、截图或替换原文时，可在 Helio 的 **设置 → 快捷键与权限** 中一键直达对应系统设置页授权：

- **辅助功能（Accessibility）**：用于全局划词取词（`⌥D`）与一键替换原文。
- **屏幕录制（Screen Recording）**：用于区域截图原位翻译（`⌥S`）。
- **输入监控（Input Monitoring）**：用于监听全局快捷键。

## 本地构建与打包

环境要求：macOS（Apple Silicon / Intel）、Rust 工具链（`cargo`）、Xcode Command Line Tools（`swiftc`）。

```bash
# 运行单元测试
cargo test

# 编译 Release 二进制、Swift Vision Helper，并打包生成 dist/Helio.app
bash scripts/bundle_macos.sh

# 启动应用
open dist/Helio.app
```

如需长期使用，可直接将打包好的 `dist/Helio.app` 拖入 `/Applications` 文件夹。

## 项目结构

```text
helio/
├── src/
│   ├── main.rs          # 程序入口、Tokio 运行时、全局快捷键注册
│   ├── app.rs           # CPUI 界面视图、交互状态机与多页面管理
│   ├── translate.rs     # Index-Translate / OpenAI 流式翻译、词典卡片、逐词与短句拆解
│   ├── macos.rs         # macOS 原生窗口控制、划词抓取、截图、离线 TTS 与权限检测
│   ├── theme.rs         # 5 套主题配色与动效参数定义
│   ├── config.rs        # 持久化配置、术语预设与黑名单管理
│   ├── history.rs       # 翻译历史存储
│   ├── vocab.rs         # 生词本管理与 Markdown 导出
│   └── tray.rs          # macOS 顶部菜单栏图标与菜单
├── swift/
│   └── helio_vision.swift  # Apple Vision OCR + CoreText 原位换字渲染器
├── scripts/
│   └── bundle_macos.sh     # 一键构建与 .app 打包脚本
└── assets/                 # macOS 应用图标（.icns）与菜单栏模板图标
```

## 配置文件位置

所有本地数据默认保存在 `~/.config/helio/`，可在 **设置 → 快捷键与权限 → 打开配置文件夹** 中快速备份或查看：

- `config.json` — 外观主题、窗口透明度、引擎与接口配置、应用黑名单
- `history.json` — 翻译历史记录（最多保留 80 条去重记录）
- `vocab.json` — 生词本收藏数据
