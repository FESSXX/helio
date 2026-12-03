<p align="center">
  <img src="assets/icon_256.png" width="96" height="96" alt="Helio Icon" />
</p>

<h1 align="center">Helio</h1>

<p align="center">
  基于纯 <strong>Rust</strong>（<a href="https://crates.io/crates/cpui">CPUI</a>）构建的轻量级 macOS 原生划词、截图 OCR 与文档翻译工具<br/>
  内置 <strong>Bilibili Index-Translate</strong>、<strong>智谱清言免费档（glm-4.7-flash）</strong> 及任意 <strong>OpenAI 兼容接口</strong>
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong> · <a href="ROADMAP.md">路线图 Roadmap</a>
</p>

---

## 核心特性

- **纯 Rust、零 WebView、~32 MB 静默内存占用**
  - Release 可执行文件仅约 **7.0 MB**，无 Electron / Chromium 开销，静止 CPU 接近 0%，支持闲置自动内存回收（`malloc_zone_pressure_relief`）。
  - 支持 macOS 原生 Liquid Glass 毛玻璃底板（`NSVisualEffectView`）、5 套高对比度配色主题（天青 / 雾蓝 / 薄荷 / 宣纸 / 暗夜）与窗口透明度实时调节（`70%–100%`）。
- **统一翻译工作台（`⌘1`）：打字、划词、截图 OCR 与智能剪贴板合一**
  - **跨应用划词翻译（`⌥D`）**：通过 macOS 辅助功能无损抓取选中文本（基于 `changeCount` 校验，绝不覆盖原剪贴板），支持应用黑名单、鼠标跟随紧凑浮窗与一键替换原文。
  - **静默直接翻译并替换（`⌥R`）**：不弹窗、不抢焦点，直接翻译当前选中文本并通过原生 CoreGraphics `⌘V` 原位回贴，自动备份恢复剪贴板并记录翻译历史。
  - **高精度截图文字识别（`⌥S`）**：原生透明截图选区支持 **窗口与 UI 区块自动吸附**（悬停自动框出文本块/面板/整窗，滚轮或 `Tab` 自由切换层级，单击即选、`空格/回车` 直接翻译，按住拖拉无缝转为自由框选）；底层调用 macOS 系统级 **实况文本（VisionKit `ImageAnalyzer`）**（跑在系统服务 `mediaanalysisd` 内，单次仅 **~117 ms**、**零常驻内存**，失败自动回退 Apple Vision），识别完立即释放图片内存并直通主翻译页，天然享有逐词精读、风格切换、术语约束、生词收藏与历史记录。
  - **图文智能剪贴板**：点击「剪贴板」自动判断文字或截图图片，图片自动 OCR 识别并对照翻译，文字直接翻译。
- **极速流式逐词高亮 + 短句意群拆解**
  - 采用紧凑逐行 SSE 流式协议，**约 1 秒点亮首词**、词汇逐个实时流入；对 DeepSeek / 百炼 / Qwen / GLM 等混合思考模型自动关闭隐藏思考链提速，内置 16 条内存 LRU 缓存实现重复切换 **0 ms** 瞬出。
  - 悬停原文任意单词即时浮现词性、音标/假名与释义；点击单词后**常亮锁定**并弹出锚定迷你词卡（朗读、收藏、详查完整词典），译文下方同步呈现短句与意群拆解。
  - **有道免 Key 极速词典卡**：英汉单词查询优先直连有道公开词典接口（~200–350 ms、零 Key 消耗，含美/英音标、词形变化与权威双语例句），未命中或其他语种自动无缝回退至当前大模型词典。
- **原生文档双语翻译（`⌘2`）：`MD / TXT / SRT / VTT / DOCX / PDF`**
  - 支持直接从访达拖拽文件到 Helio 窗口或系统原生文件选择器打开，多段并发翻译（实时进度条、随时暂停/继续、失败单段重试、双语对照/纯译文筛选）。
  - **Markdown（`.md`）**：自动保护 YAML Frontmatter、代码块、标题、列表、引用与表格结构。
  - **Word（`.docx`）**：纯 Rust 原生 XML `<w:t>` 精准替换，完整保留原文档字体样式、表格与内嵌图片排版。
  - **字幕（`.srt` / `.vtt`）**：严格保留序号与时间轴，一键导出双语字幕或纯译文字幕。
  - **PDF（`.pdf`）**：复用 `helio-vision` 调用 macOS 原生 **`PDFKit`**（零额外体积），智能拼接连字符断词与重排段落，导出整洁的双语或纯译文 Markdown。
- **丰富的免费翻译引擎矩阵、朗读与本地隐私持久化**
  - **免费 · 免 Key（开箱即用）**：**B站 Index-Translate**（默认主力大模型）、**Google 翻译**（GTX + 自动回退）、**MyMemory**（国内可直连，每日 5,000 字），外加 **有道词典** 免 Key 查词卡。
  - **免费 · 需自备 Key（设置页内置一键直达免费获取入口）**：**智谱 BigModel**（Flash 永久免费）、**硅基流动 SiliconFlow**（国内直连，7B/8B/9B 永久免费）、**魔搭社区 ModelScope**（每日约 2,000 次免费调用 72B/DeepSeek-V3）、**Groq LPU**（300+ tok/s 免费层）、**Google Gemini**（AI Studio 每日免费配额）、**OpenRouter**（免费模型池）及任意 **自定义 OpenAI 兼容接口**；每家服务商独立保存各自的 Key 与模型，随时切换不丢失。
  - 内置 3 套术语预设（Rust & 前端开发、AI 论文阅读、日语 ACG）、系统离线 `say` / OpenAI TTS 朗读、翻译历史（`⌘3`）与生词本（`⌘4`，支持 Markdown 导出），所有数据纯本地保存在 `~/.config/helio/`。

## 快捷键一览

| 快捷键 | 功能说明 |
| --- | --- |
| `⌥D` | 全局跨应用划词翻译 |
| `⌥R` | 直接翻译当前选中文本并原位替换（静默不弹窗） |
| `⌥S` | 区域框选截图高精度 OCR 识别与对照翻译 |
| `⌘↩` | 立即翻译当前输入框内容 |
| `⌘⇧C` | 复制当前译文 |
| `⌘1` / `⌘2` / `⌘3` / `⌘4` | 切换 翻译 / 文档 / 历史 / 生词本 |
| `⌘,` | 打开偏好设置与 macOS 权限引导 |
| `Esc` | 紧凑浮窗模式下隐藏回后台（编辑模式下退出编辑/约束面板） |

## 权限说明（macOS）

首次使用跨应用划词、原位替换或截图识别时，可在 Helio 的 **设置 → 快捷键与权限** 中一键直达对应系统设置页授权：

- **辅助功能（Accessibility）**：用于全局划词取词（`⌥D`）与静默翻译替换（`⌥R`）。
- **屏幕录制（Screen Recording）**：用于区域框选截图识别（`⌥S`）。
- **自动化（System Events）**：用于辅助无损触发 `⌘C` 取词并还原剪贴板。

## 本地构建与打包

环境要求：macOS（Apple Silicon / Intel）、Rust 工具链（`cargo`）、Xcode Command Line Tools（`swiftc`）。

```bash
# 运行单元测试
cargo test

# 编译 Release 二进制、原生 Swift Vision/PDFKit 助手，并打包生成 dist/Helio.app
bash scripts/bundle_macos.sh

# 启动应用
open dist/Helio.app
```

如需长期使用，可直接将打包好的 `dist/Helio.app` 拖入 `/Applications` 文件夹。

## 项目结构

```text
helio/
├── src/
│   ├── main.rs             # 程序入口、轻量 Tokio 运行时、全局快捷键注册（⌥D / ⌥R / ⌥S）
│   ├── app.rs              # CPUI 界面视图、统一翻译页、文档翻译工作区与交互状态机
│   ├── doc.rs              # 纯 Rust 多格式文档解析与原排版导出引擎（MD/TXT/SRT/VTT/DOCX/PDF）
│   ├── translate.rs        # 多引擎 SSE 流式翻译、流式逐词精读、词典卡片与思考链自动优化
│   ├── ocr.rs              # 本地 Apple Vision 与多模态 Vision 识别路由
│   ├── macos.rs            # macOS 原生窗口/毛玻璃控制、划词/静默替换、智能剪贴板、PDFKit 封装
│   ├── selection_badge.rs  # 划词悬浮触发图标
│   ├── tts.rs              # 系统离线朗读与 OpenAI TTS
│   ├── theme.rs            # 5 套主题配色与 Liquid Glass 视觉参数
│   ├── config.rs           # 持久化配置、多引擎设置、术语预设与黑名单
│   ├── history.rs          # 翻译历史存储
│   ├── vocab.rs            # 生词本管理与 Markdown 导出
│   └── tray.rs             # macOS 顶部菜单栏图标与菜单
├── swift/
│   └── helio_vision.swift  # Apple Vision OCR 常驻守护进程 + 原生透明截图选区 + PDFKit 提取
├── scripts/
│   └── bundle_macos.sh     # 一键构建与 .app 打包脚本
└── assets/                 # macOS 应用图标（.icns）与菜单栏模板图标
```

## 配置文件位置

所有本地数据默认保存在 `~/.config/helio/`，可在 **设置 → 快捷键与权限 → 在访达中打开配置文件夹** 中快速查看或备份：

- `config.json` — 外观主题、毛玻璃与透明度、翻译/TTS/OCR 引擎配置、应用黑名单
- `history.json` — 翻译历史记录（最多保留 80 条去重记录）
- `vocab.json` — 生词本收藏数据
