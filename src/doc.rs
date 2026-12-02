use std::io::{Cursor, Read, Write};
use std::path::{Path, PathBuf};

use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

use crate::macos;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DocFormat {
    Markdown,
    PlainText,
    Srt,
    Vtt,
    Docx,
    Pdf,
}

impl DocFormat {
    pub fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        match ext.as_str() {
            "md" | "markdown" => Some(Self::Markdown),
            "txt" | "text" | "log" => Some(Self::PlainText),
            "srt" => Some(Self::Srt),
            "vtt" => Some(Self::Vtt),
            "docx" => Some(Self::Docx),
            "pdf" => Some(Self::Pdf),
            _ => None,
        }
    }

    pub fn badge(self) -> &'static str {
        match self {
            Self::Markdown => "MD",
            Self::PlainText => "TXT",
            Self::Srt => "SRT",
            Self::Vtt => "VTT",
            Self::Docx => "DOCX",
            Self::Pdf => "PDF",
        }
    }

    pub fn export_extension(self) -> &'static str {
        match self {
            Self::Markdown | Self::Pdf => "md",
            Self::PlainText => "txt",
            Self::Srt => "srt",
            Self::Vtt => "vtt",
            Self::Docx => "docx",
        }
    }

    pub fn is_supported_path(path: &Path) -> bool {
        Self::from_path(path).is_some()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportMode {
    Bilingual,
    TargetOnly,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SegmentStatus {
    Pending,
    Translating,
    Done,
    Error(String),
}

#[derive(Debug, Clone)]
pub struct DocSegment {
    pub id: usize,
    pub label: String,
    pub source: String,
    pub translated: String,
    pub status: SegmentStatus,
}

#[derive(Debug, Clone)]
enum MdChunk {
    Raw(String),
    Translatable {
        prefix: String,
        kind: MdBlockKind,
        seg_id: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MdBlockKind {
    Heading,
    Quote,
    ListItem,
    Paragraph,
}

#[derive(Debug, Clone)]
enum TxtChunk {
    Raw(String),
    Translatable(usize),
}

#[derive(Debug, Clone)]
struct SubCue {
    index_line: Option<String>,
    timing_line: String,
    seg_id: usize,
}

#[derive(Debug, Clone)]
struct DocxTextRunSpan {
    /// Byte range of `<w:t ...>...</w:t>` inside `word/document.xml`
    open_start: usize,
    close_end: usize,
}

#[derive(Debug, Clone)]
struct DocxParaBinding {
    seg_id: usize,
    runs: Vec<DocxTextRunSpan>,
}

#[derive(Debug, Clone)]
struct PdfPageBinding {
    page: usize,
    seg_ids: Vec<usize>,
}

#[derive(Debug, Clone)]
enum DocStructure {
    Markdown(Vec<MdChunk>),
    PlainText(Vec<TxtChunk>),
    Subtitle {
        header: String,
        cues: Vec<SubCue>,
    },
    Docx {
        original_bytes: Vec<u8>,
        xml: String,
        bindings: Vec<DocxParaBinding>,
    },
    Pdf {
        pages: Vec<PdfPageBinding>,
    },
}

#[derive(Debug, Clone)]
pub struct LoadedDocument {
    pub path: PathBuf,
    pub file_name: String,
    pub format: DocFormat,
    pub segments: Vec<DocSegment>,
    structure: DocStructure,
}

impl LoadedDocument {
    pub fn load(path: &Path) -> Result<Self, String> {
        let format = DocFormat::from_path(path).ok_or_else(|| {
            String::from("不支持的文档格式（支持 .md / .txt / .srt / .vtt / .docx / .pdf）")
        })?;
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("document")
            .to_string();

        match format {
            DocFormat::Markdown => {
                let text = read_text_file(path)?;
                let (segments, chunks) = parse_markdown(&text);
                if segments.is_empty() {
                    return Err(String::from("该 Markdown 文件中未检测到可翻译的正文段落"));
                }
                Ok(Self {
                    path: path.to_path_buf(),
                    file_name,
                    format,
                    segments,
                    structure: DocStructure::Markdown(chunks),
                })
            }
            DocFormat::PlainText => {
                let text = read_text_file(path)?;
                let (segments, chunks) = parse_plain_text(&text);
                if segments.is_empty() {
                    return Err(String::from("该文本文件为空，没有可翻译的内容"));
                }
                Ok(Self {
                    path: path.to_path_buf(),
                    file_name,
                    format,
                    segments,
                    structure: DocStructure::PlainText(chunks),
                })
            }
            DocFormat::Srt | DocFormat::Vtt => {
                let text = read_text_file(path)?;
                let (header, cues, segments) = parse_subtitle(&text, format == DocFormat::Vtt);
                if segments.is_empty() {
                    return Err(String::from("未解析到有效字幕条，请检查 SRT/VTT 文件格式"));
                }
                Ok(Self {
                    path: path.to_path_buf(),
                    file_name,
                    format,
                    segments,
                    structure: DocStructure::Subtitle { header, cues },
                })
            }
            DocFormat::Docx => {
                let bytes = std::fs::read(path).map_err(|e| format!("读取 DOCX 失败: {e}"))?;
                parse_docx_bytes(path.to_path_buf(), file_name, bytes)
            }
            DocFormat::Pdf => {
                let pages = macos::extract_pdf_pages(path)?;
                if pages.is_empty() {
                    return Err(String::from(
                        "该 PDF 未检测到可选中文本层（可能是扫描图片版 PDF，建议直接用 ⌥S 截图识别）",
                    ));
                }
                let (segments, page_bindings) = parse_pdf_pages(&pages);
                if segments.is_empty() {
                    return Err(String::from("该 PDF 中未检测到有效正文段落"));
                }
                Ok(Self {
                    path: path.to_path_buf(),
                    file_name,
                    format,
                    segments,
                    structure: DocStructure::Pdf {
                        pages: page_bindings,
                    },
                })
            }
        }
    }

    pub fn done_count(&self) -> usize {
        self.segments
            .iter()
            .filter(|s| matches!(s.status, SegmentStatus::Done))
            .count()
    }

    pub fn error_count(&self) -> usize {
        self.segments
            .iter()
            .filter(|s| matches!(s.status, SegmentStatus::Error(_)))
            .count()
    }

    pub fn total_chars(&self) -> usize {
        self.segments
            .iter()
            .map(|s| s.source.chars().count())
            .sum()
    }

    pub fn suggested_export_filename(&self, target_tag: &str, mode: ExportMode) -> String {
        let stem = self
            .path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("translated");
        let suffix = match mode {
            ExportMode::Bilingual => format!("{target_tag}-bilingual"),
            ExportMode::TargetOnly => target_tag.to_string(),
        };
        format!("{stem}.{suffix}.{}", self.format.export_extension())
    }

    /// Render plain text / Markdown copy string for clipboard copying.
    pub fn render_copy_text(&self, mode: ExportMode) -> String {
        match &self.structure {
            DocStructure::Markdown(chunks) => render_markdown(chunks, &self.segments, mode),
            DocStructure::PlainText(chunks) => render_plain_text(chunks, &self.segments, mode),
            DocStructure::Subtitle { header, cues } => {
                render_subtitle(header, cues, &self.segments, mode)
            }
            DocStructure::Pdf { pages } => render_pdf_markdown(pages, &self.segments, mode),
            DocStructure::Docx { .. } => {
                let mut out = String::new();
                for seg in &self.segments {
                    let tr = seg.effective_translated();
                    match mode {
                        ExportMode::TargetOnly => {
                            out.push_str(tr);
                            out.push_str("\n\n");
                        }
                        ExportMode::Bilingual => {
                            out.push_str(&seg.source);
                            out.push('\n');
                            out.push_str(tr);
                            out.push_str("\n\n");
                        }
                    }
                }
                out.trim_end().to_string()
            }
        }
    }

    /// Export translated document to disk in its native format (or Markdown for PDF).
    pub fn export_to_path(&self, out_path: &Path, mode: ExportMode) -> Result<(), String> {
        match &self.structure {
            DocStructure::Docx {
                original_bytes,
                xml,
                bindings,
            } => {
                let is_md = out_path
                    .extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("md") || e.eq_ignore_ascii_case("txt"));
                if is_md {
                    let content = self.render_copy_text(mode);
                    std::fs::write(out_path, content)
                        .map_err(|e| format!("写入文件失败: {e}"))?;
                    return Ok(());
                }
                let docx_bytes =
                    rebuild_docx_bytes(original_bytes, xml, bindings, &self.segments, mode)?;
                std::fs::write(out_path, docx_bytes).map_err(|e| format!("写入 DOCX 失败: {e}"))
            }
            _ => {
                let content = self.render_copy_text(mode);
                std::fs::write(out_path, content).map_err(|e| format!("写入文件失败: {e}"))
            }
        }
    }
}

impl DocSegment {
    fn effective_translated(&self) -> &str {
        if self.translated.trim().is_empty() {
            &self.source
        } else {
            self.translated.trim()
        }
    }
}

fn read_text_file(path: &Path) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("读取文件失败: {e}"))?;
    let text = String::from_utf8_lossy(&bytes);
    let cleaned = text.trim_start_matches('\u{feff}').replace("\r\n", "\n");
    Ok(cleaned)
}

fn is_cjk(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3000..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xAC00..=0xD7AF | 0xFF00..=0xFFEF
    )
}

fn has_meaningful_text(s: &str) -> bool {
    s.chars().any(|c| c.is_alphabetic() || is_cjk(c))
}

/// Split overly long text blocks (> 1200 chars) on sentence/newline boundaries so LLM latency stays snappy.
fn split_long_text(text: &str, max_chars: usize) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.chars().count() <= max_chars {
        return vec![trimmed.to_string()];
    }
    let mut parts = Vec::new();
    let mut current = String::new();
    let mut current_len = 0usize;

    for line in trimmed.split('\n') {
        let line_len = line.chars().count();
        if current_len > 0 && current_len + line_len + 1 > max_chars {
            parts.push(current.trim().to_string());
            current.clear();
            current_len = 0;
        }
        if line_len > max_chars {
            // Split on sentence boundaries inside a mega-paragraph
            let mut sent = String::new();
            let mut sent_len = 0usize;
            for ch in line.chars() {
                sent.push(ch);
                sent_len += 1;
                let is_end = matches!(ch, '.' | '!' | '?' | '。' | '！' | '？' | ';');
                if is_end && sent_len >= max_chars / 2 {
                    if current_len > 0 && current_len + sent_len > max_chars {
                        parts.push(current.trim().to_string());
                        current.clear();
                        current_len = 0;
                    }
                    current.push_str(&sent);
                    current_len += sent_len;
                    sent.clear();
                    sent_len = 0;
                }
            }
            if !sent.is_empty() {
                if current_len > 0 && current_len + sent_len > max_chars {
                    parts.push(current.trim().to_string());
                    current.clear();
                    current_len = 0;
                }
                current.push_str(&sent);
                current_len += sent_len;
            }
        } else {
            if !current.is_empty() {
                current.push('\n');
                current_len += 1;
            }
            current.push_str(line);
            current_len += line_len;
        }
    }
    if !current.trim().is_empty() {
        parts.push(current.trim().to_string());
    }
    parts
}

// =========================================================================
// 1. Markdown Parser & Renderer (preserves frontmatter, code blocks, syntax)
// =========================================================================

fn parse_markdown_prefix(line: &str) -> Option<(String, &str, MdBlockKind)> {
    let trimmed = line.trim_start();
    let indent_len = line.len() - trimmed.len();
    let indent = &line[..indent_len];

    // ATX Headings (# .. ###### )
    let hashes = trimmed.chars().take_while(|&c| c == '#').count();
    if (1..=6).contains(&hashes) {
        let after = &trimmed[hashes..];
        if after.starts_with(' ') || after.starts_with('\t') {
            let content = after.trim_start();
            let prefix = format!("{indent}{} ", "#".repeat(hashes));
            return Some((prefix, content, MdBlockKind::Heading));
        }
    }

    // Blockquote (> )
    if let Some(rest) = trimmed.strip_prefix("> ") {
        return Some((format!("{indent}> "), rest, MdBlockKind::Quote));
    }

    // Unordered list (- , * , + )
    for marker in ["- [ ] ", "- [x] ", "- [X] ", "- ", "* ", "+ "] {
        if let Some(rest) = trimmed.strip_prefix(marker) {
            return Some((format!("{indent}{marker}"), rest, MdBlockKind::ListItem));
        }
    }

    // Ordered list (1. , 2) )
    let digits = trimmed.chars().take_while(|c| c.is_ascii_digit()).count();
    if digits > 0 && digits <= 5 {
        let after = &trimmed[digits..];
        if let Some(rest) = after.strip_prefix(". ").or_else(|| after.strip_prefix(") ")) {
            let marker = &trimmed[..digits + 2];
            return Some((format!("{indent}{marker}"), rest, MdBlockKind::ListItem));
        }
    }

    None
}

fn is_md_structural_raw_line(trimmed: &str) -> bool {
    if trimmed.is_empty() {
        return true;
    }
    // Horizontal rule
    if trimmed.len() >= 3
        && (trimmed.chars().all(|c| c == '-' || c == ' ')
            || trimmed.chars().all(|c| c == '*' || c == ' ')
            || trimmed.chars().all(|c| c == '_' || c == ' '))
    {
        return true;
    }
    // Markdown table separator row like | --- | :---: |
    if trimmed.starts_with('|')
        && trimmed
            .chars()
            .all(|c| matches!(c, '|' | '-' | ':' | ' ' | '\t'))
    {
        return true;
    }
    // Pure image line `![alt](url)` or HTML comment/tag line
    if (trimmed.starts_with("![") && trimmed.ends_with(')'))
        || (trimmed.starts_with("<!--") && trimmed.ends_with("-->"))
        || (trimmed.starts_with('<') && trimmed.ends_with('>') && !trimmed.contains(' '))
    {
        return true;
    }
    false
}

fn parse_markdown(text: &str) -> (Vec<DocSegment>, Vec<MdChunk>) {
    let lines: Vec<&str> = text.lines().collect();
    let mut segments = Vec::new();
    let mut chunks = Vec::new();
    let mut i = 0usize;

    // Preserve YAML frontmatter untouched
    if lines.first().is_some_and(|l| l.trim() == "---") {
        let mut fm_end = None;
        for (idx, l) in lines.iter().enumerate().skip(1) {
            if l.trim() == "---" || l.trim() == "..." {
                fm_end = Some(idx);
                break;
            }
        }
        if let Some(end) = fm_end {
            chunks.push(MdChunk::Raw(lines[..=end].join("\n")));
            i = end + 1;
        }
    }

    let mut para_buf: Vec<&str> = Vec::new();
    let flush_para = |para_buf: &mut Vec<&str>,
                      segments: &mut Vec<DocSegment>,
                      chunks: &mut Vec<MdChunk>| {
        if para_buf.is_empty() {
            return;
        }
        let joined = para_buf.join("\n");
        para_buf.clear();
        if !has_meaningful_text(&joined) {
            chunks.push(MdChunk::Raw(joined));
            return;
        }
        for part in split_long_text(&joined, 1200) {
            let id = segments.len();
            segments.push(DocSegment {
                id,
                label: format!("#{}", id + 1),
                source: part,
                translated: String::new(),
                status: SegmentStatus::Pending,
            });
            chunks.push(MdChunk::Translatable {
                prefix: String::new(),
                kind: MdBlockKind::Paragraph,
                seg_id: id,
            });
        }
    };

    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();

        // Fenced code block (``` or ~~~)
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            flush_para(&mut para_buf, &mut segments, &mut chunks);
            let fence = if trimmed.starts_with("```") {
                "```"
            } else {
                "~~~"
            };
            let start = i;
            i += 1;
            while i < lines.len() && !lines[i].trim().starts_with(fence) {
                i += 1;
            }
            if i < lines.len() {
                i += 1;
            }
            chunks.push(MdChunk::Raw(lines[start..i].join("\n")));
            continue;
        }

        if is_md_structural_raw_line(trimmed) {
            flush_para(&mut para_buf, &mut segments, &mut chunks);
            chunks.push(MdChunk::Raw(line.to_string()));
            i += 1;
            continue;
        }

        // Heading / List item / Blockquote line
        if let Some((prefix, content, kind)) = parse_markdown_prefix(line) {
            flush_para(&mut para_buf, &mut segments, &mut chunks);
            if has_meaningful_text(content) {
                let id = segments.len();
                let label = match kind {
                    MdBlockKind::Heading => format!("标题 · #{}", id + 1),
                    MdBlockKind::Quote => format!("引用 · #{}", id + 1),
                    MdBlockKind::ListItem => format!("列表 · #{}", id + 1),
                    MdBlockKind::Paragraph => format!("#{}", id + 1),
                };
                segments.push(DocSegment {
                    id,
                    label,
                    source: content.trim().to_string(),
                    translated: String::new(),
                    status: SegmentStatus::Pending,
                });
                chunks.push(MdChunk::Translatable {
                    prefix,
                    kind,
                    seg_id: id,
                });
            } else {
                chunks.push(MdChunk::Raw(line.to_string()));
            }
            i += 1;
            continue;
        }

        // Markdown table data row -> keep cell pipes intact as single translatable segment
        if trimmed.starts_with('|') && trimmed.ends_with('|') {
            flush_para(&mut para_buf, &mut segments, &mut chunks);
            if has_meaningful_text(trimmed) {
                let id = segments.len();
                segments.push(DocSegment {
                    id,
                    label: format!("表格 · #{}", id + 1),
                    source: trimmed.to_string(),
                    translated: String::new(),
                    status: SegmentStatus::Pending,
                });
                chunks.push(MdChunk::Translatable {
                    prefix: String::new(),
                    kind: MdBlockKind::Paragraph,
                    seg_id: id,
                });
            } else {
                chunks.push(MdChunk::Raw(line.to_string()));
            }
            i += 1;
            continue;
        }

        para_buf.push(line);
        i += 1;
    }

    flush_para(&mut para_buf, &mut segments, &mut chunks);
    (segments, chunks)
}

fn render_markdown(chunks: &[MdChunk], segments: &[DocSegment], mode: ExportMode) -> String {
    let mut lines = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        match chunk {
            MdChunk::Raw(raw) => lines.push(raw.clone()),
            MdChunk::Translatable {
                prefix,
                kind,
                seg_id,
            } => {
                let seg = &segments[*seg_id];
                let tr = seg.effective_translated();
                match mode {
                    ExportMode::TargetOnly => lines.push(format!("{prefix}{tr}")),
                    ExportMode::Bilingual => match kind {
                        MdBlockKind::Heading => {
                            lines.push(format!("{prefix}{}\n{prefix}{tr}", seg.source));
                        }
                        MdBlockKind::Quote => {
                            lines.push(format!("{prefix}{}\n{prefix}{tr}", seg.source));
                        }
                        MdBlockKind::ListItem => {
                            let indent: String =
                                prefix.chars().take_while(|c| c.is_whitespace()).collect();
                            lines.push(format!("{prefix}{}\n{indent}  {tr}", seg.source));
                        }
                        MdBlockKind::Paragraph => {
                            lines.push(format!("{}\n\n{tr}", seg.source));
                        }
                    },
                }
            }
        }
    }
    lines.join("\n")
}

// =========================================================================
// 2. Plain Text Parser & Renderer
// =========================================================================

fn parse_plain_text(text: &str) -> (Vec<DocSegment>, Vec<TxtChunk>) {
    let mut segments = Vec::new();
    let mut chunks = Vec::new();
    let mut para = Vec::new();

    let flush = |para: &mut Vec<&str>, segments: &mut Vec<DocSegment>, chunks: &mut Vec<TxtChunk>| {
        if para.is_empty() {
            return;
        }
        let joined = para.join("\n");
        para.clear();
        if !has_meaningful_text(&joined) {
            chunks.push(TxtChunk::Raw(joined));
            return;
        }
        for part in split_long_text(&joined, 1200) {
            let id = segments.len();
            segments.push(DocSegment {
                id,
                label: format!("#{}", id + 1),
                source: part,
                translated: String::new(),
                status: SegmentStatus::Pending,
            });
            chunks.push(TxtChunk::Translatable(id));
        }
    };

    for line in text.lines() {
        if line.trim().is_empty() {
            flush(&mut para, &mut segments, &mut chunks);
            chunks.push(TxtChunk::Raw(String::new()));
        } else {
            para.push(line);
        }
    }
    flush(&mut para, &mut segments, &mut chunks);
    (segments, chunks)
}

fn render_plain_text(chunks: &[TxtChunk], segments: &[DocSegment], mode: ExportMode) -> String {
    let mut out = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        match chunk {
            TxtChunk::Raw(r) => out.push(r.clone()),
            TxtChunk::Translatable(id) => {
                let seg = &segments[*id];
                let tr = seg.effective_translated();
                match mode {
                    ExportMode::TargetOnly => out.push(tr.to_string()),
                    ExportMode::Bilingual => out.push(format!("{}\n{tr}", seg.source)),
                }
            }
        }
    }
    out.join("\n")
}

// =========================================================================
// 3. SRT / VTT Subtitle Parser & Renderer (100% timestamp preservation)
// =========================================================================

fn parse_subtitle(text: &str, is_vtt: bool) -> (String, Vec<SubCue>, Vec<DocSegment>) {
    let mut header = String::new();
    let mut cues = Vec::new();
    let mut segments = Vec::new();

    let mut blocks: Vec<Vec<&str>> = Vec::new();
    let mut cur: Vec<&str> = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            if !cur.is_empty() {
                blocks.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(line);
        }
    }
    if !cur.is_empty() {
        blocks.push(cur);
    }

    for (b_idx, block) in blocks.iter().enumerate() {
        if is_vtt && b_idx == 0 && block[0].trim_start().starts_with("WEBVTT") {
            header = block.join("\n");
            continue;
        }
        let Some(time_pos) = block.iter().position(|l| l.contains("-->")) else {
            if is_vtt && header.is_empty() {
                header = block.join("\n");
            }
            continue;
        };
        let index_line = if time_pos > 0 {
            Some(block[..time_pos].join("\n"))
        } else {
            None
        };
        let timing_line = block[time_pos].trim().to_string();
        let body = block[time_pos + 1..].join("\n").trim().to_string();
        if body.is_empty() {
            continue;
        }
        let id = segments.len();
        let short_time = timing_line
            .split("-->")
            .next()
            .map(str::trim)
            .unwrap_or(&timing_line);
        segments.push(DocSegment {
            id,
            label: format!("#{} · {short_time}", id + 1),
            source: body,
            translated: String::new(),
            status: SegmentStatus::Pending,
        });
        cues.push(SubCue {
            index_line,
            timing_line,
            seg_id: id,
        });
    }

    if is_vtt && header.is_empty() {
        header = String::from("WEBVTT");
    }
    (header, cues, segments)
}

fn render_subtitle(
    header: &str,
    cues: &[SubCue],
    segments: &[DocSegment],
    mode: ExportMode,
) -> String {
    let mut out = String::new();
    if !header.is_empty() {
        out.push_str(header);
        out.push_str("\n\n");
    }
    for cue in cues {
        if let Some(idx) = &cue.index_line {
            out.push_str(idx);
            out.push('\n');
        }
        out.push_str(&cue.timing_line);
        out.push('\n');
        let seg = &segments[cue.seg_id];
        let tr = seg.effective_translated();
        match mode {
            ExportMode::TargetOnly => {
                out.push_str(tr);
            }
            ExportMode::Bilingual => {
                out.push_str(&seg.source);
                out.push('\n');
                out.push_str(tr);
            }
        }
        out.push_str("\n\n");
    }
    out
}

// =========================================================================
// 4. Native Pure-Rust DOCX Parser & Format-Preserving Exporter
// =========================================================================

fn xml_unescape(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        rest = &rest[amp + 1..];
        if let Some(semi) = rest.find(';') {
            let entity = &rest[..semi];
            match entity {
                "amp" => out.push('&'),
                "lt" => out.push('<'),
                "gt" => out.push('>'),
                "quot" => out.push('"'),
                "apos" => out.push('\''),
                _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                    if let Some(ch) = u32::from_str_radix(&entity[2..], 16)
                        .ok()
                        .and_then(char::from_u32)
                    {
                        out.push(ch);
                    }
                }
                _ if entity.starts_with('#') => {
                    if let Some(ch) = entity[1..].parse::<u32>().ok().and_then(char::from_u32) {
                        out.push(ch);
                    }
                }
                _ => {
                    out.push('&');
                    out.push_str(entity);
                    out.push(';');
                }
            }
            rest = &rest[semi + 1..];
        } else {
            out.push('&');
        }
    }
    out.push_str(rest);
    out
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Find `<w:p>` / `<w:p ...>...</w:p>` paragraphs in `word/document.xml` and bind their `<w:t>` runs.
/// Replacing ONLY `<w:t>` elements during export preserves 100% of images, drawings, styles, tables,
/// fonts, and hyperlinks intact inside the original `.docx` archive!
fn parse_docx_xml(xml: &str) -> (Vec<DocSegment>, Vec<DocxParaBinding>) {
    let mut segments = Vec::new();
    let mut bindings = Vec::new();
    let mut cursor = 0usize;

    while let Some(rel_p) = xml[cursor..].find("<w:p") {
        let p_start = cursor + rel_p;
        let after_tag = p_start + 4;
        // Guard against `<w:pPr>`, `<w:pStyle>`, `<w:pBdr>`, etc.
        let next_byte = xml.as_bytes().get(after_tag).copied();
        if !matches!(next_byte, Some(b'>' | b' ' | b'\t' | b'\n' | b'\r' | b'/')) {
            cursor = after_tag;
            continue;
        }
        let Some(rel_gt) = xml[after_tag..].find('>') else {
            break;
        };
        let open_end = after_tag + rel_gt + 1;
        // Self-closing `<w:p/>`
        if xml.as_bytes().get(open_end.saturating_sub(2)) == Some(&b'/') {
            cursor = open_end;
            continue;
        }
        let Some(rel_close) = xml[open_end..].find("</w:p>") else {
            break;
        };
        let p_body_end = open_end + rel_close;
        let p_end = p_body_end + "</w:p>".len();

        // Collect all `<w:t ...>...</w:t>` runs inside this paragraph
        let mut runs = Vec::new();
        let mut text = String::new();
        let mut scan = open_end;
        while scan < p_body_end {
            let slice = &xml[scan..p_body_end];
            let Some(rel_t) = slice.find("<w:t") else {
                break;
            };
            let t_start = scan + rel_t;
            let t_after = t_start + 4;
            let tb = xml.as_bytes().get(t_after).copied();
            if !matches!(tb, Some(b'>' | b' ' | b'\t' | b'\n' | b'\r')) {
                scan = t_after;
                continue;
            }
            let Some(rel_t_gt) = xml[t_after..p_body_end].find('>') else {
                break;
            };
            let content_start = t_after + rel_t_gt + 1;
            if xml.as_bytes().get(content_start.saturating_sub(2)) == Some(&b'/') {
                scan = content_start;
                continue;
            }
            let Some(rel_t_close) = xml[content_start..p_body_end].find("</w:t>") else {
                break;
            };
            let content_end = content_start + rel_t_close;
            let close_end = content_end + "</w:t>".len();

            text.push_str(&xml_unescape(&xml[content_start..content_end]));
            runs.push(DocxTextRunSpan {
                open_start: t_start,
                close_end,
            });
            scan = close_end;
        }

        let trimmed = text.trim();
        if !runs.is_empty() && has_meaningful_text(trimmed) {
            let id = segments.len();
            segments.push(DocSegment {
                id,
                label: format!("段落 #{}", id + 1),
                source: trimmed.to_string(),
                translated: String::new(),
                status: SegmentStatus::Pending,
            });
            bindings.push(DocxParaBinding { seg_id: id, runs });
        }

        cursor = p_end;
    }

    (segments, bindings)
}

fn parse_docx_bytes(
    path: PathBuf,
    file_name: String,
    bytes: Vec<u8>,
) -> Result<LoadedDocument, String> {
    let mut archive =
        ZipArchive::new(Cursor::new(&bytes)).map_err(|e| format!("DOCX 文件结构损坏: {e}"))?;
    let mut xml = String::new();
    {
        let mut doc_xml = archive
            .by_name("word/document.xml")
            .map_err(|_| String::from("DOCX 中缺少 word/document.xml 正文"))?;
        doc_xml
            .read_to_string(&mut xml)
            .map_err(|e| format!("读取 DOCX 正文 XML 失败: {e}"))?;
    }

    let (segments, bindings) = parse_docx_xml(&xml);
    if segments.is_empty() {
        return Err(String::from("该 DOCX 文档中未检测到可翻译的正文段落"));
    }

    Ok(LoadedDocument {
        path,
        file_name,
        format: DocFormat::Docx,
        segments,
        structure: DocStructure::Docx {
            original_bytes: bytes,
            xml,
            bindings,
        },
    })
}

fn format_docx_wt_replacement(text: &str) -> String {
    let lines: Vec<&str> = text.split('\n').collect();
    if lines.len() <= 1 {
        return format!("<w:t xml:space=\"preserve\">{}</w:t>", xml_escape(text));
    }
    // Emit valid OOXML line breaks between original and translated lines inside the same styled run!
    let mut out = String::new();
    for (idx, line) in lines.iter().enumerate() {
        if idx > 0 {
            out.push_str("<w:br/>");
        }
        out.push_str("<w:t xml:space=\"preserve\">");
        out.push_str(&xml_escape(line));
        out.push_str("</w:t>");
    }
    out
}

fn rebuild_docx_bytes(
    original_bytes: &[u8],
    xml: &str,
    bindings: &[DocxParaBinding],
    segments: &[DocSegment],
    mode: ExportMode,
) -> Result<Vec<u8>, String> {
    // Collect `(start, end, replacement)` edits across all `<w:t>` runs in ascending byte order
    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    for b in bindings {
        let seg = &segments[b.seg_id];
        let tr = seg.effective_translated();
        let new_text = match mode {
            ExportMode::TargetOnly => tr.to_string(),
            ExportMode::Bilingual => format!("{}\n{tr}", seg.source),
        };
        for (idx, run) in b.runs.iter().enumerate() {
            if idx == 0 {
                edits.push((
                    run.open_start,
                    run.close_end,
                    format_docx_wt_replacement(&new_text),
                ));
            } else {
                edits.push((run.open_start, run.close_end, String::from("<w:t></w:t>")));
            }
        }
    }
    edits.sort_by_key(|(s, _, _)| *s);

    let mut new_xml = String::with_capacity(xml.len() + xml.len() / 2);
    let mut pos = 0usize;
    for (start, end, repl) in edits {
        if start >= pos && end <= xml.len() {
            new_xml.push_str(&xml[pos..start]);
            new_xml.push_str(&repl);
            pos = end;
        }
    }
    new_xml.push_str(&xml[pos..]);

    // Repack every entry of the original DOCX zip verbatim, replacing only `word/document.xml`
    let mut src_zip = ZipArchive::new(Cursor::new(original_bytes))
        .map_err(|e| format!("重打包 DOCX 失败: {e}"))?;
    let mut out_buf = Cursor::new(Vec::with_capacity(original_bytes.len() + 16384));
    {
        let mut dst_zip = ZipWriter::new(&mut out_buf);
        let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
        for i in 0..src_zip.len() {
            let mut file = src_zip
                .by_index(i)
                .map_err(|e| format!("读取 DOCX 条目失败: {e}"))?;
            let name = file.name().to_string();
            if name == "word/document.xml" {
                dst_zip
                    .start_file(&name, opts)
                    .map_err(|e| format!("写入 DOCX 正文失败: {e}"))?;
                dst_zip
                    .write_all(new_xml.as_bytes())
                    .map_err(|e| format!("写入 DOCX 正文失败: {e}"))?;
            } else if file.is_dir() {
                dst_zip
                    .add_directory(&name, opts)
                    .map_err(|e| format!("写入 DOCX 目录失败: {e}"))?;
            } else {
                let mut data = Vec::with_capacity(file.size() as usize);
                file.read_to_end(&mut data)
                    .map_err(|e| format!("拷贝 DOCX 资源失败: {e}"))?;
                dst_zip
                    .start_file(&name, opts)
                    .map_err(|e| format!("写入 DOCX 资源失败: {e}"))?;
                dst_zip
                    .write_all(&data)
                    .map_err(|e| format!("写入 DOCX 资源失败: {e}"))?;
            }
        }
        dst_zip
            .finish()
            .map_err(|e| format!("完成 DOCX 压缩失败: {e}"))?;
    }
    Ok(out_buf.into_inner())
}

// =========================================================================
// 5. Native PDFKit Reflow Parser & Markdown Renderer
// =========================================================================

/// Smartly reflow hard-wrapped PDF text lines into natural prose paragraphs:
/// - Rejoins end-of-line English hyphenation (`architec-\nture` -> `architecture`)
/// - Splits paragraphs on blank lines or sentence-ending breaks
fn reflow_pdf_paragraphs(raw_page_text: &str) -> Vec<String> {
    let normalized = raw_page_text.replace("\r\n", "\n");

    let mut paras = Vec::new();
    let mut cur = String::new();

    for raw_line in normalized.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            if !cur.trim().is_empty() {
                paras.push(std::mem::take(&mut cur));
            }
            continue;
        }

        // Bullet or numbered list starts a fresh paragraph
        let starts_list = line.starts_with("• ")
            || line.starts_with("- ")
            || line.starts_with("* ")
            || (line.chars().next().is_some_and(|c| c.is_ascii_digit())
                && (line.contains(". ") || line.contains(") "))
                && line.chars().take(4).all(|c| c.is_ascii_digit() || c == '.' || c == ')' || c == ' '));
        if starts_list && !cur.is_empty() {
            paras.push(std::mem::take(&mut cur));
        }

        if cur.is_empty() {
            cur.push_str(line);
        } else if cur.ends_with('-')
            && line.chars().next().is_some_and(|c| c.is_ascii_lowercase())
        {
            // Rejoin hyphenated word wrap
            cur.pop();
            cur.push_str(line);
        } else {
            let prev_ch = cur.chars().last().unwrap_or(' ');
            let next_ch = line.chars().next().unwrap_or(' ');
            if !is_cjk(prev_ch) && !is_cjk(next_ch) {
                cur.push(' ');
            }
            cur.push_str(line);
        }

        // If line clearly ends a sentence and is short enough to look like paragraph end
        let ends_sentence = matches!(
            line.chars().last(),
            Some('.' | '!' | '?' | '。' | '！' | '？')
        );
        if ends_sentence && line.chars().count() < 48 && cur.chars().count() > 60 {
            paras.push(std::mem::take(&mut cur));
        }
    }

    if !cur.trim().is_empty() {
        paras.push(cur);
    }

    paras
        .into_iter()
        .filter(|p| has_meaningful_text(p))
        .flat_map(|p| split_long_text(&p, 1200))
        .collect()
}

fn parse_pdf_pages(pages: &[macos::PdfPageText]) -> (Vec<DocSegment>, Vec<PdfPageBinding>) {
    let mut segments = Vec::new();
    let mut bindings = Vec::new();

    for p in pages {
        let paras = reflow_pdf_paragraphs(&p.text);
        if paras.is_empty() {
            continue;
        }
        let mut seg_ids = Vec::with_capacity(paras.len());
        for para in paras {
            let id = segments.len();
            segments.push(DocSegment {
                id,
                label: format!("第 {} 页 · #{}", p.page, id + 1),
                source: para,
                translated: String::new(),
                status: SegmentStatus::Pending,
            });
            seg_ids.push(id);
        }
        bindings.push(PdfPageBinding {
            page: p.page,
            seg_ids,
        });
    }

    (segments, bindings)
}

fn render_pdf_markdown(
    pages: &[PdfPageBinding],
    segments: &[DocSegment],
    mode: ExportMode,
) -> String {
    let mut out = String::new();
    for (idx, p) in pages.iter().enumerate() {
        if idx > 0 {
            out.push_str("\n---\n\n");
        }
        out.push_str(&format!("## 第 {} 页\n\n", p.page));
        for &seg_id in &p.seg_ids {
            let seg = &segments[seg_id];
            let tr = seg.effective_translated();
            match mode {
                ExportMode::TargetOnly => {
                    out.push_str(tr);
                    out.push_str("\n\n");
                }
                ExportMode::Bilingual => {
                    out.push_str(&seg.source);
                    out.push_str("\n\n");
                    out.push_str(tr);
                    out.push_str("\n\n");
                }
            }
        }
    }
    out.trim_end().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markdown_preserves_frontmatter_code_blocks_and_structure() {
        let md = "---\ntitle: Demo\n---\n\n# Hello World\n\n```rust\nfn main() {}\n```\n\n- Fast native app\n\nA simple paragraph.";
        let (mut segs, chunks) = parse_markdown(md);
        assert_eq!(segs.len(), 3);
        assert_eq!(segs[0].source, "Hello World");
        assert_eq!(segs[1].source, "Fast native app");
        assert_eq!(segs[2].source, "A simple paragraph.");

        segs[0].translated = "你好世界".into();
        segs[1].translated = "极速原生应用".into();
        segs[2].translated = "一个简单段落。".into();

        let target_only = render_markdown(&chunks, &segs, ExportMode::TargetOnly);
        assert!(target_only.contains("title: Demo"));
        assert!(target_only.contains("```rust\nfn main() {}\n```"));
        assert!(target_only.contains("# 你好世界"));
        assert!(target_only.contains("- 极速原生应用"));
        assert!(target_only.contains("一个简单段落。"));

        let bilingual = render_markdown(&chunks, &segs, ExportMode::Bilingual);
        assert!(bilingual.contains("# Hello World\n# 你好世界"));
        assert!(bilingual.contains("- Fast native app\n  极速原生应用"));
    }

    #[test]
    fn srt_preserves_indices_and_timestamps_for_bilingual_subtitles() {
        let srt = "1\n00:00:01,000 --> 00:00:03,500\nHello there.\n\n2\n00:00:04,000 --> 00:00:06,200\nWelcome to Helio.\n";
        let (header, cues, mut segs) = parse_subtitle(srt, false);
        assert!(header.is_empty());
        assert_eq!(segs.len(), 2);
        segs[0].translated = "你好。".into();
        segs[1].translated = "欢迎使用 Helio。".into();

        let bilingual = render_subtitle(&header, &cues, &segs, ExportMode::Bilingual);
        assert!(bilingual.contains("00:00:01,000 --> 00:00:03,500\nHello there.\n你好。"));
        assert!(bilingual.contains("00:00:04,000 --> 00:00:06,200\nWelcome to Helio.\n欢迎使用 Helio。"));
    }

    #[test]
    fn docx_roundtrip_preserves_styles_drawings_and_xml_entities() {
        // Build a genuine in-memory .docx ZIP archive
        let doc_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Helio &amp; </w:t></w:r><w:r><w:t>Rust</w:t></w:r></w:p>
    <w:p><w:r><w:drawing><wp:inline/></w:drawing></w:r><w:r><w:t>Fast &lt;30MB&gt; app.</w:t></w:r></w:p>
  </w:body>
</w:document>"#;

        let mut cursor = Cursor::new(Vec::new());
        {
            let mut z = ZipWriter::new(&mut cursor);
            let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
            z.start_file("word/document.xml", opts).unwrap();
            z.write_all(doc_xml.as_bytes()).unwrap();
            z.start_file("[Content_Types].xml", opts).unwrap();
            z.write_all(b"<Types/>").unwrap();
            z.finish().unwrap();
        }
        let orig_bytes = cursor.into_inner();
        let mut doc = parse_docx_bytes(PathBuf::from("test.docx"), "test.docx".into(), orig_bytes)
            .expect("docx parse should succeed");
        assert_eq!(doc.segments.len(), 2);
        assert_eq!(doc.segments[0].source, "Helio & Rust");
        assert_eq!(doc.segments[1].source, "Fast <30MB> app.");

        doc.segments[0].translated = "Helio 与 Rust".into();
        doc.segments[1].translated = "小于 <30MB> 的极速应用。".into();

        let DocStructure::Docx {
            original_bytes,
            xml,
            bindings,
        } = &doc.structure
        else {
            panic!("expected Docx");
        };
        let rebuilt =
            rebuild_docx_bytes(original_bytes, xml, bindings, &doc.segments, ExportMode::Bilingual)
                .expect("docx rebuild should succeed");

        let mut z2 = ZipArchive::new(Cursor::new(&rebuilt)).unwrap();
        let mut out_xml = String::new();
        z2.by_name("word/document.xml")
            .unwrap()
            .read_to_string(&mut out_xml)
            .unwrap();
        assert!(out_xml.contains("<w:pStyle w:val=\"Heading1\"/>"));
        assert!(out_xml.contains("<w:drawing><wp:inline/></w:drawing>"));
        assert!(out_xml.contains("Helio &amp; Rust</w:t><w:br/><w:t xml:space=\"preserve\">Helio 与 Rust</w:t>"));
        assert!(out_xml.contains("小于 &lt;30MB&gt; 的极速应用。"));
    }

    #[test]
    fn pdf_reflow_rejoins_hyphenated_words_and_splits_paragraphs() {
        let raw = "Modern architec-\nture keeps memory low.\n\nSecond paragraph\ncontinues cleanly.";
        let paras = reflow_pdf_paragraphs(raw);
        assert_eq!(paras.len(), 2);
        assert_eq!(paras[0], "Modern architecture keeps memory low.");
        assert_eq!(paras[1], "Second paragraph continues cleanly.");
    }
}
