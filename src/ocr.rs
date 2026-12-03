//! Cross-platform OS-native OCR adapter:
//! - macOS: Apple Vision OCR (`helio-vision` on-demand daemon) for high-accuracy offline text recognition.
//! - Windows: Built-in WinRT `Windows.Media.Ocr.OcrEngine` (Windows 10/11, zero external install).
//! - Linux: Local `tesseract` CLI if available.
//!
//! Cloud / cross-platform Multimodal Vision LLM OCR (`OcrProvider::VisionLlm` or `Auto` fallback)
//! is handled via `translate::stream_translate_image`.

use crate::macos::OcrBlock;

/// Human-readable description of the native offline OCR engine on the current OS.
pub fn system_ocr_label() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "macOS 实况文本 Live Text"
    }
    #[cfg(target_os = "windows")]
    {
        "Windows.Media.Ocr（Win10/11 原生离线）"
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        "Tesseract CLI（Linux 本地离线）"
    }
}

/// Short badge label for inline OCR chips (e.g. `Live Text · 192ms`).
pub fn system_ocr_short_label() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "Live Text"
    }
    #[cfg(target_os = "windows")]
    {
        "WinRT OCR"
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        "Tesseract"
    }
}

/// Output of a native offline OCR pass.
pub enum NativeOcrOutcome {
    /// Positioned blocks from Apple Vision fallback.
    PositionedBlocks(Vec<OcrBlock>),
    /// Plain recognized transcript (macOS VisionKit Live Text / Windows WinRT OCR / Linux Tesseract).
    PlainText(String),
}

/// Run the best native offline OCR engine available on the current operating system.
pub fn run_system_native_ocr(png_bytes: &[u8]) -> Result<NativeOcrOutcome, String> {
    #[cfg(target_os = "macos")]
    {
        match crate::macos::run_live_text_ocr(png_bytes)? {
            crate::macos::LiveTextOutcome::Transcript(text) => Ok(NativeOcrOutcome::PlainText(text)),
            crate::macos::LiveTextOutcome::FallbackBlocks(blocks) => {
                Ok(NativeOcrOutcome::PositionedBlocks(blocks))
            }
        }
    }

    #[cfg(target_os = "windows")]
    {
        run_windows_winrt_ocr(png_bytes).map(NativeOcrOutcome::PlainText)
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        run_linux_tesseract_ocr(png_bytes).map(NativeOcrOutcome::PlainText)
    }
}

#[cfg(target_os = "windows")]
fn run_windows_winrt_ocr(png_bytes: &[u8]) -> Result<String, String> {
    use std::process::Command;

    let tmp = std::env::temp_dir().join("helio_win_ocr.png");
    std::fs::write(&tmp, png_bytes).map_err(|e| format!("写入临时图片失败: {e}"))?;

    // Uses built-in Windows 10/11 WinRT Windows.Media.Ocr.OcrEngine (zero external dependencies).
    let ps = r#"
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
function Await($op, $t) {
  $m = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.IsGenericMethod } | Select-Object -First 1
  $task = $m.MakeGenericMethod($t).Invoke($null, @($op))
  $task.Wait()
  $task.Result
}
$file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($env:HELIO_OCR_IMG)) ([Windows.Storage.StorageFile])
$stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
$decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
$bmp = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
$res = Await ($engine.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult])
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Write-Output ($res.Lines | ForEach-Object { $_.Text }) -join "`n"
"#;

    let out = Command::new("powershell")
        .args(["-NoProfile", "-WindowStyle", "Hidden", "-Command", ps])
        .env("HELIO_OCR_IMG", &tmp)
        .output()
        .map_err(|e| format!("调用 Windows OCR 失败: {e}"))?;
    let _ = std::fs::remove_file(&tmp);

    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
    }
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if text.is_empty() {
        Err(String::from("Windows OCR 未识别到文字"))
    } else {
        Ok(text)
    }
}

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
fn run_linux_tesseract_ocr(png_bytes: &[u8]) -> Result<String, String> {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let mut child = Command::new("tesseract")
        .args(["stdin", "stdout", "-l", "chi_sim+eng+jpn"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|_| String::from("未检测到 tesseract，请在设置中改用「多模态视觉大模型」"))?;

    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(png_bytes);
    }
    let out = child
        .wait_with_output()
        .map_err(|e| format!("tesseract 执行失败: {e}"))?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
    }
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if text.is_empty() {
        Err(String::from("Tesseract 未识别到文字"))
    } else {
        Ok(text)
    }
}
