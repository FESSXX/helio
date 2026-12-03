import AppKit
import ApplicationServices
import CoreGraphics
import Foundation
import PDFKit
import QuartzCore
import Vision
import VisionKit

struct OcrBlock: Codable {
    let text: String
    let x: Double
    let y: Double
    let w: Double
    let h: Double
}

struct RenderBlock: Codable {
    let translated: String
    let x: Double
    let y: Double
    let w: Double
    let h: Double
}

func loadCGImage(path: String) -> CGImage? {
    let url = URL(fileURLWithPath: path)
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
    return CGImageSourceCreateImageAtIndex(src, 0, nil)
}

struct VisionErr: Error {
    let message: String
    init(_ message: String) { self.message = message }
}

func upscaleSmallImageForOCR(_ cgImage: CGImage) -> CGImage {
    // Small 1x crops (e.g. small UI text / code snippets) gain significant Apple Vision accuracy
    // when upscaled 2x with high-quality bicubic interpolation before recognition.
    guard cgImage.width < 1000 && cgImage.height < 600 && cgImage.width > 0 && cgImage.height > 0 else {
        return cgImage
    }
    let w = cgImage.width * 2
    let h = cgImage.height * 2
    let cs = CGColorSpaceCreateDeviceRGB()
    guard let ctx = CGContext(
        data: nil,
        width: w,
        height: h,
        bitsPerComponent: 8,
        bytesPerRow: w * 4,
        space: cs,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    ) else {
        return cgImage
    }
    ctx.interpolationQuality = .high
    ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: w, height: h))
    return ctx.makeImage() ?? cgImage
}

func performOCR(imagePath: String) -> Result<[OcrBlock], VisionErr> {
    guard let rawImage = loadCGImage(path: imagePath) else {
        return .failure(VisionErr("Failed to load image: \(imagePath)"))
    }

    let cgImage = upscaleSmallImageForOCR(rawImage)
    let imgW = Double(cgImage.width)
    let imgH = Double(cgImage.height)

    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = true
    request.minimumTextHeight = 0.0
    // Explicit high-frequency languages avoid macOS Vision loading 18+ language models (34s -> ~200ms warm!)
    request.recognitionLanguages = ["zh-Hans", "zh-Hant", "en-US", "ja-JP", "ko-KR"]

    let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
    do {
        try handler.perform([request])
    } catch {
        return .failure(VisionErr("Vision OCR failed: \(error)"))
    }

    var blocks: [OcrBlock] = []
    if let observations = request.results {
        for obs in observations {
            guard let top = obs.topCandidates(1).first else { continue }
            let trimmed = top.string.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { continue }
            let bb = obs.boundingBox
            // Vision uses bottom-left normalized coords -> convert to top-left pixel coords.
            let x = bb.origin.x * imgW
            let y = (1.0 - bb.origin.y - bb.size.height) * imgH
            let w = bb.size.width * imgW
            let h = bb.size.height * imgH
            blocks.append(OcrBlock(text: trimmed, x: x, y: y, w: w, h: h))
        }
    }

    // Sort naturally top-to-bottom, then left-to-right.
    blocks.sort { a, b in
        if abs(a.y - b.y) > min(a.h, b.h) * 0.55 {
            return a.y < b.y
        }
        return a.x < b.x
    }
    return .success(blocks)
}

func runOCR(imagePath: String) {
    switch performOCR(imagePath: imagePath) {
    case .success(let blocks):
        let encoder = JSONEncoder()
        if let data = try? encoder.encode(blocks), let out = String(data: data, encoding: .utf8) {
            print(out)
        } else {
            print("[]")
        }
    case .failure(let err):
        fputs("\(err.message)\n", stderr)
        exit(1)
    }
}

func warmupVision() {
    let cs = CGColorSpaceCreateDeviceRGB()
    var buf = [UInt8](repeating: 255, count: 64 * 32 * 4)
    if let ctx = CGContext(
        data: &buf,
        width: 64,
        height: 32,
        bitsPerComponent: 8,
        bytesPerRow: 64 * 4,
        space: cs,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    ), let cg = ctx.makeImage() {
        let req = VNRecognizeTextRequest()
        req.recognitionLevel = .accurate
        req.usesLanguageCorrection = true
        req.recognitionLanguages = ["zh-Hans", "zh-Hant", "en-US", "ja-JP", "ko-KR"]
        let handler = VNImageRequestHandler(cgImage: cg, options: [:])
        _ = try? handler.perform([req])
    }
}

func sampleBackgroundColor(
    rgba: [UInt8],
    imgW: Int,
    imgH: Int,
    x: Int,
    y: Int,
    w: Int,
    h: Int
) -> (r: CGFloat, g: CGFloat, b: CGFloat) {
    var rs: [Int] = []
    var gs: [Int] = []
    var bs: [Int] = []

    let pad = 3
    let left = max(0, x - pad)
    let right = min(imgW - 1, x + w + pad)
    let top = max(0, y - pad)
    let bottom = min(imgH - 1, y + h + pad)

    func pushPixel(_ px: Int, _ py: Int) {
        let idx = (py * imgW + px) * 4
        if idx >= 0 && idx + 2 < rgba.count {
            rs.append(Int(rgba[idx]))
            gs.append(Int(rgba[idx + 1]))
            bs.append(Int(rgba[idx + 2]))
        }
    }

    let stepX = max(1, (right - left) / 16)
    for px in stride(from: left, through: right, by: stepX) {
        pushPixel(px, top)
        pushPixel(px, bottom)
    }
    let stepY = max(1, (bottom - top) / 8)
    for py in stride(from: top, through: bottom, by: stepY) {
        pushPixel(left, py)
        pushPixel(right, py)
    }

    guard !rs.isEmpty else { return (1.0, 1.0, 1.0) }
    rs.sort()
    gs.sort()
    bs.sort()
    let mid = rs.count / 2
    return (
        CGFloat(rs[mid]) / 255.0,
        CGFloat(gs[mid]) / 255.0,
        CGFloat(bs[mid]) / 255.0
    )
}

func performRender(imagePath: String, blocks: [RenderBlock], outPath: String) -> Result<Void, VisionErr> {
    guard let cgImage = loadCGImage(path: imagePath) else {
        return .failure(VisionErr("Failed to load image: \(imagePath)"))
    }

    let width = cgImage.width
    let height = cgImage.height
    let colorSpace = CGColorSpaceCreateDeviceRGB()
    let bytesPerRow = width * 4
    var rgba = [UInt8](repeating: 0, count: bytesPerRow * height)

    guard let ctx = CGContext(
        data: &rgba,
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: bytesPerRow,
        space: colorSpace,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    ) else {
        return .failure(VisionErr("Failed to create CGContext"))
    }

    // Enable highest-quality antialiasing & font smoothing for razor-sharp Retina text rendering.
    ctx.setShouldAntialias(true)
    ctx.setAllowsAntialiasing(true)
    ctx.setShouldSmoothFonts(true)
    ctx.setAllowsFontSmoothing(true)
    ctx.setShouldSubpixelPositionFonts(true)
    ctx.setAllowsFontSubpixelPositioning(true)
    ctx.interpolationQuality = .high

    // Draw original image first so we can sample its pixels accurately.
    ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
    let origPixels = rgba

    // Switch into flipped top-left NSGraphicsContext for crisp PingFang SC / SF Pro text rendering.
    let nsCtx = NSGraphicsContext(cgContext: ctx, flipped: true)
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = nsCtx

    // Flip coordinate system to top-left origin matching OCR coordinates.
    ctx.translateBy(x: 0, y: CGFloat(height))
    ctx.scaleBy(x: 1.0, y: -1.0)

    for block in blocks {
        let text = block.translated.trimmingCharacters(in: .whitespacesAndNewlines)
        if text.isEmpty { continue }

        let padX = max(5.0, block.h * 0.18)
        let padY = max(3.5, block.h * 0.15)
        let rx = max(0.0, block.x - padX)
        let ry = max(0.0, block.y - padY)
        let rw = min(Double(width) - rx, block.w + padX * 2.0)
        let rh = min(Double(height) - ry, block.h + padY * 2.0)
        let patchRect = CGRect(x: rx, y: ry, width: rw, height: rh)

        let bg = sampleBackgroundColor(
            rgba: origPixels,
            imgW: width,
            imgH: height,
            x: Int(block.x),
            y: Int(block.y),
            w: Int(block.w),
            h: Int(block.h)
        )

        // Draw fully opaque (alpha = 1.0) background patch so ZERO ghost strokes remain beneath translated text!
        let radius = min(6.0, rh * 0.22)
        let path = NSBezierPath(roundedRect: patchRect, xRadius: radius, yRadius: radius)
        NSColor(red: bg.r, green: bg.g, blue: bg.b, alpha: 1.0).setFill()
        path.fill()

        // Choose crisp high-contrast ink based on perceptual luminance.
        let luminance = 0.299 * bg.r + 0.587 * bg.g + 0.114 * bg.b
        let textColor = luminance > 0.55
            ? NSColor(red: 0.10, green: 0.15, blue: 0.23, alpha: 1.0)
            : NSColor(red: 0.96, green: 0.98, blue: 1.0, alpha: 1.0)

        let para = NSMutableParagraphStyle()
        para.lineBreakMode = .byWordWrapping
        para.alignment = .left

        let innerRect = patchRect.insetBy(dx: 3.0, dy: 1.0)
        var fontSize = max(10.0, min(CGFloat(block.h) * 0.80, 44.0))
        var chosenAttr: [NSAttributedString.Key: Any] = [:]

        // Auto-fit font size so translated text stays cleanly inside the bounding box.
        while fontSize >= 9.0 {
            let font = NSFont(name: "PingFangSC-Medium", size: fontSize)
                ?? NSFont.systemFont(ofSize: fontSize, weight: .medium)
            let attrs: [NSAttributedString.Key: Any] = [
                .font: font,
                .foregroundColor: textColor,
                .paragraphStyle: para,
            ]
            let measured = (text as NSString).boundingRect(
                with: CGSize(width: innerRect.width, height: .greatestFiniteMagnitude),
                options: [.usesLineFragmentOrigin, .usesFontLeading],
                attributes: attrs
            )
            chosenAttr = attrs
            if measured.height <= innerRect.height * 1.15 {
                break
            }
            fontSize -= 1.5
        }

        // Vertically center single-line or compact translated text inside the patch.
        let finalBounds = (text as NSString).boundingRect(
            with: CGSize(width: innerRect.width, height: .greatestFiniteMagnitude),
            options: [.usesLineFragmentOrigin, .usesFontLeading],
            attributes: chosenAttr
        )
        let yOffset = max(0.0, (innerRect.height - finalBounds.height) / 2.0)
        let drawRect = CGRect(
            x: innerRect.origin.x,
            y: innerRect.origin.y + yOffset,
            width: innerRect.width,
            height: max(innerRect.height, finalBounds.height + 2.0)
        )
        (text as NSString).draw(
            with: drawRect,
            options: [.usesLineFragmentOrigin, .usesFontLeading],
            attributes: chosenAttr
        )
    }

    NSGraphicsContext.restoreGraphicsState()

    guard let outImage = ctx.makeImage() else {
        return .failure(VisionErr("Failed to create output CGImage"))
    }

    let rep = NSBitmapImageRep(cgImage: outImage)
    guard let pngData = rep.representation(using: .png, properties: [:]) else {
        return .failure(VisionErr("Failed to encode PNG"))
    }
    do {
        try pngData.write(to: URL(fileURLWithPath: outPath))
        return .success(())
    } catch {
        return .failure(VisionErr("Failed to write output PNG: \(error)"))
    }
}

func runRender(imagePath: String, overlaysPath: String, outPath: String) {
    guard
        let jsonData = try? Data(contentsOf: URL(fileURLWithPath: overlaysPath)),
        let blocks = try? JSONDecoder().decode([RenderBlock].self, from: jsonData)
    else {
        fputs("Failed to parse overlays JSON: \(overlaysPath)\n", stderr)
        exit(1)
    }
    if case .failure(let err) = performRender(imagePath: imagePath, blocks: blocks, outPath: outPath) {
        fputs("\(err.message)\n", stderr)
        exit(1)
    }
}

struct DaemonRequest: Decodable {
    let cmd: String
    let image: String?
    let out: String?
    let blocks: [RenderBlock]?
}

struct DaemonResponse: Encodable {
    let ok: Bool
    let error: String?
    let blocks: [OcrBlock]?
}

/// Persistent warm Vision OCR + CoreText render daemon: keeps Apple Vision's CoreML/ANE graph
/// hot in memory so OCR drops from ~14,000ms (cold) to ~200ms (68x faster!). Exits cleanly on stdin EOF.
func runDaemon() {
    let decoder = JSONDecoder()
    let encoder = JSONEncoder()
    func respond(_ resp: DaemonResponse) {
        if let data = try? encoder.encode(resp), let s = String(data: data, encoding: .utf8) {
            print(s)
            fflush(stdout)
        }
    }

    while let line = readLine() {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { continue }
        guard let data = trimmed.data(using: .utf8),
              let req = try? decoder.decode(DaemonRequest.self, from: data) else {
            respond(DaemonResponse(ok: false, error: "Invalid JSON request", blocks: nil))
            continue
        }
        autoreleasepool {
            switch req.cmd {
            case "warmup":
                warmupVision()
                respond(DaemonResponse(ok: true, error: nil, blocks: nil))
            case "ocr":
                guard let img = req.image else {
                    respond(DaemonResponse(ok: false, error: "Missing image path", blocks: nil))
                    return
                }
                switch performOCR(imagePath: img) {
                case .success(let blocks):
                    respond(DaemonResponse(ok: true, error: nil, blocks: blocks))
                case .failure(let err):
                    respond(DaemonResponse(ok: false, error: err.message, blocks: nil))
                }
            case "render":
                guard let img = req.image, let out = req.out, let blocks = req.blocks else {
                    respond(DaemonResponse(ok: false, error: "Missing render args", blocks: nil))
                    return
                }
                switch performRender(imagePath: img, blocks: blocks, outPath: out) {
                case .success:
                    respond(DaemonResponse(ok: true, error: nil, blocks: nil))
                case .failure(let err):
                    respond(DaemonResponse(ok: false, error: err.message, blocks: nil))
                }
            default:
                respond(DaemonResponse(ok: false, error: "Unknown cmd: \(req.cmd)", blocks: nil))
            }
        }
    }
}

// =============================================================================
// INTERACTIVE FULLSCREEN CAPTURE OVERLAY (Transparent Live Bob/Snipaste Selector)
// Uses a 100% transparent borderless overlay (`isOpaque = false`, `.clear` bg)
// inside proper `NSApplicationDelegate.applicationDidFinishLaunching` so it can
// NEVER black-screen on macOS 15/26/27 or XDR displays.
// Exit codes:
//   0 = Captured & wrote cropped PNG to outPath
//   1 = Cancelled by user (Esc / Right-click / Cancel button)
//   2 = Copied cropped PNG to clipboard only (no OCR)
//   3 = Capture failed (caller falls back to screencapture -i)
// =============================================================================

enum DragMode {
    case none
    case creating(anchor: CGPoint)
    case moving(offset: CGPoint)
    case resizing(handle: Int, origRect: CGRect)
}

final class CaptureWindow: NSWindow {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { true }
}

struct SnapWindow {
    let pid: pid_t
    let frameCG: CGRect
    let appName: String
}

struct SnapLayer: Equatable {
    let frameCG: CGRect
    let label: String
}

/// Fast, non-blocking window + Accessibility UI-element auto-snapper:
/// - Layer 1: Front-to-back visible window rects from `CGWindowListCopyWindowInfo` (microsecond lookup).
/// - Layer 2: Batched 2-IPC fast hover (`AXUIElementCopyElementAtPosition` + `AXUIElementCopyMultipleAttributeValues`)
///   with session-wide element caching (~0.4-1.5ms vs ~45ms for a 12-level walk!).
/// - Layer 3: Lazy parent-chain walk ONLY when the user scrolls or presses Tab.
final class RegionSnapper {
    let windows: [SnapWindow]
    private var unresponsivePids: Set<pid_t> = []
    private var appElemByPid: [pid_t: AXUIElement] = [:]
    private var fastElemCache: [UInt: [(elem: AXUIElement, layer: SnapLayer)]] = [:]
    private var expandedCache: [UInt: [(elem: AXUIElement, layers: [SnapLayer])]] = [:]

    private static let batchAttrs: CFArray = [
        kAXPositionAttribute as CFString,
        kAXSizeAttribute as CFString,
        kAXRoleAttribute as CFString,
        kAXParentAttribute as CFString,
    ] as CFArray

    init(excludingPid: pid_t) {
        var list: [SnapWindow] = []
        if let raw = CGWindowListCopyWindowInfo(
            [.optionOnScreenOnly, .excludeDesktopElements],
            kCGNullWindowID
        ) as? [[String: Any]] {
            for info in raw {
                let layer = (info[kCGWindowLayer as String] as? Int) ?? 0
                if layer != 0 { continue }
                let pid = (info[kCGWindowOwnerPID as String] as? pid_t) ?? 0
                if pid == 0 || pid == excludingPid { continue }
                let alpha = (info[kCGWindowAlpha as String] as? Double) ?? 1.0
                if alpha <= 0.01 { continue }
                guard let boundsDict = info[kCGWindowBounds as String] as? NSDictionary,
                      let rect = CGRect(dictionaryRepresentation: boundsDict),
                      rect.width >= 32, rect.height >= 32 else {
                    continue
                }
                let owner = (info[kCGWindowOwnerName as String] as? String) ?? "窗口"
                if owner == "Window Server" || owner == "Helio" { continue }
                list.append(SnapWindow(pid: pid, frameCG: rect, appName: owner))
            }
        }
        self.windows = list
    }

    /// Instant O(N) in-memory window hit (microseconds, safe to call on main thread for 0ms window tracking).
    func windowLayer(at cgPt: CGPoint) -> (pid: pid_t, layer: SnapLayer)? {
        guard let win = windows.first(where: { $0.frameCG.contains(cgPt) }) else {
            return nil
        }
        return (win.pid, SnapLayer(frameCG: win.frameCG, label: win.appName))
    }

    private func appElement(for pid: pid_t) -> AXUIElement {
        if let existing = appElemByPid[pid] { return existing }
        let elem = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(elem, 0.03)
        appElemByPid[pid] = elem
        return elem
    }

    /// Ultra-fast 2-IPC hover snap (~0.4-1.5ms): resolves ONLY the innermost valid element + outer window fallback.
    func fastSnap(at cgPt: CGPoint) -> (layers: [SnapLayer], hitElem: AXUIElement?, win: SnapWindow?) {
        guard let win = windows.first(where: { $0.frameCG.contains(cgPt) }) else {
            return ([], nil, nil)
        }
        let winLayer = SnapLayer(frameCG: win.frameCG, label: win.appName)

        guard AXIsProcessTrusted(), !unresponsivePids.contains(win.pid) else {
            return ([winLayer], nil, win)
        }

        let t0 = CFAbsoluteTimeGetCurrent()
        let appElem = appElement(for: win.pid)

        var hitRef: AXUIElement?
        let hitErr = AXUIElementCopyElementAtPosition(appElem, Float(cgPt.x), Float(cgPt.y), &hitRef)
        let elapsedHit = CFAbsoluteTimeGetCurrent() - t0
        if hitErr == .cannotComplete || elapsedHit > 0.05 {
            unresponsivePids.insert(win.pid)
            return ([winLayer], nil, win)
        }
        guard hitErr == .success, let hitElem = hitRef else {
            return ([winLayer], nil, win)
        }

        // Session-wide O(1) cache hit -> 0 extra IPCs!
        let h = CFHash(hitElem)
        if let bucket = fastElemCache[h], let found = bucket.first(where: { CFEqual($0.elem, hitElem) }) {
            let layers = framesNearlyEqual(found.layer.frameCG, winLayer.frameCG, slack: 6.0)
                ? [winLayer]
                : [found.layer, winLayer]
            return (layers, hitElem, win)
        }

        // Resolve innermost valid rect (1 batched IPC in 95% of cases, max 3 hops if leaf is tiny)
        var current: AXUIElement? = hitElem
        var chosen: SnapLayer? = nil
        for _ in 0..<3 {
            guard let elem = current else { break }
            let attrs = readBatchedAX(elem)
            if let rect = attrs.frame {
                let clipped = rect.intersection(win.frameCG)
                if !clipped.isNull,
                   min(clipped.width, clipped.height) >= 16,
                   max(clipped.width, clipped.height) >= 20 {
                    chosen = SnapLayer(frameCG: clipped, label: attrs.label)
                    break
                }
            }
            guard let parent = attrs.parent, !CFEqual(parent, appElem) else { break }
            current = parent
        }

        let resolved = chosen ?? winLayer
        var bucket = fastElemCache[h] ?? []
        if bucket.count < 8 {
            bucket.append((elem: hitElem, layer: resolved))
            fastElemCache[h] = bucket
        }

        let layers = framesNearlyEqual(resolved.frameCG, winLayer.frameCG, slack: 6.0)
            ? [winLayer]
            : [resolved, winLayer]
        return (layers, hitElem, win)
    }

    /// Lazy parent-chain expansion: ONLY invoked when the user scrolls wheel or presses Tab!
    func expandLayers(from hitElem: AXUIElement, in win: SnapWindow) -> [SnapLayer] {
        let winLayer = SnapLayer(frameCG: win.frameCG, label: win.appName)
        let h = CFHash(hitElem)
        if let bucket = expandedCache[h], let found = bucket.first(where: { CFEqual($0.elem, hitElem) }) {
            return found.layers
        }

        let t0 = CFAbsoluteTimeGetCurrent()
        let appElem = appElement(for: win.pid)
        var collected: [SnapLayer] = []
        var current: AXUIElement? = hitElem
        for _ in 0..<12 {
            if CFAbsoluteTimeGetCurrent() - t0 > 0.06 { break }
            guard let elem = current else { break }
            let attrs = readBatchedAX(elem)
            if let rect = attrs.frame {
                let clipped = rect.intersection(win.frameCG)
                if !clipped.isNull,
                   min(clipped.width, clipped.height) >= 16,
                   max(clipped.width, clipped.height) >= 20 {
                    let dup = collected.last.map { framesNearlyEqual($0.frameCG, clipped, slack: 4.0) } ?? false
                    if !dup {
                        collected.append(SnapLayer(frameCG: clipped, label: attrs.label))
                    }
                }
            }
            guard let parent = attrs.parent, !CFEqual(parent, appElem) else { break }
            current = parent
        }
        if let last = collected.last {
            if !framesNearlyEqual(last.frameCG, winLayer.frameCG, slack: 6.0) {
                collected.append(winLayer)
            }
        } else {
            collected.append(winLayer)
        }

        var bucket = expandedCache[h] ?? []
        if bucket.count < 8 {
            bucket.append((elem: hitElem, layers: collected))
            expandedCache[h] = bucket
        }
        return collected
    }

    private func framesNearlyEqual(_ a: CGRect, _ b: CGRect, slack: CGFloat) -> Bool {
        abs(a.minX - b.minX) <= slack
            && abs(a.minY - b.minY) <= slack
            && abs(a.maxX - b.maxX) <= slack
            && abs(a.maxY - b.maxY) <= slack
    }

    /// Reads Position + Size + Role + Parent in ONE single Mach IPC round-trip (4x faster than individual calls).
    private func readBatchedAX(_ elem: AXUIElement) -> (frame: CGRect?, label: String, parent: AXUIElement?) {
        var valuesRef: CFArray?
        let err = AXUIElementCopyMultipleAttributeValues(elem, Self.batchAttrs, [], &valuesRef)
        guard err == .success, let arr = valuesRef as? [AnyObject], arr.count == 4 else {
            return (nil, "区块", nil)
        }

        var frame: CGRect? = nil
        if CFGetTypeID(arr[0]) == AXValueGetTypeID(), CFGetTypeID(arr[1]) == AXValueGetTypeID() {
            var pt = CGPoint.zero
            var sz = CGSize.zero
            if AXValueGetValue(arr[0] as! AXValue, .cgPoint, &pt),
               AXValueGetValue(arr[1] as! AXValue, .cgSize, &sz),
               sz.width > 0, sz.height > 0 {
                frame = CGRect(origin: pt, size: sz)
            }
        }

        let label: String
        if let role = arr[2] as? String {
            switch role {
            case "AXStaticText", "AXTextArea", "AXTextField": label = "文本区块"
            case "AXWebArea": label = "网页内容"
            case "AXScrollArea": label = "滚动区域"
            case "AXGroup", "AXSplitGroup": label = "面板区块"
            case "AXList", "AXOutline", "AXTable": label = "列表区域"
            case "AXRow", "AXCell": label = "条目区块"
            case "AXButton", "AXMenuButton", "AXPopUpButton": label = "按钮"
            case "AXToolbar": label = "工具栏"
            case "AXTabGroup": label = "标签页"
            case "AXSheet", "AXDialog", "AXPopover": label = "弹窗"
            case "AXWindow": label = "窗口"
            default: label = "区块"
            }
        } else {
            label = "区块"
        }

        let parent: AXUIElement? = (CFGetTypeID(arr[3]) == AXUIElementGetTypeID())
            ? (arr[3] as! AXUIElement)
            : nil

        return (frame, label, parent)
    }
}

final class CaptureCoordinator {
    let outPath: String
    let primaryTop: CGFloat
    let snapper: RegionSnapper
    var windows: [CaptureWindow] = []
    var views: [CaptureOverlayView] = []

    init(outPath: String, primaryTop: CGFloat, snapper: RegionSnapper) {
        self.outPath = outPath
        self.primaryTop = primaryTop
        self.snapper = snapper
    }

    func clearSelectionsExcept(_ active: CaptureOverlayView) {
        for v in views where v !== active {
            v.clearSelection()
        }
    }

    func hideAllWindows() {
        for w in windows {
            w.orderOut(nil)
        }
    }

    func finish(exitCode: Int32) {
        hideAllWindows()
        exit(exitCode)
    }

    /// Fast in-memory crop from frozen Retina snapshot (~8ms!) with automatic fallback to `screencapture -R`.
    func captureRect(_ sel: CGRect, on screen: NSScreen, viewBounds: CGRect, snapshot: CGImage?, copyOnly: Bool) {
        if let cg = snapshot {
            let sx = Double(cg.width) / max(1.0, Double(viewBounds.width))
            let sy = Double(cg.height) / max(1.0, Double(viewBounds.height))
            let cropRect = CGRect(
                x: (Double(sel.minX) * sx).rounded(),
                y: (Double(sel.minY) * sy).rounded(),
                width: max(1.0, (Double(sel.width) * sx).rounded()),
                height: max(1.0, (Double(sel.height) * sy).rounded())
            ).intersection(CGRect(x: 0, y: 0, width: cg.width, height: cg.height))

            if !cropRect.isNull, let cropped = cg.cropping(to: cropRect) {
                let rep = NSBitmapImageRep(cgImage: cropped)
                if let pngData = rep.representation(using: .png, properties: [:]) {
                    hideAllWindows()
                    if copyOnly {
                        let pb = NSPasteboard.general
                        pb.clearContents()
                        pb.setData(pngData, forType: .png)
                        exit(2)
                    } else {
                        do {
                            try pngData.write(to: URL(fileURLWithPath: outPath))
                            exit(0)
                        } catch {
                            // Fall through to screencapture -R fallback below
                        }
                    }
                }
            }
        }

        let gx = Int((screen.frame.minX + sel.minX).rounded())
        let gy = Int((primaryTop - screen.frame.maxY + sel.minY).rounded())
        let gw = max(1, Int(sel.width.rounded()))
        let gh = max(1, Int(sel.height.rounded()))

        hideAllWindows()
        // Flush pending AppKit window orderOut before screencapture reads the framebuffer
        RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.06))

        let targetPath: String
        if copyOnly {
            let ts = UInt64(Date().timeIntervalSince1970 * 1000)
            targetPath = FileManager.default.temporaryDirectory
                .appendingPathComponent("helio_copy_\(ts).png").path
        } else {
            targetPath = outPath
        }

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
        proc.arguments = ["-x", "-t", "png", "-R\(gx),\(gy),\(gw),\(gh)", targetPath]
        do {
            try proc.run()
            proc.waitUntilExit()
        } catch {
            exit(3)
        }

        guard proc.terminationStatus == 0,
              let data = try? Data(contentsOf: URL(fileURLWithPath: targetPath)),
              !data.isEmpty else {
            try? FileManager.default.removeItem(atPath: targetPath)
            exit(3)
        }

        if copyOnly {
            let pb = NSPasteboard.general
            pb.clearContents()
            pb.setData(data, forType: .png)
            try? FileManager.default.removeItem(atPath: targetPath)
            exit(2)
        } else {
            exit(0)
        }
    }
}

struct ToolbarButtonSpec {
    let id: String
    let title: String
    let rect: CGRect
    let primary: Bool
}

/// Quick check whether a pre-captured screen snapshot has real non-uniform pixels (not all-black).
func imageHasVisibleContent(_ cg: CGImage) -> Bool {
    guard cg.width >= 16, cg.height >= 16 else { return false }
    let w = 16
    let h = 16
    var rgba = [UInt8](repeating: 0, count: w * h * 4)
    let cs = CGColorSpaceCreateDeviceRGB()
    guard let ctx = CGContext(
        data: &rgba,
        width: w,
        height: h,
        bitsPerComponent: 8,
        bytesPerRow: w * 4,
        space: cs,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    ) else { return false }
    ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
    var nonZero = 0
    for i in stride(from: 0, to: rgba.count, by: 4) {
        if rgba[i] > 8 || rgba[i + 1] > 8 || rgba[i + 2] > 8 {
            nonZero += 1
        }
    }
    return nonZero >= 4
}

final class FlippedContainerView: NSView {
    override var isFlipped: Bool { true }
    override var isOpaque: Bool { false }
}

/// Crisp GPU-backed floating pill label (zero upside-down text, zero CPU full-screen redraws).
final class PillBadgeView: NSView {
    private let label = NSTextField(labelWithString: "")
    private var lastText: String = ""
    private var padX: CGFloat = 8
    private var padY: CGFloat = 4

    override var isFlipped: Bool { true }
    override func hitTest(_ point: NSPoint) -> NSView? { nil }

    init(font: NSFont, bgAlpha: CGFloat) {
        super.init(frame: .zero)
        wantsLayer = true
        layer?.backgroundColor = NSColor(calibratedWhite: 0.08, alpha: bgAlpha).cgColor
        layer?.borderColor = NSColor(calibratedWhite: 1.0, alpha: 0.18).cgColor
        layer?.borderWidth = 1.0
        layer?.cornerRadius = 6.0

        label.font = font
        label.textColor = .white
        label.backgroundColor = .clear
        label.isBezeled = false
        label.isEditable = false
        label.isSelectable = false
        label.lineBreakMode = .byClipping
        addSubview(label)
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) not supported") }

    func update(text: String, origin: CGPoint, maxRight: CGFloat, animated: Bool = false) {
        if text != lastText {
            lastText = text
            label.stringValue = text
            label.sizeToFit()
            let w = ceil(label.frame.width) + padX * 2
            let h = ceil(label.frame.height) + padY * 2
            label.frame = CGRect(x: padX, y: padY, width: ceil(label.frame.width) + 2, height: ceil(label.frame.height))
            frame.size = CGSize(width: w, height: h)
        }
        let clampedX = min(max(8, origin.x), max(8, maxRight - frame.width - 8))
        let targetOrigin = CGPoint(x: clampedX, y: origin.y)
        if animated && !isHidden {
            NSAnimationContext.runAnimationGroup { ctx in
                ctx.duration = 0.18
                ctx.timingFunction = CAMediaTimingFunction(controlPoints: 0.22, 1.0, 0.36, 1.0)
                self.animator().frame.origin = targetOrigin
            }
        } else {
            frame.origin = targetOrigin
        }
        isHidden = false
    }
}

/// Dedicated tiny 136x150 magnifier subview for manual drag (ZERO full-screen redraws during mouseDragged!).
final class LoupeView: NSView {
    private let bgImage: CGImage
    private let containerSize: CGSize
    private var cursorPt: CGPoint = .zero
    private var selectionRect: CGRect? = nil

    override var isFlipped: Bool { true }
    override var isOpaque: Bool { true }
    override func hitTest(_ point: NSPoint) -> NSView? { nil }

    init(bgImage: CGImage, containerSize: CGSize) {
        self.bgImage = bgImage
        self.containerSize = containerSize
        super.init(frame: CGRect(x: 0, y: 0, width: 136, height: 150))
        wantsLayer = true
        layer?.cornerRadius = 10.0
        layer?.masksToBounds = true
        layer?.borderColor = NSColor(calibratedWhite: 1.0, alpha: 0.35).cgColor
        layer?.borderWidth = 1.2
        isHidden = true
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) not supported") }

    func update(at pt: CGPoint, selection: CGRect?) {
        cursorPt = pt
        selectionRect = selection

        let loupeW: CGFloat = 136
        let loupeH: CGFloat = 150
        let margin: CGFloat = 20
        var lx = pt.x + margin
        var ly = pt.y + margin
        if lx + loupeW > containerSize.width - 10 {
            lx = pt.x - loupeW - margin
        }
        if ly + loupeH > containerSize.height - 10 {
            ly = pt.y - loupeH - margin
        }
        lx = min(max(10, lx), containerSize.width - loupeW - 10)
        ly = min(max(10, ly), containerSize.height - loupeH - 10)

        frame.origin = CGPoint(x: lx, y: ly)
        isHidden = false
        needsDisplay = true
    }

    override func draw(_ dirtyRect: NSRect) {
        let loupeW: CGFloat = bounds.width
        let loupeImgH: CGFloat = 112
        let loupeFootH: CGFloat = bounds.height - loupeImgH

        NSColor(calibratedWhite: 0.08, alpha: 1.0).setFill()
        bounds.fill()

        let sx = Double(bgImage.width) / max(1.0, Double(containerSize.width))
        let sy = Double(bgImage.height) / max(1.0, Double(containerSize.height))
        let zoom: Double = 4.0
        let sampleW = Double(loupeW) * sx / zoom
        let sampleH = Double(loupeImgH) * sy / zoom
        let px = Double(cursorPt.x) * sx
        let py = Double(cursorPt.y) * sy
        let srcRect = CGRect(
            x: max(0, min(Double(bgImage.width) - sampleW, px - sampleW / 2.0)),
            y: max(0, min(Double(bgImage.height) - sampleH, py - sampleH / 2.0)),
            width: min(Double(bgImage.width), sampleW),
            height: min(Double(bgImage.height), sampleH)
        )
        let previewRect = CGRect(x: 0, y: 0, width: loupeW, height: loupeImgH)
        if let cropped = bgImage.cropping(to: srcRect) {
            NSGraphicsContext.current?.imageInterpolation = .none
            NSImage(cgImage: cropped, size: previewRect.size).draw(in: previewRect)
            NSGraphicsContext.current?.imageInterpolation = .default
        }

        let midX = previewRect.midX
        let midY = previewRect.midY
        NSColor(srgbRed: 56/255, green: 146/255, blue: 240/255, alpha: 0.92).setStroke()
        let ch = NSBezierPath()
        ch.lineWidth = 1.2
        ch.move(to: CGPoint(x: 0, y: midY))
        ch.line(to: CGPoint(x: loupeW, y: midY))
        ch.move(to: CGPoint(x: midX, y: 0))
        ch.line(to: CGPoint(x: midX, y: loupeImgH))
        ch.stroke()

        let footRect = CGRect(x: 0, y: loupeImgH, width: loupeW, height: loupeFootH)
        NSColor(calibratedWhite: 0.10, alpha: 1.0).setFill()
        footRect.fill()

        let line1: String
        if let sel = selectionRect, sel.width >= 2, sel.height >= 2 {
            let pw = Int((Double(sel.width) * sx).rounded())
            let ph = Int((Double(sel.height) * sy).rounded())
            line1 = "\(pw) × \(ph) px"
        } else {
            line1 = "X \(Int(px.rounded()))  Y \(Int(py.rounded()))"
        }
        let attrs1: [NSAttributedString.Key: Any] = [
            .font: NSFont.monospacedDigitSystemFont(ofSize: 11.5, weight: .semibold),
            .foregroundColor: NSColor.white,
        ]
        (line1 as NSString).draw(at: CGPoint(x: 9, y: loupeImgH + 4), withAttributes: attrs1)

        let attrs2: [NSAttributedString.Key: Any] = [
            .font: NSFont.systemFont(ofSize: 10, weight: .regular),
            .foregroundColor: NSColor(calibratedWhite: 0.78, alpha: 1.0),
        ]
        ("松手微调 · ↩ 翻译" as NSString).draw(at: CGPoint(x: 9, y: loupeImgH + 20), withAttributes: attrs2)
    }
}

/// Opaque GPU-backed frozen desktop snapshot view (always upright & Display P3 color-accurate).
final class FrozenScreenView: NSImageView {
    override var isOpaque: Bool { true }
    override func hitTest(_ point: NSPoint) -> NSView? { nil }

    init(frame: CGRect, cgImage: CGImage) {
        super.init(frame: frame)
        self.image = NSImage(cgImage: cgImage, size: frame.size)
        self.imageScaling = .scaleAxesIndependently
        self.wantsLayer = true
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) not supported") }
}

/// Zero-bitmap 5-quad hardware GPU backdrop (4 solid dim CALayers + 1 bordered CALayer).
/// Costs 0 bytes of bitmap backing store and 0ms CPU rasterization -> locked 120fps ProMotion!
final class SnapBackdropView: NSView {
    private let dimTop = CALayer()
    private let dimBottom = CALayer()
    private let dimLeft = CALayer()
    private let dimRight = CALayer()
    private let boxLayer = CALayer()
    private var layersReady = false

    override var isFlipped: Bool { true }
    override func hitTest(_ point: NSPoint) -> NSView? { nil }

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        setupLayers()
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) not supported") }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        setupLayers()
    }

    private func setupLayers() {
        guard !layersReady, let root = self.layer else { return }
        layersReady = true

        let dimColor = NSColor(calibratedWhite: 0.0, alpha: 0.28).cgColor
        let skyBlue = NSColor(srgbRed: 56/255, green: 146/255, blue: 240/255, alpha: 1.0).cgColor

        for l in [dimTop, dimBottom, dimLeft, dimRight] {
            l.backgroundColor = NSColor.clear.cgColor
            root.addSublayer(l)
        }
        boxLayer.borderColor = skyBlue
        boxLayer.borderWidth = 2.5
        boxLayer.cornerRadius = 6.0
        boxLayer.backgroundColor = NSColor(srgbRed: 56/255, green: 146/255, blue: 240/255, alpha: 0.10).cgColor
        boxLayer.shadowColor = skyBlue
        boxLayer.shadowRadius = 8.0
        boxLayer.shadowOpacity = 0.28
        boxLayer.shadowOffset = .zero
        boxLayer.isHidden = true
        root.addSublayer(boxLayer)

        setCutout(nil, dimAlpha: 0.0, borderWidth: 2.5, cornerRadius: 6.0, fillAlpha: 0.10, duration: 0)
    }

    func setCutout(
        _ rect: CGRect?,
        dimAlpha: CGFloat,
        borderWidth: CGFloat,
        cornerRadius: CGFloat,
        fillAlpha: CGFloat,
        duration: CFTimeInterval
    ) {
        setupLayers()
        guard layersReady else { return }

        let w = bounds.width
        let h = bounds.height
        let showDim = dimAlpha > 0.001
        let dimColor = showDim
            ? NSColor(calibratedWhite: 0.0, alpha: dimAlpha).cgColor
            : NSColor.clear.cgColor
        let fillColor = fillAlpha > 0
            ? NSColor(srgbRed: 56/255, green: 146/255, blue: 240/255, alpha: fillAlpha).cgColor
            : NSColor.clear.cgColor

        CATransaction.begin()
        if duration <= 0 {
            CATransaction.setDisableActions(true)
        } else {
            CATransaction.setAnimationDuration(duration)
            CATransaction.setAnimationTimingFunction(CAMediaTimingFunction(controlPoints: 0.22, 1.0, 0.36, 1.0))
        }

        dimTop.isHidden = !showDim
        dimBottom.isHidden = !showDim
        dimLeft.isHidden = !showDim
        dimRight.isHidden = !showDim
        dimTop.backgroundColor = dimColor
        dimBottom.backgroundColor = dimColor
        dimLeft.backgroundColor = dimColor
        dimRight.backgroundColor = dimColor

        if let r = rect, r.width >= 1, r.height >= 1 {
            let x1 = max(0, min(w, r.minX))
            let y1 = max(0, min(h, r.minY))
            let x2 = max(x1, min(w, r.maxX))
            let y2 = max(y1, min(h, r.maxY))

            if showDim {
                dimTop.frame = CGRect(x: 0, y: 0, width: w, height: y1)
                dimBottom.frame = CGRect(x: 0, y: y2, width: w, height: max(0, h - y2))
                dimLeft.frame = CGRect(x: 0, y: y1, width: x1, height: max(0, y2 - y1))
                dimRight.frame = CGRect(x: x2, y: y1, width: max(0, w - x2), height: max(0, y2 - y1))
            }

            boxLayer.isHidden = false
            boxLayer.borderWidth = borderWidth
            boxLayer.cornerRadius = cornerRadius
            boxLayer.backgroundColor = fillColor
            boxLayer.shadowOpacity = showDim ? 0.0 : 0.28
            boxLayer.frame = CGRect(x: x1 - 1, y: y1 - 1, width: (x2 - x1) + 2, height: (y2 - y1) + 2)
        } else {
            if showDim {
                dimTop.frame = CGRect(x: 0, y: 0, width: w, height: h)
                dimBottom.frame = CGRect(x: 0, y: h, width: w, height: 0)
                dimLeft.frame = CGRect(x: 0, y: 0, width: 0, height: 0)
                dimRight.frame = CGRect(x: w, y: 0, width: 0, height: 0)
            }
            boxLayer.isHidden = true
        }
        CATransaction.commit()
    }
}

final class CaptureOverlayView: NSView {
    let screenRef: NSScreen
    var loupeImage: CGImage?
    weak var coordinator: CaptureCoordinator?
    weak var backdropView: SnapBackdropView?
    weak var snapBadge: PillBadgeView?
    weak var bannerBadge: PillBadgeView?
    weak var loupeView: LoupeView?

    var selection: CGRect? = nil
    var dragMode: DragMode = .none
    var mousePt: CGPoint = .zero
    var mouseInside: Bool = false
    var hoveredButtonId: String? = nil
    var toolbarButtons: [ToolbarButtonSpec] = []

    // Auto-snap state: instant 0ms window tracking + 2-IPC fast hover + lazy Tab/Scroll parent expansion
    private static let snapQueue = DispatchQueue(label: "helio.snap.ax", qos: .userInteractive)
    var snapLayers: [SnapLayer] = []
    var snapIndex: Int = 0
    private var lastHitElem: AXUIElement? = nil
    private var lastHitWin: SnapWindow? = nil
    private var layersExpanded: Bool = false
    private var currentSnapPid: pid_t = 0
    private var hasDisplayedSnap: Bool = false
    private var snapQueryInFlight: Bool = false
    private var latestSnapQueryPt: CGPoint? = nil
    private var snapQueryGen: UInt64 = 0
    private var pendingSnapRect: CGRect? = nil
    private var scrollAccum: CGFloat = 0

    private var trackingAreaRef: NSTrackingArea?

    override var isFlipped: Bool { true }
    override var isOpaque: Bool { false }
    override var acceptsFirstResponder: Bool { true }

    init(frame: CGRect, screen: NSScreen, loupeImage: CGImage?, coordinator: CaptureCoordinator) {
        self.screenRef = screen
        self.loupeImage = loupeImage
        self.coordinator = coordinator
        super.init(frame: frame)
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) not supported") }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        if let old = trackingAreaRef {
            removeTrackingArea(old)
        }
        let area = NSTrackingArea(
            rect: bounds,
            options: [.mouseMoved, .mouseEnteredAndExited, .activeAlways, .inVisibleRect],
            owner: self,
            userInfo: nil
        )
        addTrackingArea(area)
        trackingAreaRef = area
    }

    func clearSelection() {
        selection = nil
        dragMode = .none
        pendingSnapRect = nil
        hoveredButtonId = nil
        toolbarButtons = []
        loupeView?.isHidden = true
        hasDisplayedSnap = false
        currentSnapPid = 0
        lastHitElem = nil
        lastHitWin = nil
        layersExpanded = false
        syncBackdropAndBadges(animated: false)
        if mouseInside {
            updateSnap(at: mousePt, immediate: true)
        }
        needsDisplay = true
    }

    private func cancelPendingSnapQueries() {
        latestSnapQueryPt = nil
        snapQueryGen &+= 1
    }

    /// Convert a local view point (isFlipped=true) to global CG screen coordinates (primary top-left origin).
    private func localToGlobalCG(_ pt: CGPoint) -> CGPoint {
        guard let coord = coordinator else { return pt }
        return CGPoint(
            x: screenRef.frame.minX + pt.x,
            y: (coord.primaryTop - screenRef.frame.maxY) + pt.y
        )
    }

    /// Convert a global CG rect into this screen's local view rect, clipped cleanly to view bounds.
    private func globalCGToLocal(_ cgRect: CGRect) -> CGRect? {
        guard let coord = coordinator else { return nil }
        let local = CGRect(
            x: cgRect.minX - screenRef.frame.minX,
            y: cgRect.minY - (coord.primaryTop - screenRef.frame.maxY),
            width: cgRect.width,
            height: cgRect.height
        ).intersection(bounds)
        if local.isNull || local.width < 12 || local.height < 12 {
            return nil
        }
        return local
    }

    private func syncBackdropAndBadges(animated: Bool) {
        if let sel = selection, sel.width >= 1, sel.height >= 1 {
            bannerBadge?.isHidden = true
            backdropView?.setCutout(
                sel,
                dimAlpha: 0.38,
                borderWidth: 2.0,
                cornerRadius: 0.0,
                fillAlpha: 0.0,
                duration: animated ? 0.14 : 0.0 // 0ms instant cursor-lock during drag; gentle fade-in on click-lock
            )
            let sf = scaleFactor()
            let pw = Int((Double(sel.width) * sf).rounded())
            let ph = Int((Double(sel.height) * sf).rounded())
            let dimText = "\(pw) × \(ph) px"
            let pillY = sel.minY >= 34 ? (sel.minY - 30) : (sel.minY + 8)
            snapBadge?.update(text: dimText, origin: CGPoint(x: sel.minX, y: pillY), maxRight: bounds.width, animated: false)
            hasDisplayedSnap = false
            return
        }

        bannerBadge?.isHidden = false

        if mouseInside, let snap = currentSnappedLocal() {
            let sr = snap.rect
            let shouldGlide = animated && hasDisplayedSnap
            // Calm, silky 180ms ease-out glide with NO full-screen gray dim mask (zero visual strobe!)
            backdropView?.setCutout(
                sr,
                dimAlpha: 0.0,
                borderWidth: 2.5,
                cornerRadius: 6.0,
                fillAlpha: 0.10,
                duration: shouldGlide ? 0.18 : 0.0
            )

            let sf = scaleFactor()
            let pw = Int((Double(sr.width) * sf).rounded())
            let ph = Int((Double(sr.height) * sf).rounded())
            let layerTag = (snap.total > 1 || lastHitElem != nil)
                ? "\(snap.layer.label) · \(pw) × \(ph) px · 单击选中 · 滚轮/Tab 切层"
                : "\(snap.layer.label) · \(pw) × \(ph) px · 单击选中 / 拖拽框选"
            let pillY = sr.minY >= 34 ? (sr.minY - 30) : (sr.minY + 8)
            snapBadge?.update(text: layerTag, origin: CGPoint(x: sr.minX, y: pillY), maxRight: bounds.width, animated: shouldGlide)

            let hadCrosshair = !hasDisplayedSnap
            hasDisplayedSnap = true
            if hadCrosshair {
                needsDisplay = true
            }
        } else {
            backdropView?.setCutout(
                nil,
                dimAlpha: 0.0,
                borderWidth: 2.5,
                cornerRadius: 6.0,
                fillAlpha: 0.10,
                duration: 0
            )
            snapBadge?.isHidden = true
            hasDisplayedSnap = false
            needsDisplay = true
        }
    }

    private func commitSnapLayers(_ newLayers: [SnapLayer], animated: Bool) {
        if newLayers == snapLayers { return }
        snapLayers = newLayers
        snapIndex = 0
        scrollAccum = 0
        syncBackdropAndBadges(animated: animated)
    }

    func updateSnap(at pt: CGPoint, immediate: Bool = false) {
        guard selection == nil, let coord = coordinator else { return }
        let cgPt = localToGlobalCG(pt)

        // Instant 0ms window-level tracking whenever cursor enters a new window (zero lag before AX arrives!)
        if let winHit = coord.snapper.windowLayer(at: cgPt) {
            if winHit.pid != currentSnapPid {
                currentSnapPid = winHit.pid
                commitSnapLayers([winHit.layer], animated: !immediate && hasDisplayedSnap)
            }
        } else if currentSnapPid != 0 {
            currentSnapPid = 0
            commitSnapLayers([], animated: false)
        }

        // Immediately schedule coalesced background AX refinement (ZERO artificial debounce timer!)
        latestSnapQueryPt = pt
        if snapQueryInFlight {
            return
        }
        dispatchNextSnapQuery(immediate: immediate)
    }

    private func dispatchNextSnapQuery(immediate: Bool) {
        guard selection == nil,
              mouseInside,
              let pt = latestSnapQueryPt,
              let coord = coordinator else {
            snapQueryInFlight = false
            return
        }
        latestSnapQueryPt = nil
        snapQueryInFlight = true
        let cgPt = localToGlobalCG(pt)
        let gen = snapQueryGen
        let snapper = coord.snapper

        Self.snapQueue.async { [weak self] in
            let res = snapper.fastSnap(at: cgPt)
            DispatchQueue.main.async {
                guard let self = self else { return }
                self.snapQueryInFlight = false
                if self.selection == nil && self.mouseInside && gen == self.snapQueryGen {
                    self.lastHitElem = res.hitElem
                    self.lastHitWin = res.win
                    self.layersExpanded = false
                    if !res.layers.isEmpty {
                        self.commitSnapLayers(res.layers, animated: !immediate && self.hasDisplayedSnap)
                    } else if immediate {
                        self.commitSnapLayers([], animated: false)
                    }
                }
                if self.latestSnapQueryPt != nil && self.selection == nil && self.mouseInside {
                    self.dispatchNextSnapQuery(immediate: false)
                }
            }
        }
    }

    private func ensureExpandedThenStep(delta: Int, wrap: Bool) {
        guard selection == nil else { return }
        if !layersExpanded, let elem = lastHitElem, let win = lastHitWin, let coord = coordinator {
            layersExpanded = true
            let gen = snapQueryGen
            let snapper = coord.snapper
            Self.snapQueue.async { [weak self] in
                let full = snapper.expandLayers(from: elem, in: win)
                DispatchQueue.main.async {
                    guard let self = self, self.selection == nil, gen == self.snapQueryGen else { return }
                    if full.count > 1 {
                        self.snapLayers = full
                    }
                    self.applySnapStep(delta: delta, wrap: wrap)
                }
            }
        } else {
            applySnapStep(delta: delta, wrap: wrap)
        }
    }

    private func applySnapStep(delta: Int, wrap: Bool) {
        guard selection == nil, snapLayers.count > 1 else { return }
        let next: Int
        if wrap {
            next = (snapIndex + delta + snapLayers.count) % snapLayers.count
        } else {
            next = min(max(0, snapIndex + delta), snapLayers.count - 1)
        }
        if next != snapIndex {
            snapIndex = next
            syncBackdropAndBadges(animated: true)
        }
    }

    private func currentSnappedLocal() -> (rect: CGRect, layer: SnapLayer, index: Int, total: Int)? {
        guard !snapLayers.isEmpty else { return nil }
        let idx = min(max(0, snapIndex), snapLayers.count - 1)
        let layer = snapLayers[idx]
        guard let local = globalCGToLocal(layer.frameCG) else { return nil }
        return (local, layer, idx, snapLayers.count)
    }

    private func stepSnapLayer(delta: Int) {
        ensureExpandedThenStep(delta: delta, wrap: false)
    }

    private func scaleFactor() -> Double {
        if let cg = loupeImage {
            return Double(cg.width) / max(1.0, Double(bounds.width))
        }
        return Double(screenRef.backingScaleFactor)
    }

    private func clampPoint(_ pt: CGPoint) -> CGPoint {
        CGPoint(
            x: min(max(0, pt.x), bounds.width),
            y: min(max(0, pt.y), bounds.height)
        )
    }

    private func handlePoints(for r: CGRect) -> [CGPoint] {
        [
            CGPoint(x: r.minX, y: r.minY), // 0: NW
            CGPoint(x: r.midX, y: r.minY), // 1: N
            CGPoint(x: r.maxX, y: r.minY), // 2: NE
            CGPoint(x: r.maxX, y: r.midY), // 3: E
            CGPoint(x: r.maxX, y: r.maxY), // 4: SE
            CGPoint(x: r.midX, y: r.maxY), // 5: S
            CGPoint(x: r.minX, y: r.maxY), // 6: SW
            CGPoint(x: r.minX, y: r.midY), // 7: W
        ]
    }

    private func hitTestHandle(at pt: CGPoint, rect: CGRect) -> Int? {
        let pts = handlePoints(for: rect)
        for (idx, h) in pts.enumerated() {
            if hypot(pt.x - h.x, pt.y - h.y) <= 9.0 {
                return idx
            }
        }
        return nil
    }

    private func isActivelyDragging() -> Bool {
        if case .none = dragMode { return false }
        return true
    }

    private func computeToolbarLayout(for sel: CGRect) -> (CGRect, [ToolbarButtonSpec]) {
        let specs: [(String, String, CGFloat, Bool)] = [
            ("cancel", "取消", 54, false),
            ("reselect", "重选", 54, false),
            ("copy", "复制原图", 78, false),
            ("confirm", "✓ 翻译", 78, true),
        ]
        let padX: CGFloat = 8
        let gap: CGFloat = 6
        let btnH: CGFloat = 26
        let barH: CGFloat = 38
        let totalBtnsW = specs.reduce(CGFloat(0)) { $0 + $1.2 } + gap * CGFloat(specs.count - 1)
        let barW = totalBtnsW + padX * 2

        var barX = sel.maxX - barW
        barX = min(max(10, barX), bounds.width - barW - 10)

        var barY = sel.maxY + 10
        if barY + barH > bounds.height - 10 {
            if sel.minY - barH - 10 >= 10 {
                barY = sel.minY - barH - 10
            } else {
                barY = max(10, sel.maxY - barH - 10)
            }
        }

        let barRect = CGRect(x: barX, y: barY, width: barW, height: barH)
        var curX = barX + padX
        let btnY = barY + (barH - btnH) / 2.0
        var out: [ToolbarButtonSpec] = []
        for (id, title, w, primary) in specs {
            out.append(ToolbarButtonSpec(
                id: id,
                title: title,
                rect: CGRect(x: curX, y: btnY, width: w, height: btnH),
                primary: primary
            ))
            curX += w + gap
        }
        return (barRect, out)
    }

    private func confirmTranslate() {
        guard let sel = selection, sel.width >= 4, sel.height >= 4 else { return }
        coordinator?.captureRect(sel, on: screenRef, viewBounds: bounds, snapshot: loupeImage, copyOnly: false)
    }

    private func copyOriginalOnly() {
        guard let sel = selection, sel.width >= 4, sel.height >= 4 else { return }
        coordinator?.captureRect(sel, on: screenRef, viewBounds: bounds, snapshot: loupeImage, copyOnly: true)
    }

    // MARK: - Mouse & Keyboard Events

    override func mouseEntered(with event: NSEvent) {
        mouseInside = true
        mousePt = clampPoint(convert(event.locationInWindow, from: nil))
        updateSnap(at: mousePt, immediate: true)
        window?.makeKey()
        window?.makeFirstResponder(self)
    }

    override func mouseExited(with event: NSEvent) {
        mouseInside = false
        cancelPendingSnapQueries()
        snapLayers = []
        snapIndex = 0
        currentSnapPid = 0
        syncBackdropAndBadges(animated: false)
    }

    override func mouseMoved(with event: NSEvent) {
        mouseInside = true
        mousePt = clampPoint(convert(event.locationInWindow, from: nil))
        hoveredButtonId = nil

        if let sel = selection, !isActivelyDragging() {
            for btn in toolbarButtons {
                if btn.rect.contains(mousePt) {
                    hoveredButtonId = btn.id
                    NSCursor.pointingHand.set()
                    needsDisplay = true
                    return
                }
            }
            if hitTestHandle(at: mousePt, rect: sel) != nil {
                NSCursor.crosshair.set()
            } else if sel.contains(mousePt) {
                NSCursor.openHand.set()
            } else {
                NSCursor.crosshair.set()
            }
            needsDisplay = true
        } else {
            updateSnap(at: mousePt)
            NSCursor.crosshair.set()
            // Only redraw on mouseMoved when hovering blank desktop with NO snapped block (free crosshair);
            // when snapping, 120fps CoreAnimation GPU layers handle everything with ZERO CPU draw()!
            if !hasDisplayedSnap {
                needsDisplay = true
            }
        }
    }

    override func scrollWheel(with event: NSEvent) {
        guard selection == nil, (!snapLayers.isEmpty || lastHitElem != nil) else { return }
        let dy = event.hasPreciseScrollingDeltas ? event.scrollingDeltaY : (event.scrollingDeltaY * 14.0)
        scrollAccum += dy
        let stepThreshold: CGFloat = 14.0
        if scrollAccum >= stepThreshold {
            scrollAccum = 0
            stepSnapLayer(delta: 1) // scroll up -> expand outward to parent block / window
        } else if scrollAccum <= -stepThreshold {
            scrollAccum = 0
            stepSnapLayer(delta: -1) // scroll down -> drill inward to finer child block
        }
    }

    override func mouseDown(with event: NSEvent) {
        window?.makeKeyAndOrderFront(nil)
        let pt = clampPoint(convert(event.locationInWindow, from: nil))
        mousePt = pt
        mouseInside = true

        // 1. Check toolbar button clicks first
        if selection != nil && !isActivelyDragging() {
            for btn in toolbarButtons where btn.rect.contains(pt) {
                switch btn.id {
                case "confirm": confirmTranslate()
                case "copy": copyOriginalOnly()
                case "reselect": clearSelection()
                case "cancel": coordinator?.finish(exitCode: 1)
                default: break
                }
                return
            }
        }

        // 2. Double-click inside existing selection confirms immediately
        if event.clickCount == 2, let sel = selection, sel.contains(pt) {
            confirmTranslate()
            return
        }

        // 3. Resize handle or move existing selection
        if let sel = selection {
            if let handle = hitTestHandle(at: pt, rect: sel) {
                dragMode = .resizing(handle: handle, origRect: sel)
                needsDisplay = true
                return
            }
            if sel.contains(pt) {
                dragMode = .moving(offset: CGPoint(x: pt.x - sel.minX, y: pt.y - sel.minY))
                NSCursor.closedHand.set()
                needsDisplay = true
                return
            }
        }

        // 4. Start new selection drag (preserving hovered auto-snap target for single-click selection!)
        coordinator?.clearSelectionsExcept(self)
        cancelPendingSnapQueries()
        pendingSnapRect = currentSnappedLocal()?.rect
        dragMode = .creating(anchor: pt)
        selection = CGRect(origin: pt, size: .zero)
        toolbarButtons = []
        syncBackdropAndBadges(animated: false)
        needsDisplay = true
    }

    override func mouseDragged(with event: NSEvent) {
        let pt = clampPoint(convert(event.locationInWindow, from: nil))
        mousePt = pt
        mouseInside = true

        switch dragMode {
        case .creating(let anchor):
            let x = min(anchor.x, pt.x)
            let y = min(anchor.y, pt.y)
            let w = abs(pt.x - anchor.x)
            let h = abs(pt.y - anchor.y)
            if w >= 6 || h >= 6 {
                pendingSnapRect = nil
            }
            selection = CGRect(x: x, y: y, width: w, height: h)
        case .moving(let offset):
            if let sel = selection {
                let nx = min(max(0, pt.x - offset.x), bounds.width - sel.width)
                let ny = min(max(0, pt.y - offset.y), bounds.height - sel.height)
                selection = CGRect(x: nx, y: ny, width: sel.width, height: sel.height)
            }
        case .resizing(let handle, let orig):
            var minX = orig.minX
            var maxX = orig.maxX
            var minY = orig.minY
            var maxY = orig.maxY
            switch handle {
            case 0: minX = pt.x; minY = pt.y
            case 1: minY = pt.y
            case 2: maxX = pt.x; minY = pt.y
            case 3: maxX = pt.x
            case 4: maxX = pt.x; maxY = pt.y
            case 5: maxY = pt.y
            case 6: minX = pt.x; maxY = pt.y
            case 7: minX = pt.x
            default: break
            }
            selection = CGRect(
                x: min(minX, maxX),
                y: min(minY, maxY),
                width: abs(maxX - minX),
                height: abs(maxY - minY)
            )
        case .none:
            break
        }
        // 0ms GPU update: 5 solid quads + pill + tiny 136x150 LoupeView (ZERO full-screen draw()!)
        syncBackdropAndBadges(animated: false)
        loupeView?.update(at: pt, selection: selection)
    }

    override func mouseUp(with event: NSEvent) {
        dragMode = .none
        loupeView?.isHidden = true
        if let sel = selection {
            if sel.width < 6 || sel.height < 6 {
                // Single click without drag -> lock onto the auto-snapped window / UI block!
                if let snapped = pendingSnapRect {
                    pendingSnapRect = nil
                    selection = snapped
                    let (_, btns) = computeToolbarLayout(for: snapped)
                    toolbarButtons = btns
                    syncBackdropAndBadges(animated: true)
                    NSCursor.crosshair.set()
                    needsDisplay = true
                    return
                }
                clearSelection()
                return
            }
            pendingSnapRect = nil
            let (_, btns) = computeToolbarLayout(for: sel)
            toolbarButtons = btns
            syncBackdropAndBadges(animated: false)
        }
        NSCursor.crosshair.set()
        needsDisplay = true
    }

    override func rightMouseDown(with event: NSEvent) {
        if selection != nil {
            clearSelection()
        } else {
            coordinator?.finish(exitCode: 1)
        }
    }

    override func keyDown(with event: NSEvent) {
        if event.keyCode == 53 { // Escape
            coordinator?.finish(exitCode: 1)
            return
        }
        if selection == nil {
            if event.keyCode == 48 { // Tab / Shift+Tab cycles snapped UI element depth
                if event.modifierFlags.contains(.shift) {
                    ensureExpandedThenStep(delta: -1, wrap: false)
                } else {
                    ensureExpandedThenStep(delta: 1, wrap: true)
                }
                return
            }
            if (event.keyCode == 36 || event.keyCode == 76 || event.keyCode == 49),
               let snapped = currentSnappedLocal()?.rect {
                // Pressing Return / Space while hovering a snapped block immediately captures & translates it!
                selection = snapped
                confirmTranslate()
                return
            }
        } else {
            if event.keyCode == 36 || event.keyCode == 76 || event.keyCode == 49 { // Return / Enter / Space
                confirmTranslate()
                return
            }
            if event.modifierFlags.contains(.command) && event.keyCode == 8 { // Cmd+C
                copyOriginalOnly()
                return
            }
        }
    }

    // MARK: - Drawing

    private func drawPill(text: String, at origin: CGPoint, fontSize: CGFloat = 12, bgAlpha: CGFloat = 0.80) {
        let attrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.monospacedDigitSystemFont(ofSize: fontSize, weight: .medium),
            .foregroundColor: NSColor.white,
        ]
        let sz = (text as NSString).size(withAttributes: attrs)
        let rect = CGRect(
            x: origin.x,
            y: origin.y,
            width: ceil(sz.width) + 16,
            height: ceil(sz.height) + 8
        )
        let path = NSBezierPath(roundedRect: rect, xRadius: 6, yRadius: 6)
        NSColor(calibratedWhite: 0.08, alpha: bgAlpha).setFill()
        path.fill()
        NSColor(calibratedWhite: 1.0, alpha: 0.18).setStroke()
        path.lineWidth = 1.0
        path.stroke()
        (text as NSString).draw(
            at: CGPoint(x: rect.minX + 8, y: rect.minY + 4),
            withAttributes: attrs
        )
    }

    private func drawMagnifierOrHud(around pt: CGPoint) {
        let sf = scaleFactor()
        let cx = Double(pt.x) * sf
        let cy = Double(pt.y) * sf

        guard let bgImage = loupeImage else {
            // Clean compact HUD badge when magnifier snapshot isn't available (zero black box!)
            let label: String
            if let sel = selection, sel.width >= 2, sel.height >= 2 {
                let pw = Int((Double(sel.width) * sf).rounded())
                let ph = Int((Double(sel.height) * sf).rounded())
                label = "\(pw) × \(ph) px · 松手微调 · ↩ 翻译"
            } else {
                label = "X \(Int(cx.rounded()))  Y \(Int(cy.rounded())) · 拖拽框选"
            }
            let hx = min(max(10, pt.x + 18), bounds.width - 210)
            let hy = min(max(10, pt.y + 18), bounds.height - 36)
            drawPill(text: label, at: CGPoint(x: hx, y: hy), fontSize: 11.5, bgAlpha: 0.82)
            return
        }

        let loupeW: CGFloat = 136
        let loupeImgH: CGFloat = 112
        let loupeFootH: CGFloat = 38
        let loupeH = loupeImgH + loupeFootH
        let margin: CGFloat = 20

        var lx = pt.x + margin
        var ly = pt.y + margin
        if lx + loupeW > bounds.width - 10 {
            lx = pt.x - loupeW - margin
        }
        if ly + loupeH > bounds.height - 10 {
            ly = pt.y - loupeH - margin
        }
        lx = min(max(10, lx), bounds.width - loupeW - 10)
        ly = min(max(10, ly), bounds.height - loupeH - 10)

        let cardRect = CGRect(x: lx, y: ly, width: loupeW, height: loupeH)
        let cardPath = NSBezierPath(roundedRect: cardRect, xRadius: 10, yRadius: 10)

        NSGraphicsContext.saveGraphicsState()
        cardPath.addClip()

        NSColor(calibratedWhite: 0.08, alpha: 0.94).setFill()
        cardRect.fill()

        let sx = Double(bgImage.width) / max(1.0, Double(bounds.width))
        let sy = Double(bgImage.height) / max(1.0, Double(bounds.height))
        let zoom: Double = 4.0
        let sampleW = Double(loupeW) * sx / zoom
        let sampleH = Double(loupeImgH) * sy / zoom
        let px = Double(pt.x) * sx
        let py = Double(pt.y) * sy
        let srcRect = CGRect(
            x: max(0, min(Double(bgImage.width) - sampleW, px - sampleW / 2.0)),
            y: max(0, min(Double(bgImage.height) - sampleH, py - sampleH / 2.0)),
            width: min(Double(bgImage.width), sampleW),
            height: min(Double(bgImage.height), sampleH)
        )
        let previewRect = CGRect(x: lx, y: ly, width: loupeW, height: loupeImgH)
        if let cropped = bgImage.cropping(to: srcRect) {
            NSGraphicsContext.current?.imageInterpolation = .none
            NSImage(cgImage: cropped, size: previewRect.size).draw(in: previewRect)
            NSGraphicsContext.current?.imageInterpolation = .default
        }

        let midX = previewRect.midX
        let midY = previewRect.midY
        NSColor(srgbRed: 56/255, green: 146/255, blue: 240/255, alpha: 0.92).setStroke()
        let ch = NSBezierPath()
        ch.lineWidth = 1.2
        ch.move(to: CGPoint(x: previewRect.minX, y: midY))
        ch.line(to: CGPoint(x: previewRect.maxX, y: midY))
        ch.move(to: CGPoint(x: midX, y: previewRect.minY))
        ch.line(to: CGPoint(x: midX, y: previewRect.maxY))
        ch.stroke()

        let footRect = CGRect(x: lx, y: ly + loupeImgH, width: loupeW, height: loupeFootH)
        NSColor(calibratedWhite: 0.10, alpha: 0.96).setFill()
        footRect.fill()

        let line1: String
        if let sel = selection, sel.width >= 2, sel.height >= 2 {
            let pw = Int((Double(sel.width) * sx).rounded())
            let ph = Int((Double(sel.height) * sy).rounded())
            line1 = "\(pw) × \(ph) px"
        } else {
            line1 = "X \(Int(px.rounded()))  Y \(Int(py.rounded()))"
        }
        let attrs1: [NSAttributedString.Key: Any] = [
            .font: NSFont.monospacedDigitSystemFont(ofSize: 11.5, weight: .semibold),
            .foregroundColor: NSColor.white,
        ]
        (line1 as NSString).draw(at: CGPoint(x: lx + 9, y: footRect.minY + 4), withAttributes: attrs1)

        let attrs2: [NSAttributedString.Key: Any] = [
            .font: NSFont.systemFont(ofSize: 10, weight: .regular),
            .foregroundColor: NSColor(calibratedWhite: 0.78, alpha: 1.0),
        ]
        let tip = selection == nil ? "单击吸住 · 滚轮切层" : "松手微调 · ↩ 翻译"
        (tip as NSString).draw(at: CGPoint(x: lx + 9, y: footRect.minY + 20), withAttributes: attrs2)

        NSGraphicsContext.restoreGraphicsState()

        NSColor(calibratedWhite: 1.0, alpha: 0.35).setStroke()
        cardPath.lineWidth = 1.2
        cardPath.stroke()
    }

    override func draw(_ dirtyRect: NSRect) {
        // Clear backing store to 100% transparent so the real live desktop ALWAYS shines through!
        NSColor.clear.setFill()
        dirtyRect.fill(using: .copy)

        let skyBlue = NSColor(srgbRed: 56/255, green: 146/255, blue: 240/255, alpha: 1.0)

        if let sel = selection, sel.width >= 1, sel.height >= 1 {
            // Note: Dim cutout, sky-blue border, and dimension pill are rendered at 0ms on GPU by SnapBackdropView + snapBadge!
            // Here we only draw lightweight interactive chrome (handles, floating toolbar, or 4x magnifier during drag).
            if !isActivelyDragging() {
                // 8 resize handles
                if sel.width >= 16 && sel.height >= 16 {
                    for h in handlePoints(for: sel) {
                        let dot = NSBezierPath(ovalIn: CGRect(x: h.x - 4.5, y: h.y - 4.5, width: 9, height: 9))
                        NSColor.white.setFill()
                        dot.fill()
                        skyBlue.setStroke()
                        dot.lineWidth = 1.8
                        dot.stroke()
                    }
                }

                // Floating action toolbar once drag finished
                if sel.width >= 6 && sel.height >= 6 {
                    let (barRect, btns) = computeToolbarLayout(for: sel)
                    toolbarButtons = btns
                    let barPath = NSBezierPath(roundedRect: barRect, xRadius: 10, yRadius: 10)
                    NSColor(calibratedWhite: 0.10, alpha: 0.88).setFill()
                    barPath.fill()
                    NSColor(calibratedWhite: 1.0, alpha: 0.18).setStroke()
                    barPath.lineWidth = 1.0
                    barPath.stroke()

                    for btn in btns {
                        let isHov = hoveredButtonId == btn.id
                        let bp = NSBezierPath(roundedRect: btn.rect, xRadius: 7, yRadius: 7)
                        if btn.primary {
                            let fill = isHov
                                ? NSColor(srgbRed: 72/255, green: 158/255, blue: 248/255, alpha: 1.0)
                                : skyBlue
                            fill.setFill()
                            bp.fill()
                        } else if isHov {
                            NSColor(calibratedWhite: 1.0, alpha: 0.18).setFill()
                            bp.fill()
                        }
                        let attrs: [NSAttributedString.Key: Any] = [
                            .font: NSFont.systemFont(ofSize: 12, weight: btn.primary ? .semibold : .medium),
                            .foregroundColor: NSColor.white,
                        ]
                        let tsz = (btn.title as NSString).size(withAttributes: attrs)
                        (btn.title as NSString).draw(
                            at: CGPoint(
                                x: btn.rect.minX + (btn.rect.width - tsz.width) / 2.0,
                                y: btn.rect.minY + (btn.rect.height - tsz.height) / 2.0 - 0.5
                            ),
                            withAttributes: attrs
                        )
                    }
                }
            }
        } else {
            // GPU SnapBackdropView + PillBadgeView handle 100% of hover snap visuals with ZERO CPU redraws.
            // Only draw the subtle dashed crosshair when hovering empty desktop without a snapped window.
            if mouseInside && !hasDisplayedSnap {
                NSColor(srgbRed: 56/255, green: 146/255, blue: 240/255, alpha: 0.55).setStroke()
                let guide = NSBezierPath()
                guide.lineWidth = 1.0
                guide.setLineDash([4.0, 3.0], count: 2, phase: 0)
                guide.move(to: CGPoint(x: 0, y: mousePt.y))
                guide.line(to: CGPoint(x: bounds.width, y: mousePt.y))
                guide.move(to: CGPoint(x: mousePt.x, y: 0))
                guide.line(to: CGPoint(x: mousePt.x, y: bounds.height))
                guide.stroke()
            }
        }
    }
}

final class CaptureAppDelegate: NSObject, NSApplicationDelegate {
    let outPath: String
    var coordinator: CaptureCoordinator?

    init(outPath: String) {
        self.outPath = outPath
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        let screens = NSScreen.screens
        guard !screens.isEmpty else {
            exit(3)
        }

        // Best-effort pre-snapshot ONLY for the optional 4x magnifier loupe (verified non-black!).
        // Even if this fails or returns blank, the overlay stays 100% transparent over the real screen.
        let ts = UInt64(Date().timeIntervalSince1970 * 1000)
        let tmpDir = FileManager.default.temporaryDirectory
        var tmpPaths: [String] = []
        for i in 0..<screens.count {
            tmpPaths.append(tmpDir.appendingPathComponent("helio_loupe_\(ts)_\(i).png").path)
        }
        var loupeImages: [CGImage?] = Array(repeating: nil, count: screens.count)
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
        proc.arguments = ["-x", "-t", "png"] + tmpPaths
        if (try? proc.run()) != nil {
            proc.waitUntilExit()
            if proc.terminationStatus == 0 {
                for (i, p) in tmpPaths.enumerated() {
                    if let cg = loadCGImage(path: p), imageHasVisibleContent(cg) {
                        loupeImages[i] = cg
                    }
                }
            }
        }
        for p in tmpPaths {
            try? FileManager.default.removeItem(atPath: p)
        }

        // Snapshot visible window rects BEFORE creating our own overlay windows so snapping never hits itself.
        let snapper = RegionSnapper(excludingPid: ProcessInfo.processInfo.processIdentifier)

        let primaryTop = screens[0].frame.maxY
        let coord = CaptureCoordinator(outPath: outPath, primaryTop: primaryTop, snapper: snapper)
        self.coordinator = coord

        let cursorLoc = NSEvent.mouseLocation
        var keyWin: CaptureWindow? = nil

        for (idx, screen) in screens.enumerated() {
            let hasFrozen = loupeImages[idx] != nil
            let win = CaptureWindow(
                contentRect: screen.frame,
                styleMask: [.borderless],
                backing: .buffered,
                defer: false
            )
            win.level = .screenSaver
            win.isOpaque = hasFrozen
            win.hasShadow = false
            win.backgroundColor = hasFrozen ? .black : .clear
            win.ignoresMouseEvents = false
            win.acceptsMouseMovedEvents = true
            win.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
            win.setFrame(screen.frame, display: true)

            let fullBounds = CGRect(origin: .zero, size: screen.frame.size)
            let container = FlippedContainerView(frame: fullBounds)
            if let cg = loupeImages[idx] {
                let frozenBg = FrozenScreenView(frame: fullBounds, cgImage: cg)
                container.addSubview(frozenBg)
            }
            let backdrop = SnapBackdropView(frame: fullBounds)
            let view = CaptureOverlayView(
                frame: fullBounds,
                screen: screen,
                loupeImage: loupeImages[idx],
                coordinator: coord
            )
            let snapBadge = PillBadgeView(
                font: NSFont.monospacedDigitSystemFont(ofSize: 11.5, weight: .medium),
                bgAlpha: 0.86
            )
            snapBadge.isHidden = true
            let bannerBadge = PillBadgeView(
                font: NSFont.systemFont(ofSize: 12.5, weight: .medium),
                bgAlpha: 0.82
            )
            let bannerText = "自动吸附区块 · 单击选中 · 滚轮/Tab 切层 · 空格直译 · 拖拽自由框选 · Esc 取消"
            bannerBadge.update(text: bannerText, origin: CGPoint(x: 0, y: 36), maxRight: fullBounds.width)
            bannerBadge.frame.origin.x = max(12, (fullBounds.width - bannerBadge.frame.width) / 2.0)

            view.backdropView = backdrop
            view.snapBadge = snapBadge
            view.bannerBadge = bannerBadge

            container.addSubview(backdrop)
            container.addSubview(view)
            if let cg = loupeImages[idx] {
                let loupe = LoupeView(bgImage: cg, containerSize: fullBounds.size)
                view.loupeView = loupe
                container.addSubview(loupe)
            }
            container.addSubview(snapBadge)
            container.addSubview(bannerBadge)

            if screen.frame.contains(cursorLoc) {
                view.mouseInside = true
                let localX = cursorLoc.x - screen.frame.minX
                let localY = screen.frame.maxY - cursorLoc.y
                view.mousePt = CGPoint(x: localX, y: localY)
                view.updateSnap(at: view.mousePt, immediate: true)
                keyWin = win
            }
            win.contentView = container
            coord.windows.append(win)
            coord.views.append(view)
            win.orderFrontRegardless()
        }

        NSApp.activate(ignoringOtherApps: true)
        if let kw = keyWin ?? coord.windows.first {
            kw.makeKeyAndOrderFront(nil)
            if let ov = coord.views.first(where: { $0.window === kw }) {
                kw.makeFirstResponder(ov)
            }
        }
        NSCursor.crosshair.set()
    }
}

func runInteractiveCapture(outPath: String) {
    // Non-interactive `screencapture -x -R` silently strips app windows to desktop wallpaper
    // when Screen Recording TCC is not granted for the current app bundle signature.
    // Exit 3 immediately so Helio seamlessly falls back to Apple's privileged `screencapture -i -x`
    // (which always captures full app windows and preserves in-place OCR translation!).
    guard CGPreflightScreenCaptureAccess() else {
        exit(3)
    }
    let app = NSApplication.shared
    app.setActivationPolicy(.accessory)
    let delegate = CaptureAppDelegate(outPath: outPath)
    app.delegate = delegate
    withExtendedLifetime(delegate) {
        app.run()
    }
}

struct PdfPageResult: Codable {
    let page: Int
    let text: String
}

func runExtractPDF(pdfPath: String) {
    let url = URL(fileURLWithPath: pdfPath)
    guard let doc = PDFDocument(url: url) else {
        fputs("无法打开 PDF 文件：\(pdfPath)\n", stderr)
        exit(1)
    }
    var pages: [PdfPageResult] = []
    let count = doc.pageCount
    for i in 0..<count {
        if let page = doc.page(at: i), let raw = page.string {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                pages.append(PdfPageResult(page: i + 1, text: trimmed))
            }
        }
    }
    let encoder = JSONEncoder()
    if let data = try? encoder.encode(pages), let out = String(data: data, encoding: .utf8) {
        print(out)
    } else {
        print("[]")
    }
}

struct LiveTextReply: Codable {
    let ok: Bool
    let engine: String
    let text: String?
    let blocks: [OcrBlock]?
    let error: String?
}

func emitLiveTextReply(_ reply: LiveTextReply, code: Int32) -> Never {
    let encoder = JSONEncoder()
    if let data = try? encoder.encode(reply), let out = String(data: data, encoding: .utf8) {
        print(out)
    }
    fflush(stdout)
    exit(code)
}

@available(macOS 13.0, *)
@MainActor
private func queryLiveTextCleanly(imageUrl: URL) async -> String? {
    let analyzer = ImageAnalyzer()
    let config = ImageAnalyzer.Configuration([.text])
    guard let analysis = try? await analyzer.analyze(imageAt: imageUrl, orientation: .up, configuration: config) else {
        return nil
    }
    let transcript = analysis.transcript.trimmingCharacters(in: .whitespacesAndNewlines)
    return transcript.isEmpty ? nil : transcript
}

func runLiveText(imagePath: String) {
    let imageUrl = URL(fileURLWithPath: imagePath)
    guard FileManager.default.fileExists(atPath: imagePath) else {
        emitLiveTextReply(
            LiveTextReply(ok: false, engine: "livetext", text: nil, blocks: nil, error: "Failed to load image: \(imagePath)"),
            code: 1
        )
    }

    if #available(macOS 13.0, *), ImageAnalyzer.isSupported {
        var finalReply: LiveTextReply? = nil
        var finalCode: Int32 = 0

        // Hard 6-second timeout guard so a stalled mediaanalysisd never hangs Helio.
        DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + 6.0) {
            DispatchQueue.main.async {
                if finalReply != nil { return }
                switch performOCR(imagePath: imagePath) {
                case .success(let blocks):
                    finalReply = LiveTextReply(ok: true, engine: "vision", text: nil, blocks: blocks, error: nil)
                    finalCode = 0
                case .failure(let err):
                    finalReply = LiveTextReply(ok: false, engine: "vision", text: nil, blocks: nil, error: err.message)
                    finalCode = 1
                }
                CFRunLoopStop(CFRunLoopGetMain())
            }
        }

        Task { @MainActor in
            // Scope ImageAnalyzer inside helper so its XPC session closes cleanly BEFORE process exit!
            if let transcript = await queryLiveTextCleanly(imageUrl: imageUrl) {
                if finalReply == nil {
                    finalReply = LiveTextReply(ok: true, engine: "livetext", text: transcript, blocks: nil, error: nil)
                    finalCode = 0
                    CFRunLoopStop(CFRunLoopGetMain())
                }
                return
            }
            // Empty or failed Live Text -> seamless fallback to Apple Vision VNRecognizeTextRequest
            if finalReply == nil {
                switch performOCR(imagePath: imagePath) {
                case .success(let blocks):
                    finalReply = LiveTextReply(ok: true, engine: "vision", text: nil, blocks: blocks, error: nil)
                    finalCode = 0
                case .failure(let err):
                    finalReply = LiveTextReply(ok: false, engine: "vision", text: nil, blocks: nil, error: err.message)
                    finalCode = 1
                }
                CFRunLoopStop(CFRunLoopGetMain())
            }
        }
        CFRunLoopRun()
        if let reply = finalReply {
            emitLiveTextReply(reply, code: finalCode)
        }
        exit(1)
    } else {
        switch performOCR(imagePath: imagePath) {
        case .success(let blocks):
            emitLiveTextReply(LiveTextReply(ok: true, engine: "vision", text: nil, blocks: blocks, error: nil), code: 0)
        case .failure(let err):
            emitLiveTextReply(LiveTextReply(ok: false, engine: "vision", text: nil, blocks: nil, error: err.message), code: 1)
        }
    }
}

let args = CommandLine.arguments
if args.count >= 3 && args[1] == "ocr" {
    runOCR(imagePath: args[2])
} else if args.count >= 3 && args[1] == "livetext" {
    runLiveText(imagePath: args[2])
} else if args.count >= 5 && args[1] == "render" {
    runRender(imagePath: args[2], overlaysPath: args[3], outPath: args[4])
} else if args.count >= 3 && args[1] == "capture" {
    runInteractiveCapture(outPath: args[2])
} else if args.count >= 3 && args[1] == "pdf" {
    runExtractPDF(pdfPath: args[2])
} else if args.count >= 2 && args[1] == "daemon" {
    runDaemon()
} else {
    fputs("Usage:\n  helio-vision livetext <image.png>\n  helio-vision ocr <image.png>\n  helio-vision render <image.png> <overlays.json> <out.png>\n  helio-vision capture <out.png>\n  helio-vision pdf <doc.pdf>\n  helio-vision daemon\n", stderr)
    exit(2)
}
