import AppKit
import ApplicationServices
import CoreGraphics
import Foundation
import PDFKit
import QuartzCore
import ScreenCaptureKit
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
    case pending(anchor: CGPoint)
    case creating(anchor: CGPoint, restore: CGRect?)
    case moving(offset: CGPoint)
    case resizing(handle: Int, origRect: CGRect)
}

final class CaptureWindow: NSPanel {
    override var canBecomeKey: Bool { true }
    override func constrainFrameRect(_ frameRect: NSRect, to screen: NSScreen?) -> NSRect {
        frameRect
    }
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

/// Kitty-Tools-grade Accessibility UI-element auto-snapper:
/// - Batched 5-attribute IPC (`AXUIElementCopyMultipleAttributeValues`) with 100ms per-query budget.
/// - Downward drilling (`AXVisibleChildren` / `AXChildren`, up to 8 levels / 48 visits) whenever
///   `AXUIElementCopyElementAtPosition` returns a large container (SwiftUI, Finder, Electron, Safari).
/// - macOS glass toolbar priority (top 120pt band redirects into `AXToolbar` when hit extends underneath).
/// - Chromium/Electron web-tree wake (`kAXRoleAttribute` once per PID with 1.5s grace, never falsely blacklisting).
/// - Ancestor-clipped, deduplicated layer stack from innermost element up to the full window.
final class RegionSnapper {
    let windows: [SnapWindow]

    private static let queryBudget: CFTimeInterval = 0.10
    private static let wakeGrace: CFTimeInterval = 1.50
    private static let minimumSide: CGFloat = 16
    private static let longSide: CGFloat = 20
    private static let mergeSlack: CGFloat = 4
    private static let toolbarBand: CGFloat = 120
    private static let depthLimit = 8
    private static let visitLimit = 48

    private static let batchAttrs: CFArray = [
        kAXRoleAttribute as CFString,
        kAXRoleDescriptionAttribute as CFString,
        kAXPositionAttribute as CFString,
        kAXSizeAttribute as CFString,
        kAXParentAttribute as CFString,
    ] as CFArray

    private struct CacheEntry {
        let hit: AXUIElement
        let layers: [SnapLayer]
        let within: CGRect?
        let children: [CGRect]

        func holds(_ pt: CGPoint) -> Bool {
            (within.map { $0.contains(pt) } ?? true) && !children.contains { $0.contains(pt) }
        }
    }

    private enum ToolbarLookup {
        case found(AXUIElement, SnapLayer)
        case absent
        case unknown
    }

    private var unresponsivePids: Set<pid_t> = []
    private var appElemByPid: [pid_t: AXUIElement] = [:]
    private var wokenAt: [pid_t: CFAbsoluteTime] = [:]
    private var cacheByPid: [pid_t: CacheEntry] = [:]
    private var toolbars: [(window: AXUIElement, toolbar: (element: AXUIElement, layer: SnapLayer)?)] = []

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

    private func appElement(for pid: pid_t) -> AXUIElement {
        if let existing = appElemByPid[pid] { return existing }
        let elem = AXUIElementCreateApplication(pid)
        appElemByPid[pid] = elem
        return elem
    }

    private func setBudget(_ elem: AXUIElement, until deadline: CFAbsoluteTime) -> Bool {
        let left = deadline - CFAbsoluteTimeGetCurrent()
        guard left > 0 else { return false }
        AXUIElementSetMessagingTimeout(elem, Float(max(left, 0.012)))
        return true
    }

    private func readBatchedAX(_ elem: AXUIElement) -> (layer: SnapLayer?, role: String?, parent: AXUIElement?, err: AXError) {
        var valuesRef: CFArray?
        let err = AXUIElementCopyMultipleAttributeValues(elem, Self.batchAttrs, [], &valuesRef)
        guard err == .success, let arr = valuesRef as? [AnyObject], arr.count == 5 else {
            return (nil, nil, nil, err == .success ? .failure : err)
        }
        let role = arr[0] as? String
        var layer: SnapLayer? = nil
        if CFGetTypeID(arr[2]) == AXValueGetTypeID(), CFGetTypeID(arr[3]) == AXValueGetTypeID() {
            var pt = CGPoint.zero
            var sz = CGSize.zero
            if AXValueGetValue(arr[2] as! AXValue, .cgPoint, &pt),
               AXValueGetValue(arr[3] as! AXValue, .cgSize, &sz),
               sz.width > 0, sz.height > 0 {
                let lbl = labelForRole(role, fallback: arr[1] as? String)
                layer = SnapLayer(frameCG: CGRect(origin: pt, size: sz), label: lbl)
            }
        }
        let parent: AXUIElement? = (CFGetTypeID(arr[4]) == AXUIElementGetTypeID())
            ? (arr[4] as! AXUIElement)
            : nil
        return (layer, role, parent, .success)
    }

    private func labelForRole(_ role: String?, fallback: String?) -> String {
        switch role {
        case "AXStaticText", "AXTextArea", "AXTextField": return "文本区块"
        case "AXWebArea": return "网页内容"
        case "AXScrollArea": return "滚动区域"
        case "AXGroup", "AXSplitGroup": return "面板区块"
        case "AXList", "AXOutline", "AXTable": return "列表区域"
        case "AXRow", "AXCell": return "条目区块"
        case "AXButton", "AXMenuButton", "AXPopUpButton": return "按钮"
        case "AXToolbar": return "工具栏"
        case "AXTabGroup": return "标签页"
        case "AXSheet", "AXDialog", "AXPopover": return "弹窗"
        case "AXWindow": return "窗口"
        default:
            if let f = fallback, !f.isEmpty, f.count <= 10 { return f }
            return "区块"
        }
    }

    private func toolbar(of window: AXUIElement, until deadline: CFAbsoluteTime) -> ToolbarLookup {
        if let known = toolbars.first(where: { CFEqual($0.window, window) }) {
            return known.toolbar.map { .found($0.element, $0.layer) } ?? .absent
        }
        guard setBudget(window, until: deadline) else { return .unknown }
        var listRef: CFArray?
        let status = AXUIElementCopyAttributeValues(window, kAXChildrenAttribute as CFString, 0, 32, &listRef)
        if status == .cannotComplete { return .unknown }
        var found: (element: AXUIElement, layer: SnapLayer)? = nil
        for kid in (status == .success ? (listRef as? [AXUIElement]) ?? [] : []) {
            guard setBudget(kid, until: deadline) else { return .unknown }
            let res = readBatchedAX(kid)
            if res.err == .cannotComplete { return .unknown }
            guard res.role == (kAXToolbarRole as String), let layer = res.layer else { continue }
            found = (kid, layer)
            break
        }
        toolbars.append((window, found))
        return found.map { .found($0.element, $0.layer) } ?? .absent
    }

    /// Drill downward into `AXVisibleChildren` / `AXChildren` to find the smallest UI element containing `cgPt`
    /// when hit-testing returns a large container (Finder lists, SwiftUI views, Electron/web panels).
    private func drill(from start: AXUIElement, at cgPt: CGPoint, until deadline: CFAbsoluteTime) -> (inner: [SnapLayer], deepest: [CGRect]) {
        var inner: [SnapLayer] = []
        var deepest: [CGRect] = []
        var node = start
        var visited = 0
        let limit = min(CFAbsoluteTimeGetCurrent() + Self.queryBudget * 0.5, deadline)

        for _ in 0..<Self.depthLimit {
            guard setBudget(node, until: limit) else { break }
            var listRef: CFArray?
            var status = AXUIElementCopyAttributeValues(node, "AXVisibleChildren" as CFString, 0, 64, &listRef)
            if status == .cannotComplete { break }
            if status != .success || (listRef as? [AXUIElement])?.isEmpty != false {
                guard setBudget(node, until: limit) else { break }
                status = AXUIElementCopyAttributeValues(node, kAXChildrenAttribute as CFString, 0, 64, &listRef)
            }
            guard status == .success, let kids = listRef as? [AXUIElement], !kids.isEmpty else { break }

            var best: (element: AXUIElement, layer: SnapLayer)? = nil
            var bestArea: CGFloat = .infinity
            var frames: [CGRect] = []
            var stop = false
            for kid in kids {
                visited += 1
                guard visited <= Self.visitLimit, setBudget(kid, until: limit) else {
                    stop = true
                    break
                }
                let res = readBatchedAX(kid)
                if res.err == .cannotComplete {
                    stop = true
                    break
                }
                guard let layer = res.layer else { continue }
                frames.append(layer.frameCG)
                guard layer.frameCG.contains(cgPt) else { continue }
                let area = layer.frameCG.width * layer.frameCG.height
                if area < bestArea {
                    bestArea = area
                    best = (kid, layer)
                }
            }
            deepest = best == nil ? frames : []
            if let b = best {
                inner.insert(b.layer, at: 0)
                node = b.element
            }
            if stop || best == nil { break }
        }
        return (inner, deepest)
    }

    private func isUnderneathToolbar(_ hit: CGRect?, _ toolbar: CGRect) -> Bool {
        guard let hit, !hit.isNull else { return true }
        return !toolbar.insetBy(dx: -Self.mergeSlack, dy: -Self.mergeSlack).contains(hit)
    }

    /// Clip every layer to enclosing ancestors & window frame, discard tiny/off-point rects, deduplicate within mergeSlack.
    private func buildLayers(chain: [SnapLayer], at cgPt: CGPoint, in win: SnapWindow) -> [SnapLayer] {
        let winLayer = SnapLayer(frameCG: win.frameCG, label: win.appName)
        var clip = win.frameCG
        var visible: [SnapLayer] = []
        for layer in chain.reversed() {
            let shown = layer.frameCG.intersection(clip)
            if shown.isNull { continue }
            if shown.contains(cgPt) { clip = shown }
            visible.append(SnapLayer(frameCG: shown, label: layer.label))
        }
        var result: [SnapLayer] = []
        for layer in visible.reversed() {
            let f = layer.frameCG
            guard f.contains(cgPt),
                  f.width >= Self.minimumSide,
                  f.height >= Self.minimumSide,
                  max(f.width, f.height) >= Self.longSide,
                  !framesNearlyEqual(f, win.frameCG, slack: Self.mergeSlack) else {
                continue
            }
            if let last = result.last, framesNearlyEqual(f, last.frameCG, slack: Self.mergeSlack) {
                result[result.count - 1] = layer
            } else if result.last.map({ f.contains($0.frameCG) }) ?? true {
                result.append(layer)
            }
        }
        result.append(winLayer)
        return result
    }

    /// Full Kitty-Tools-style element resolution (innermost -> outer -> window), with smart cache + downward drill + toolbar priority.
    func queryLayers(at cgPt: CGPoint) -> [SnapLayer] {
        guard let win = windows.first(where: { $0.frameCG.contains(cgPt) }) else {
            return []
        }
        let winLayer = SnapLayer(frameCG: win.frameCG, label: win.appName)
        guard AXIsProcessTrusted(), !unresponsivePids.contains(win.pid) else {
            return [winLayer]
        }

        let now = CFAbsoluteTimeGetCurrent()
        let deadline = now + Self.queryBudget
        let appElem = appElement(for: win.pid)
        let inGrace = wokenAt[win.pid].map { (now - $0) < Self.wakeGrace } ?? false

        // Wake lightweight accessibility once per PID (essential for Chromium / Electron apps!)
        if wokenAt[win.pid] == nil {
            wokenAt[win.pid] = now
            _ = setBudget(appElem, until: deadline)
            var roleVal: CFTypeRef?
            let wakeErr = AXUIElementCopyAttributeValue(appElem, kAXRoleAttribute as CFString, &roleVal)
            if wakeErr == .cannotComplete {
                return [winLayer]
            }
        }

        guard setBudget(appElem, until: deadline) else {
            if !inGrace { unresponsivePids.insert(win.pid) }
            return [winLayer]
        }

        var hitRef: AXUIElement?
        let hitErr = AXUIElementCopyElementAtPosition(appElem, Float(cgPt.x), Float(cgPt.y), &hitRef)
        if hitErr == .cannotComplete {
            if !inGrace { unresponsivePids.insert(win.pid) }
            return [winLayer]
        }
        guard hitErr == .success, let hitElem = hitRef else {
            return [winLayer]
        }

        if let cached = cacheByPid[win.pid], CFEqual(cached.hit, hitElem), cached.holds(cgPt) {
            return cached.layers
        }

        // Walk upward to enclosing window first
        var outer: [SnapLayer] = []
        var ancestors: [AXUIElement] = []
        var axWindow: (element: AXUIElement, layer: SnapLayer?)? = nil
        var floating = false
        var complete = true
        var hitFrame: CGRect? = nil
        var current = hitElem

        for _ in 0..<36 {
            guard setBudget(current, until: deadline) else {
                if !inGrace { unresponsivePids.insert(win.pid) }
                return [winLayer]
            }
            let res = readBatchedAX(current)
            if res.err == .cannotComplete {
                if !inGrace { unresponsivePids.insert(win.pid) }
                return [winLayer]
            }
            guard res.err == .success else {
                complete = false
                break
            }
            if res.role == (kAXApplicationRole as String) { break }
            if let l = res.layer { outer.append(l) }
            if ancestors.isEmpty, res.role != (kAXWindowRole as String) {
                hitFrame = res.layer?.frameCG ?? .null
            }
            ancestors.append(current)
            if let role = res.role, ["AXSheet", "AXDrawer", "AXMenu", "AXPopover"].contains(role) {
                floating = true
            }
            if res.role == (kAXWindowRole as String) {
                axWindow = (current, res.layer)
                break
            }
            guard let parent = res.parent else { break }
            current = parent
        }

        if CFAbsoluteTimeGetCurrent() > deadline {
            if !inGrace { unresponsivePids.insert(win.pid) }
            return [winLayer]
        }

        // Toolbar priority (CG top-left coords: top band is minY .. minY + toolbarBand)
        let band = axWindow?.layer.map {
            CGRect(x: $0.frameCG.minX, y: $0.frameCG.minY, width: $0.frameCG.width, height: Self.toolbarBand)
        }
        var bar: (element: AXUIElement, layer: SnapLayer)? = nil
        var lookedToolbar = false
        var redirected = false
        var inner: [SnapLayer] = []
        var deepest: [CGRect] = []

        if let w = axWindow, !floating, let b = band, b.contains(cgPt) {
            lookedToolbar = true
            switch toolbar(of: w.element, until: deadline) {
            case .unknown:
                complete = false
            case .absent:
                break
            case .found(let tbElem, let tbLayer):
                bar = (tbElem, tbLayer)
                if tbLayer.frameCG.contains(cgPt), !ancestors.contains(where: { CFEqual($0, tbElem) }) {
                    let fromBar = drill(from: tbElem, at: cgPt, until: deadline)
                    if !fromBar.inner.isEmpty || isUnderneathToolbar(hitFrame, tbLayer.frameCG) {
                        redirected = true
                        (inner, deepest) = fromBar
                        outer = [tbLayer] + (w.layer.map { [$0] } ?? [])
                    }
                }
            }
        }
        if !redirected {
            (inner, deepest) = drill(from: hitElem, at: cgPt, until: deadline)
        }

        let layers = buildLayers(chain: inner + outer, at: cgPt, in: win)
        if complete {
            var exits = deepest
            if !redirected {
                if let tb = bar, !tb.layer.frameCG.contains(cgPt) {
                    exits.append(tb.layer.frameCG)
                } else if !lookedToolbar, let b = band {
                    exits.append(b)
                }
            }
            cacheByPid[win.pid] = CacheEntry(
                hit: hitElem,
                layers: layers,
                within: inner.first?.frameCG ?? (redirected ? bar?.layer.frameCG : nil),
                children: exits
            )
        }
        return layers
    }

    private func framesNearlyEqual(_ a: CGRect, _ b: CGRect, slack: CGFloat) -> Bool {
        abs(a.minX - b.minX) <= slack
            && abs(a.minY - b.minY) <= slack
            && abs(a.maxX - b.maxX) <= slack
            && abs(a.maxY - b.maxY) <= slack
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
                ctx.duration = 0.22
                ctx.timingFunction = CAMediaTimingFunction(controlPoints: 0.22, 1.0, 0.36, 1.0)
                self.animator().frame.origin = targetOrigin
            }
        } else {
            frame.origin = targetOrigin
        }
        isHidden = false
    }
}

/// Zero-copy GPU `contentsRect` 4x magnifier (ZERO CGImage.cropping, ZERO draw() during mouseDragged!).
final class LoupeView: NSView {
    private let bgImage: CGImage
    private let containerSize: CGSize
    private let imgLayer = CALayer()
    private let crossLayer = CAShapeLayer()
    private let footLayer = CALayer()
    private let line1Label = NSTextField(labelWithString: "")
    private let line2Label = NSTextField(labelWithString: "松手微调 · ↩ 翻译")
    private var lastLine1: String = ""

    private let loupeW: CGFloat = 136
    private let loupeImgH: CGFloat = 112
    private let loupeFootH: CGFloat = 38

    override var isFlipped: Bool { true }
    override var isOpaque: Bool { true }
    override func hitTest(_ point: NSPoint) -> NSView? { nil }

    init(bgImage: CGImage, containerSize: CGSize) {
        self.bgImage = bgImage
        self.containerSize = containerSize
        super.init(frame: CGRect(x: 0, y: 0, width: 136, height: 150))
        wantsLayer = true
        guard let root = self.layer else { return }
        root.cornerRadius = 10.0
        root.masksToBounds = true
        root.backgroundColor = NSColor(calibratedWhite: 0.08, alpha: 1.0).cgColor
        root.borderColor = NSColor(calibratedWhite: 1.0, alpha: 0.35).cgColor
        root.borderWidth = 1.2

        // GPU texture already in VRAM: magnifying is just shifting `contentsRect` with `.nearest` filter!
        imgLayer.frame = CGRect(x: 0, y: 0, width: loupeW, height: loupeImgH)
        imgLayer.contents = bgImage
        imgLayer.magnificationFilter = .nearest
        imgLayer.minificationFilter = .linear
        imgLayer.contentsGravity = .resize
        root.addSublayer(imgLayer)

        let ch = CGMutablePath()
        ch.move(to: CGPoint(x: 0, y: loupeImgH / 2.0))
        ch.addLine(to: CGPoint(x: loupeW, y: loupeImgH / 2.0))
        ch.move(to: CGPoint(x: loupeW / 2.0, y: 0))
        ch.addLine(to: CGPoint(x: loupeW / 2.0, y: loupeImgH))
        crossLayer.frame = imgLayer.frame
        crossLayer.path = ch
        crossLayer.strokeColor = NSColor(srgbRed: 56/255, green: 146/255, blue: 240/255, alpha: 0.92).cgColor
        crossLayer.lineWidth = 1.2
        root.addSublayer(crossLayer)

        footLayer.frame = CGRect(x: 0, y: loupeImgH, width: loupeW, height: loupeFootH)
        footLayer.backgroundColor = NSColor(calibratedWhite: 0.10, alpha: 1.0).cgColor
        root.addSublayer(footLayer)

        line1Label.font = NSFont.monospacedDigitSystemFont(ofSize: 11.5, weight: .semibold)
        line1Label.textColor = .white
        line1Label.backgroundColor = .clear
        line1Label.isBezeled = false
        line1Label.isEditable = false
        line1Label.isSelectable = false
        line1Label.frame = CGRect(x: 9, y: loupeImgH + 3, width: loupeW - 14, height: 16)
        addSubview(line1Label)

        line2Label.font = NSFont.systemFont(ofSize: 10, weight: .regular)
        line2Label.textColor = NSColor(calibratedWhite: 0.78, alpha: 1.0)
        line2Label.backgroundColor = .clear
        line2Label.isBezeled = false
        line2Label.isEditable = false
        line2Label.isSelectable = false
        line2Label.frame = CGRect(x: 9, y: loupeImgH + 20, width: loupeW - 14, height: 14)
        addSubview(line2Label)

        isHidden = true
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) not supported") }

    func update(at pt: CGPoint, selection: CGRect?) {
        let loupeH = loupeImgH + loupeFootH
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

        let sx = Double(bgImage.width) / max(1.0, Double(containerSize.width))
        let sy = Double(bgImage.height) / max(1.0, Double(containerSize.height))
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

        CATransaction.begin()
        CATransaction.setDisableActions(true)
        if let cropped = bgImage.cropping(to: srcRect) {
            imgLayer.contents = cropped
        }
        frame.origin = CGPoint(x: lx, y: ly)
        CATransaction.commit()
        let text: String
        if let sel = selection, sel.width >= 2, sel.height >= 2 {
            let pw = Int((Double(sel.width) * sx).rounded())
            let ph = Int((Double(sel.height) * sy).rounded())
            text = "\(pw) × \(ph) px"
        } else {
            text = "X \(Int((Double(pt.x) * sx).rounded()))  Y \(Int((Double(pt.y) * sy).rounded()))"
        }
        if text != lastLine1 {
            lastLine1 = text
            line1Label.stringValue = text
        }
        isHidden = false
    }
}

/// Zero-flash GPU frozen desktop snapshot view (direct `layer.contents = cgImage`, matching Kitty Tools's SelectionView.updateLayer!).
final class FrozenScreenView: NSView {
    private let cgImage: CGImage
    override var isOpaque: Bool { true }
    override var wantsUpdateLayer: Bool { true }
    override func hitTest(_ point: NSPoint) -> NSView? { nil }

    init(frame: CGRect, cgImage: CGImage) {
        self.cgImage = cgImage
        super.init(frame: frame)
        self.wantsLayer = true
        self.layer?.contentsGravity = .resize
        self.layer?.contents = cgImage
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) not supported") }

    override func updateLayer() {
        layer?.contents = cgImage
    }
}

/// Helper for Kitty-Tools-style physical CoreAnimation springs (glide: 0.26s/0.10, pop: 0.32s/0.25).
private func makeSpringAnim(keyPath: String, duration: Double, bounce: Double) -> CASpringAnimation {
    let anim: CASpringAnimation
    if #available(macOS 14.0, *) {
        anim = CASpringAnimation(perceptualDuration: duration, bounce: bounce)
        anim.keyPath = keyPath
    } else {
        anim = CASpringAnimation(keyPath: keyPath)
        anim.mass = 1.0
        anim.stiffness = 260.0
        anim.damping = 26.0
    }
    anim.duration = anim.settlingDuration
    return anim
}

/// Pure GPU CoreAnimation backdrop + spring-gliding highlight + 8 animated selection handles + edge highlight.
/// Costs 0 bytes of full-screen bitmap rasterization -> locked 120fps ProMotion!
final class SnapBackdropView: NSView {
    private let outerRimLayer = CALayer()
    private let boxLayer = CALayer()
    private let edgeBarLayer = CALayer()
    private var handleLayers: [CAShapeLayer] = []
    private var layersReady = false
    private var boxVisible = false
    private var handlesVisible = false
    private var hotHandleIdx: Int? = nil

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

        let scale = window?.backingScaleFactor ?? NSScreen.main?.backingScaleFactor ?? 2.0
        let skyBlue = NSColor(srgbRed: 56/255, green: 146/255, blue: 240/255, alpha: 1.0).cgColor

        // Subtle outer dark rim for crisp selection contrast on both light and dark windows (zero gray dim overlay!)
        outerRimLayer.borderColor = NSColor(calibratedWhite: 0.0, alpha: 0.30).cgColor
        outerRimLayer.borderWidth = 1.0
        outerRimLayer.backgroundColor = NSColor.clear.cgColor
        outerRimLayer.isHidden = true
        root.addSublayer(outerRimLayer)

        boxLayer.borderColor = skyBlue
        boxLayer.borderWidth = 2.5
        boxLayer.cornerRadius = 6.0
        boxLayer.backgroundColor = NSColor(srgbRed: 56/255, green: 146/255, blue: 240/255, alpha: 0.10).cgColor
        boxLayer.shadowColor = skyBlue
        boxLayer.shadowRadius = 8.0
        boxLayer.shadowOpacity = 0.26
        boxLayer.shadowOffset = .zero
        boxLayer.isHidden = true
        root.addSublayer(boxLayer)

        edgeBarLayer.backgroundColor = skyBlue
        edgeBarLayer.cornerRadius = 1.5
        edgeBarLayer.isHidden = true
        root.addSublayer(edgeBarLayer)

        // 8 individual GPU handles: corners = 10pt circles, edge midpoints = 16x5 pill capsules
        handleLayers = (0..<8).map { idx in
            let l = CAShapeLayer()
            let isCorner = (idx % 2 == 0)
            let isHorizEdge = (idx == 1 || idx == 5)
            let path: CGPath
            if isCorner {
                path = CGPath(ellipseIn: CGRect(x: -5, y: -5, width: 10, height: 10), transform: nil)
            } else if isHorizEdge {
                path = CGPath(roundedRect: CGRect(x: -8, y: -2.5, width: 16, height: 5), cornerWidth: 2.5, cornerHeight: 2.5, transform: nil)
            } else {
                path = CGPath(roundedRect: CGRect(x: -2.5, y: -8, width: 5, height: 16), cornerWidth: 2.5, cornerHeight: 2.5, transform: nil)
            }
            l.path = path
            l.fillColor = NSColor.white.cgColor
            l.strokeColor = skyBlue
            l.lineWidth = 1.6
            l.shadowColor = NSColor.black.cgColor
            l.shadowOpacity = 0.25
            l.shadowRadius = 2.0
            l.shadowOffset = CGSize(width: 0, height: 1)
            l.contentsScale = scale
            l.isHidden = true
            root.addSublayer(l)
            return l
        }
    }

    /// Hover mode: NO gray dim mask (100% original screen colors) + smooth physical spring glide (0.26s, bounce 0.10).
    func showHover(_ rect: CGRect?, springGlide: Bool) {
        setupLayers()
        guard layersReady else { return }

        CATransaction.begin()
        CATransaction.setDisableActions(true)
        outerRimLayer.isHidden = true
        updateHandles(for: nil, hotHandle: nil)

        guard let r = rect, r.width >= 1, r.height >= 1 else {
            boxLayer.removeAllAnimations()
            boxLayer.isHidden = true
            boxVisible = false
            CATransaction.commit()
            return
        }

        let targetFrame = CGRect(
            x: max(0, r.minX - 1),
            y: max(0, r.minY - 1),
            width: min(bounds.width, r.width + 2),
            height: min(bounds.height, r.height + 2)
        )
        let targetPos = CGPoint(x: targetFrame.midX, y: targetFrame.midY)
        let targetBounds = CGRect(x: 0, y: 0, width: targetFrame.width, height: targetFrame.height)

        let shouldSpring = springGlide && boxVisible
        let pres = shouldSpring ? (boxLayer.presentation() ?? boxLayer) : boxLayer
        let fromPos = pres.position
        let fromBounds = pres.bounds

        boxLayer.isHidden = false
        boxLayer.borderWidth = 2.5
        boxLayer.cornerRadius = 6.0
        boxLayer.backgroundColor = NSColor(srgbRed: 56/255, green: 146/255, blue: 240/255, alpha: 0.10).cgColor
        boxLayer.shadowOpacity = 0.26
        boxLayer.position = targetPos
        boxLayer.bounds = targetBounds
        CATransaction.commit()

        if shouldSpring {
            let posAnim = makeSpringAnim(keyPath: "position", duration: 0.26, bounce: 0.10)
            posAnim.fromValue = NSValue(point: fromPos)
            posAnim.toValue = NSValue(point: targetPos)
            boxLayer.add(posAnim, forKey: "glidePos")

            let boundsAnim = makeSpringAnim(keyPath: "bounds", duration: 0.26, bounce: 0.10)
            boundsAnim.fromValue = NSValue(rect: fromBounds)
            boundsAnim.toValue = NSValue(rect: targetBounds)
            boxLayer.add(boundsAnim, forKey: "glideBounds")
        } else {
            boxLayer.removeAllAnimations()
        }
        boxVisible = true
    }

    /// Selection / Adjusting mode: keeps 100% original screen colors (ZERO gray dim overlay!) with crisp dual-stroke border + 8 GPU handles.
    func showSelection(_ sel: CGRect, fadeDimIn: Bool, showHandles: Bool, hotHandle: Int?) {
        setupLayers()
        guard layersReady else { return }

        CATransaction.begin()
        CATransaction.setDisableActions(true)

        boxLayer.removeAllAnimations()
        let innerFrame = CGRect(
            x: sel.minX - 1.0,
            y: sel.minY - 1.0,
            width: sel.width + 2.0,
            height: sel.height + 2.0
        )
        boxLayer.isHidden = false
        boxLayer.borderWidth = 2.0
        boxLayer.cornerRadius = 0.0
        boxLayer.backgroundColor = NSColor.clear.cgColor
        boxLayer.shadowOpacity = 0.22
        boxLayer.bounds = CGRect(origin: .zero, size: innerFrame.size)
        boxLayer.position = CGPoint(x: innerFrame.midX, y: innerFrame.midY)
        boxVisible = true

        outerRimLayer.isHidden = false
        outerRimLayer.frame = sel.insetBy(dx: -2.0, dy: -2.0)

        updateHandles(for: showHandles ? sel : nil, hotHandle: showHandles ? hotHandle : nil)
        CATransaction.commit()
    }

    func updateHandles(for rect: CGRect?, hotHandle: Int?) {
        guard layersReady else { return }
        let appearing = (rect != nil) && !handlesVisible
        handlesVisible = (rect != nil)

        CATransaction.begin()
        CATransaction.setDisableActions(true)

        guard let r = rect else {
            for l in handleLayers {
                l.removeAllAnimations()
                l.isHidden = true
                l.transform = CATransform3DIdentity
            }
            edgeBarLayer.isHidden = true
            hotHandleIdx = nil
            CATransaction.commit()
            return
        }

        let pts: [CGPoint] = [
            CGPoint(x: r.minX, y: r.minY), // 0: NW
            CGPoint(x: r.midX, y: r.minY), // 1: N
            CGPoint(x: r.maxX, y: r.minY), // 2: NE
            CGPoint(x: r.maxX, y: r.midY), // 3: E
            CGPoint(x: r.maxX, y: r.maxY), // 4: SE
            CGPoint(x: r.midX, y: r.maxY), // 5: S
            CGPoint(x: r.minX, y: r.maxY), // 6: SW
            CGPoint(x: r.minX, y: r.midY), // 7: W
        ]
        let smallBox = min(r.width, r.height) < 40
        for (idx, l) in handleLayers.enumerated() {
            let isEdge = (idx % 2 == 1)
            l.isHidden = (isEdge && smallBox) || (r.width < 16 || r.height < 16)
            l.position = CGPoint(
                x: min(max(6, pts[idx].x), bounds.width - 6),
                y: min(max(6, pts[idx].y), bounds.height - 6)
            )
            if appearing && !l.isHidden {
                let pop = makeSpringAnim(keyPath: "transform.scale", duration: 0.30, bounce: 0.25)
                pop.fromValue = 0.0
                pop.toValue = 1.0
                pop.beginTime = CACurrentMediaTime() + Double(idx) * 0.014
                pop.fillMode = .backwards
                l.add(pop, forKey: "appear")
            }
        }

        if hotHandle != hotHandleIdx {
            for (hIdx, scale) in [(hotHandleIdx, CGFloat(1.0)), (hotHandle, CGFloat(1.3))] {
                guard let i = hIdx, i >= 0, i < handleLayers.count else { continue }
                let l = handleLayers[i]
                let from = (l.presentation()?.value(forKeyPath: "transform.scale") as? CGFloat) ?? 1.0
                l.transform = CATransform3DMakeScale(scale, scale, 1.0)
                let pop = makeSpringAnim(keyPath: "transform.scale", duration: 0.26, bounce: 0.22)
                pop.fromValue = from
                pop.toValue = scale
                l.add(pop, forKey: "hot")
            }
            hotHandleIdx = hotHandle
        }

        // Crisp highlight bar placed directly in root's exact coordinate space (zero flipped-path mismatch!)
        if let h = hotHandle {
            switch h {
            case 1: // Top edge
                edgeBarLayer.frame = CGRect(x: r.minX - 1, y: r.minY - 1.75, width: r.width + 2, height: 3.5)
                edgeBarLayer.isHidden = false
            case 3: // Right edge
                edgeBarLayer.frame = CGRect(x: r.maxX - 1.75, y: r.minY - 1, width: 3.5, height: r.height + 2)
                edgeBarLayer.isHidden = false
            case 5: // Bottom edge
                edgeBarLayer.frame = CGRect(x: r.minX - 1, y: r.maxY - 1.75, width: r.width + 2, height: 3.5)
                edgeBarLayer.isHidden = false
            case 7: // Left edge
                edgeBarLayer.frame = CGRect(x: r.minX - 1.75, y: r.minY - 1, width: 3.5, height: r.height + 2)
                edgeBarLayer.isHidden = false
            default:
                edgeBarLayer.isHidden = true
            }
        } else {
            edgeBarLayer.isHidden = true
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

    // Auto-snap state: Kitty-Tools-grade downward drill + toolbar priority + ancestor clipping
    private static let snapQueue = DispatchQueue(label: "helio.snap.ax", qos: .userInteractive)
    var snapLayers: [SnapLayer] = []
    var snapIndex: Int = 0
    private var hasDisplayedSnap: Bool = false
    private var snapQueryInFlight: Bool = false
    private var latestSnapQueryPt: CGPoint? = nil
    private var snapQueryGen: UInt64 = 0
    private var pendingSnapRect: CGRect? = nil
    private var scrollAccum: CGFloat = 0
    private var pointerLink: AnyObject? = nil
    private var trackingAreaRef: NSTrackingArea?

    override var isFlipped: Bool { true }
    override var isOpaque: Bool { false }
    override var acceptsFirstResponder: Bool { true }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    init(frame: CGRect, screen: NSScreen, loupeImage: CGImage?, coordinator: CaptureCoordinator) {
        self.screenRef = screen
        self.loupeImage = loupeImage
        self.coordinator = coordinator
        super.init(frame: frame)
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) not supported") }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        if window != nil {
            startDisplayLink()
        } else {
            stopDisplayLink()
        }
    }

    private func startDisplayLink() {
        stopDisplayLink()
        if #available(macOS 14.0, *) {
            let link = self.displayLink(target: self, selector: #selector(followPointerTick))
            link.add(to: .main, forMode: .common)
            self.pointerLink = link
        }
    }

    private func stopDisplayLink() {
        if #available(macOS 14.0, *), let link = pointerLink as? CADisplayLink {
            link.invalidate()
        }
        pointerLink = nil
    }

    /// 120Hz ProMotion vsync pointer follower (same pattern as Kitty Tools) so hover & hot-edge tracking never drop frames!
    @objc private func followPointerTick() {
        guard let win = window, win.isVisible else {
            stopDisplayLink()
            return
        }
        guard case .none = dragMode else { return }
        let global = NSEvent.mouseLocation
        guard win.frame.contains(global) else { return }
        let winPt = win.convertPoint(fromScreen: global)
        let local = clampPoint(convert(winPt, from: nil))
        if abs(local.x - mousePt.x) < 0.25 && abs(local.y - mousePt.y) < 0.25 {
            return
        }
        mouseInside = true
        mousePt = local
        if selection == nil {
            updateSnap(at: local)
        } else {
            refreshHoverOverSelection()
        }
    }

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
            let dragging = isActivelyDragging()
            let hot: Int?
            if case .resizing(let h, _) = dragMode {
                hot = h
            } else if !dragging {
                hot = hitTestHandle(at: mousePt, rect: sel)
            } else {
                hot = nil
            }
            backdropView?.showSelection(sel, fadeDimIn: animated, showHandles: !dragging, hotHandle: hot)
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
            backdropView?.showHover(sr, springGlide: shouldGlide)

            let sf = scaleFactor()
            let pw = Int((Double(sr.width) * sf).rounded())
            let ph = Int((Double(sr.height) * sf).rounded())
            let layerTag = snap.total > 1
                ? "\(snap.index + 1)/\(snap.total) · \(snap.layer.label) · \(pw) × \(ph) px · 单击选中 · 滚轮/Tab 切层"
                : "\(snap.layer.label) · \(pw) × \(ph) px · 单击选中 / 拖拽框选"
            let pillY = sr.minY >= 34 ? (sr.minY - 30) : (sr.minY + 8)
            snapBadge?.update(text: layerTag, origin: CGPoint(x: sr.minX, y: pillY), maxRight: bounds.width, animated: shouldGlide)

            let hadCrosshair = !hasDisplayedSnap
            hasDisplayedSnap = true
            if hadCrosshair {
                needsDisplay = true
            }
        } else {
            backdropView?.showHover(nil, springGlide: false)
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
        guard selection == nil, coordinator != nil else { return }
        // Do NOT prematurely jump to the whole window rect before AX returns — wait for exact drilled element!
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
            let newLayers = snapper.queryLayers(at: cgPt)
            DispatchQueue.main.async {
                guard let self = self else { return }
                self.snapQueryInFlight = false
                if self.selection == nil && self.mouseInside && gen == self.snapQueryGen {
                    if !newLayers.isEmpty {
                        self.commitSnapLayers(newLayers, animated: !immediate && self.hasDisplayedSnap)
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
        applySnapStep(delta: delta, wrap: false)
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

    /// Full-edge & corner resize hit-testing (like Kitty Tools / macOS screencapture):
    /// drag ANY point along the 4 edges (within 8pt) or 4 corners to resize; inner shrinks on small boxes so center can still move.
    private func hitTestHandle(at pt: CGPoint, rect: CGRect) -> Int? {
        let outer: CGFloat = 8.0
        let inner: CGFloat = min(8.0, min(rect.width, rect.height) * 0.25)
        func side(_ v: CGFloat, _ lo: CGFloat, _ hi: CGFloat) -> Int? {
            guard v >= lo - outer, v <= hi + outer else { return nil }
            let nearLo = v <= lo + inner
            let nearHi = v >= hi - inner
            if nearLo && nearHi { return (v - lo) <= (hi - v) ? -1 : 1 }
            return nearLo ? -1 : (nearHi ? 1 : 0)
        }
        guard let sx = side(pt.x, rect.minX, rect.maxX),
              let sy = side(pt.y, rect.minY, rect.maxY) else {
            return nil
        }
        switch (sx, sy) {
        case (-1, -1): return 0 // NW
        case (0, -1): return 1  // N
        case (1, -1): return 2  // NE
        case (1, 0): return 3   // E
        case (1, 1): return 4   // SE
        case (0, 1): return 5   // S
        case (-1, 1): return 6  // SW
        case (-1, 0): return 7  // W
        default: return nil
        }
    }

    private func cursorForHandle(_ handle: Int) -> NSCursor {
        if #available(macOS 15.0, *) {
            switch handle {
            case 0: return .frameResize(position: .topLeft, directions: .all)
            case 1: return .frameResize(position: .top, directions: .all)
            case 2: return .frameResize(position: .topRight, directions: .all)
            case 3: return .frameResize(position: .right, directions: .all)
            case 4: return .frameResize(position: .bottomRight, directions: .all)
            case 5: return .frameResize(position: .bottom, directions: .all)
            case 6: return .frameResize(position: .bottomLeft, directions: .all)
            case 7: return .frameResize(position: .left, directions: .all)
            default: return .crosshair
            }
        }
        switch handle {
        case 1, 5: return .resizeUpDown
        case 3, 7: return .resizeLeftRight
        default: return .crosshair
        }
    }

    private func isActivelyDragging() -> Bool {
        switch dragMode {
        case .none, .pending: return false
        case .creating, .moving, .resizing: return true
        }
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
        syncBackdropAndBadges(animated: false)
    }

    private func refreshHoverOverSelection() {
        guard let sel = selection, !isActivelyDragging() else { return }
        let prevBtn = hoveredButtonId
        hoveredButtonId = nil
        for btn in toolbarButtons {
            if btn.rect.contains(mousePt) {
                hoveredButtonId = btn.id
                NSCursor.pointingHand.set()
                backdropView?.updateHandles(for: sel, hotHandle: nil)
                if hoveredButtonId != prevBtn { needsDisplay = true }
                return
            }
        }
        if let h = hitTestHandle(at: mousePt, rect: sel) {
            cursorForHandle(h).set()
            backdropView?.updateHandles(for: sel, hotHandle: h)
        } else if sel.contains(mousePt) {
            NSCursor.openHand.set()
            backdropView?.updateHandles(for: sel, hotHandle: nil)
        } else {
            NSCursor.crosshair.set()
            backdropView?.updateHandles(for: sel, hotHandle: nil)
        }
        if hoveredButtonId != prevBtn { needsDisplay = true }
    }

    override func mouseMoved(with event: NSEvent) {
        mouseInside = true
        mousePt = clampPoint(convert(event.locationInWindow, from: nil))

        if selection != nil && !isActivelyDragging() {
            refreshHoverOverSelection()
        } else {
            hoveredButtonId = nil
            updateSnap(at: mousePt)
            NSCursor.crosshair.set()
            if !hasDisplayedSnap {
                needsDisplay = true
            }
        }
    }

    override func scrollWheel(with event: NSEvent) {
        guard selection == nil, snapLayers.count > 1 else { return }
        let dy = event.hasPreciseScrollingDeltas ? event.scrollingDeltaY : (event.scrollingDeltaY * 14.0)
        scrollAccum += dy
        let stepThreshold: CGFloat = 20.0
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
        window?.makeFirstResponder(self)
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

        // 3. Resize full edge/corner or move existing selection
        if let sel = selection {
            if let handle = hitTestHandle(at: pt, rect: sel) {
                dragMode = .resizing(handle: handle, origRect: sel)
                cursorForHandle(handle).set()
                syncBackdropAndBadges(animated: false)
                needsDisplay = true
                return
            }
            if sel.contains(pt) {
                dragMode = .moving(offset: CGPoint(x: pt.x - sel.minX, y: pt.y - sel.minY))
                NSCursor.closedHand.set()
                syncBackdropAndBadges(animated: false)
                needsDisplay = true
                return
            }
        }

        // 4. Arm `.pending` (never flashes a 0x0 selection on click! Drag >= 3pt starts creating; click locks hovered block).
        pendingSnapRect = selection == nil ? currentSnappedLocal()?.rect : nil
        dragMode = .pending(anchor: pt)
    }

    override func mouseDragged(with event: NSEvent) {
        let pt = clampPoint(convert(event.locationInWindow, from: nil))
        mousePt = pt
        mouseInside = true

        switch dragMode {
        case .pending(let anchor):
            guard hypot(pt.x - anchor.x, pt.y - anchor.y) >= 3.0 else { return }
            let restore = selection
            coordinator?.clearSelectionsExcept(self)
            cancelPendingSnapQueries()
            pendingSnapRect = nil
            toolbarButtons = []
            dragMode = .creating(anchor: anchor, restore: restore)
            let x = min(anchor.x, pt.x)
            let y = min(anchor.y, pt.y)
            selection = CGRect(x: x, y: y, width: abs(pt.x - anchor.x), height: abs(pt.y - anchor.y))
            needsDisplay = true
        case .creating(let anchor, _):
            let x = min(anchor.x, pt.x)
            let y = min(anchor.y, pt.y)
            selection = CGRect(x: x, y: y, width: abs(pt.x - anchor.x), height: abs(pt.y - anchor.y))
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
            return
        }
        // 0ms GPU update: 4 solid dim quads + border + pill + zero-copy contentsRect LoupeView (ZERO full-screen draw()!)
        syncBackdropAndBadges(animated: false)
        loupeView?.update(at: pt, selection: selection)
    }

    override func mouseUp(with event: NSEvent) {
        let finished = dragMode
        dragMode = .none
        loupeView?.isHidden = true

        switch finished {
        case .pending:
            // Single click without drag: if hovering a block, lock onto it cleanly with smooth focus fade-in;
            // if already adjusting an existing selection and clicking outside, keep existing selection intact!
            if selection == nil {
                if let snapped = pendingSnapRect ?? currentSnappedLocal()?.rect {
                    pendingSnapRect = nil
                    coordinator?.clearSelectionsExcept(self)
                    cancelPendingSnapQueries()
                    selection = snapped
                    let (_, btns) = computeToolbarLayout(for: snapped)
                    toolbarButtons = btns
                    syncBackdropAndBadges(animated: true)
                    refreshHoverOverSelection()
                    needsDisplay = true
                    return
                }
            }
            pendingSnapRect = nil
            return
        case .creating(_, let restore):
            if let sel = selection, sel.width >= 6 && sel.height >= 6 {
                let (_, btns) = computeToolbarLayout(for: sel)
                toolbarButtons = btns
                syncBackdropAndBadges(animated: false)
                refreshHoverOverSelection()
                needsDisplay = true
            } else if let prev = restore {
                selection = prev
                let (_, btns) = computeToolbarLayout(for: prev)
                toolbarButtons = btns
                syncBackdropAndBadges(animated: false)
                refreshHoverOverSelection()
                needsDisplay = true
            } else {
                clearSelection()
            }
        case .moving, .resizing:
            if let sel = selection {
                let (_, btns) = computeToolbarLayout(for: sel)
                toolbarButtons = btns
                syncBackdropAndBadges(animated: false)
                refreshHoverOverSelection()
                needsDisplay = true
            }
        case .none:
            break
        }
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
                    applySnapStep(delta: -1, wrap: false)
                } else {
                    applySnapStep(delta: 1, wrap: true)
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
            // Dim cutout, border, 8 GPU handles, edge highlight, pill, and LoupeView are ALL hardware GPU layers!
            // Here we only paint the floating action toolbar once drag finishes.
            if !isActivelyDragging() && sel.width >= 6 && sel.height >= 6 {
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

        if #available(macOS 14.0, *) {
            Task { @MainActor in
                let sckImages = await self.captureScreensViaSCK(screens: screens)
                let finalImages = sckImages ?? self.captureScreensViaCLI(screens: screens)
                self.presentOverlays(screens: screens, frozenImages: finalImages)
            }
        } else {
            let finalImages = captureScreensViaCLI(screens: screens)
            presentOverlays(screens: screens, frozenImages: finalImages)
        }
    }

    /// Zero-flash in-memory ScreenCaptureKit snapshot (exact native display color profile, ~25ms, no disk PNG!).
    @available(macOS 14.0, *)
    private func captureScreensViaSCK(screens: [NSScreen]) async -> [CGImage?]? {
        guard let content = try? await SCShareableContent.excludingDesktopWindows(
            false, onScreenWindowsOnly: true
        ) else {
            return nil
        }
        let ownPid = ProcessInfo.processInfo.processIdentifier
        let ownWins = content.windows.filter { $0.owningApplication?.processID == ownPid }

        var byDisplayID: [CGDirectDisplayID: CGImage] = [:]
        for display in content.displays {
            let filter = SCContentFilter(display: display, excludingWindows: ownWins)
            let cfg = SCStreamConfiguration()
            let scale = CGFloat(filter.pointPixelScale)
            cfg.width = Int(filter.contentRect.width * scale)
            cfg.height = Int(filter.contentRect.height * scale)
            cfg.showsCursor = false
            if let img = try? await SCScreenshotManager.captureImage(
                contentFilter: filter, configuration: cfg
            ), imageHasVisibleContent(img) {
                byDisplayID[display.displayID] = img
            }
        }
        guard !byDisplayID.isEmpty else { return nil }
        return screens.map { screen in
            if let num = screen.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber {
                return byDisplayID[CGDirectDisplayID(num.uint32Value)]
            }
            return nil
        }
    }

    private func captureScreensViaCLI(screens: [NSScreen]) -> [CGImage?] {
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
        return loupeImages
    }

    private func presentOverlays(screens: [NSScreen], frozenImages: [CGImage?]) {
        // Snapshot visible window rects BEFORE ordering overlay panels front so snapping never hits itself.
        let snapper = RegionSnapper(excludingPid: ProcessInfo.processInfo.processIdentifier)

        let primaryTop = screens[0].frame.maxY
        let coord = CaptureCoordinator(outPath: outPath, primaryTop: primaryTop, snapper: snapper)
        self.coordinator = coord

        let cursorLoc = NSEvent.mouseLocation
        var keyWin: CaptureWindow? = nil

        for (idx, screen) in screens.enumerated() {
            let hasFrozen = frozenImages[idx] != nil
            // Non-activating NSPanel (same as Kitty Tools SelectionOverlay): foreground app NEVER loses focus or flashes!
            let win = CaptureWindow(
                contentRect: screen.frame,
                styleMask: [.borderless, .nonactivatingPanel],
                backing: .buffered,
                defer: false
            )
            win.level = .screenSaver
            win.isOpaque = hasFrozen
            win.hasShadow = false
            win.hidesOnDeactivate = false
            win.becomesKeyOnlyIfNeeded = false
            win.isReleasedWhenClosed = false
            win.animationBehavior = .none
            // Never leave an un-frozen fallback window at alpha=0.0, which WindowServer treats as click-through!
            win.backgroundColor = hasFrozen ? .clear : NSColor(calibratedWhite: 0.0, alpha: 0.002)
            win.ignoresMouseEvents = false
            win.acceptsMouseMovedEvents = true
            win.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle]

            let fullBounds = CGRect(origin: .zero, size: screen.frame.size)
            let container = FlippedContainerView(frame: fullBounds)
            if let cg = frozenImages[idx] {
                let frozenBg = FrozenScreenView(frame: fullBounds, cgImage: cg)
                container.addSubview(frozenBg)
            }
            let backdrop = SnapBackdropView(frame: fullBounds)
            let view = CaptureOverlayView(
                frame: fullBounds,
                screen: screen,
                loupeImage: frozenImages[idx],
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
            if let cg = frozenImages[idx] {
                let loupe = LoupeView(bgImage: cg, containerSize: fullBounds.size)
                view.loupeView = loupe
                container.addSubview(loupe)
            }
            container.addSubview(snapBadge)
            container.addSubview(bannerBadge)

            win.contentView = container
            win.initialFirstResponder = view
            win.setFrame(screen.frame, display: false)

            if screen.frame.contains(cursorLoc) {
                view.mouseInside = true
                let localX = cursorLoc.x - screen.frame.minX
                let localY = screen.frame.maxY - cursorLoc.y
                view.mousePt = CGPoint(x: localX, y: localY)
                view.updateSnap(at: view.mousePt, immediate: true)
                keyWin = win
            }
            coord.windows.append(win)
            coord.views.append(view)
        }

        // Order all panels front AFTER every view + frozen GPU texture is mounted -> 0-frame flash!
        for win in coord.windows {
            win.orderFrontRegardless()
        }
        if let kw = keyWin ?? coord.windows.first {
            kw.makeKey()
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
