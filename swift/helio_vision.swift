import AppKit
import CoreGraphics
import Foundation
import Vision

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

func runOCR(imagePath: String) {
    guard let cgImage = loadCGImage(path: imagePath) else {
        fputs("Failed to load image: \(imagePath)\n", stderr)
        exit(1)
    }

    let imgW = Double(cgImage.width)
    let imgH = Double(cgImage.height)

    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = true
    request.automaticallyDetectsLanguage = true

    let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
    do {
        try handler.perform([request])
    } catch {
        fputs("Vision OCR failed: \(error)\n", stderr)
        exit(1)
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

    let encoder = JSONEncoder()
    if let data = try? encoder.encode(blocks), let out = String(data: data, encoding: .utf8) {
        print(out)
    } else {
        print("[]")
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

func runRender(imagePath: String, overlaysPath: String, outPath: String) {
    guard let cgImage = loadCGImage(path: imagePath) else {
        fputs("Failed to load image: \(imagePath)\n", stderr)
        exit(1)
    }
    guard
        let jsonData = try? Data(contentsOf: URL(fileURLWithPath: overlaysPath)),
        let blocks = try? JSONDecoder().decode([RenderBlock].self, from: jsonData)
    else {
        fputs("Failed to parse overlays JSON: \(overlaysPath)\n", stderr)
        exit(1)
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
        fputs("Failed to create CGContext\n", stderr)
        exit(1)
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
        fputs("Failed to create output CGImage\n", stderr)
        exit(1)
    }

    let rep = NSBitmapImageRep(cgImage: outImage)
    guard let pngData = rep.representation(using: .png, properties: [:]) else {
        fputs("Failed to encode PNG\n", stderr)
        exit(1)
    }
    do {
        try pngData.write(to: URL(fileURLWithPath: outPath))
    } catch {
        fputs("Failed to write output PNG: \(error)\n", stderr)
        exit(1)
    }
}

let args = CommandLine.arguments
if args.count >= 3 && args[1] == "ocr" {
    runOCR(imagePath: args[2])
} else if args.count >= 5 && args[1] == "render" {
    runRender(imagePath: args[2], overlaysPath: args[3], outPath: args[4])
} else {
    fputs("Usage:\n  helio-vision ocr <image.png>\n  helio-vision render <image.png> <overlays.json> <out.png>\n", stderr)
    exit(2)
}
