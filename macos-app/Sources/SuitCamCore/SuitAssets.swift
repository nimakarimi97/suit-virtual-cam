import AppKit
import CoreGraphics
import CoreImage
import Foundation

public enum SuitPreset: String, CaseIterable, Identifiable, Sendable {
    case navy = "Navy & Burgundy Tie"
    case charcoal = "Charcoal & Blue Tie"

    public var id: String { rawValue }
}

public enum SuitAssets {
    /// Generate a crisp, shaded suit & tie CIImage natively using CoreGraphics.
    public static func makePresetImage(_ preset: SuitPreset, size: CGSize = CGSize(width: 1000, height: 860)) -> CIImage? {
        let w = Int(size.width)
        let h = Int(size.height)
        guard let ctx = CGContext(
            data: nil,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: w * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else {
            return nil
        }

        // Draw in top-down coordinates, then flip into CoreGraphics context
        ctx.translateBy(x: 0, y: CGFloat(h))
        ctx.scaleBy(x: 1, y: -1)

        let cx = CGFloat(w) * 0.5
        let neckY: CGFloat = 75
        let height = CGFloat(h)

        let jacketColor: CGColor
        let lapelColor: CGColor
        let tieColor: CGColor
        let knotColor: CGColor

        switch preset {
        case .navy:
            jacketColor = CGColor(red: 22 / 255, green: 33 / 255, blue: 58 / 255, alpha: 1)
            lapelColor = CGColor(red: 32 / 255, green: 46 / 255, blue: 78 / 255, alpha: 1)
            tieColor = CGColor(red: 148 / 255, green: 24 / 255, blue: 44 / 255, alpha: 1)
            knotColor = CGColor(red: 118 / 255, green: 18 / 255, blue: 34 / 255, alpha: 1)
        case .charcoal:
            jacketColor = CGColor(red: 38 / 255, green: 40 / 255, blue: 46 / 255, alpha: 1)
            lapelColor = CGColor(red: 52 / 255, green: 55 / 255, blue: 62 / 255, alpha: 1)
            tieColor = CGColor(red: 28 / 255, green: 66 / 255, blue: 122 / 255, alpha: 1)
            knotColor = CGColor(red: 20 / 255, green: 48 / 255, blue: 92 / 255, alpha: 1)
        }

        // 1. Dress shirt
        fillPolygon(ctx, points: [
            CGPoint(x: cx - 140, y: neckY),
            CGPoint(x: cx + 140, y: neckY),
            CGPoint(x: cx + 175, y: height),
            CGPoint(x: cx - 175, y: height),
        ], color: CGColor(red: 244 / 255, green: 246 / 255, blue: 250 / 255, alpha: 1))

        // 2. Tie body & knot with subtle shadow
        ctx.saveGState()
        ctx.setShadow(offset: CGSize(width: 0, height: 6), blur: 10, color: CGColor(gray: 0, alpha: 0.25))
        fillPolygon(ctx, points: [
            CGPoint(x: cx - 18, y: neckY + 72),
            CGPoint(x: cx + 18, y: neckY + 72),
            CGPoint(x: cx + 44, y: height - 30),
            CGPoint(x: cx, y: height),
            CGPoint(x: cx - 44, y: height - 30),
        ], color: tieColor)
        fillPolygon(ctx, points: [
            CGPoint(x: cx - 30, y: neckY + 22),
            CGPoint(x: cx + 30, y: neckY + 22),
            CGPoint(x: cx + 20, y: neckY + 74),
            CGPoint(x: cx - 20, y: neckY + 74),
        ], color: knotColor)
        ctx.restoreGState()

        // 3. Shirt collar flaps
        ctx.saveGState()
        ctx.setShadow(offset: CGSize(width: 0, height: 4), blur: 8, color: CGColor(gray: 0, alpha: 0.28))
        let white = CGColor(red: 1, green: 1, blue: 1, alpha: 1)
        fillPolygon(ctx, points: [
            CGPoint(x: cx - 126, y: neckY - 6),
            CGPoint(x: cx - 20, y: neckY + 24),
            CGPoint(x: cx - 44, y: neckY + 100),
            CGPoint(x: cx - 132, y: neckY + 44),
        ], color: white)
        fillPolygon(ctx, points: [
            CGPoint(x: cx + 126, y: neckY - 6),
            CGPoint(x: cx + 20, y: neckY + 24),
            CGPoint(x: cx + 44, y: neckY + 100),
            CGPoint(x: cx + 132, y: neckY + 44),
        ], color: white)
        ctx.restoreGState()

        // 4. Jacket halves
        fillPolygon(ctx, points: [
            CGPoint(x: cx - 118, y: neckY + 6),
            CGPoint(x: cx - 260, y: neckY + 48),
            CGPoint(x: cx - 415, y: neckY + 122),
            CGPoint(x: cx - 485, y: neckY + 260),
            CGPoint(x: cx - 495, y: height),
            CGPoint(x: cx - 12, y: height),
            CGPoint(x: cx - 12, y: neckY + 365),
        ], color: jacketColor)
        fillPolygon(ctx, points: [
            CGPoint(x: cx + 118, y: neckY + 6),
            CGPoint(x: cx + 260, y: neckY + 48),
            CGPoint(x: cx + 415, y: neckY + 122),
            CGPoint(x: cx + 485, y: neckY + 260),
            CGPoint(x: cx + 495, y: height),
            CGPoint(x: cx + 12, y: height),
            CGPoint(x: cx + 12, y: neckY + 365),
        ], color: jacketColor)

        // Center overlap
        fillPolygon(ctx, points: [
            CGPoint(x: cx - 14, y: neckY + 365),
            CGPoint(x: cx + 14, y: neckY + 365),
            CGPoint(x: cx + 16, y: height),
            CGPoint(x: cx - 16, y: height),
        ], color: jacketColor)

        // 5. Lapels
        fillPolygon(ctx, points: [
            CGPoint(x: cx - 118, y: neckY + 6),
            CGPoint(x: cx - 196, y: neckY + 150),
            CGPoint(x: cx - 162, y: neckY + 162),
            CGPoint(x: cx - 192, y: neckY + 185),
            CGPoint(x: cx - 14, y: neckY + 365),
            CGPoint(x: cx - 68, y: neckY + 145),
        ], color: lapelColor)
        fillPolygon(ctx, points: [
            CGPoint(x: cx + 118, y: neckY + 6),
            CGPoint(x: cx + 196, y: neckY + 150),
            CGPoint(x: cx + 162, y: neckY + 162),
            CGPoint(x: cx + 192, y: neckY + 185),
            CGPoint(x: cx + 14, y: neckY + 365),
            CGPoint(x: cx + 68, y: neckY + 145),
        ], color: lapelColor)

        // 6. Pocket square
        fillPolygon(ctx, points: [
            CGPoint(x: cx + 195, y: neckY + 310),
            CGPoint(x: cx + 228, y: neckY + 282),
            CGPoint(x: cx + 258, y: neckY + 305),
            CGPoint(x: cx + 288, y: neckY + 286),
            CGPoint(x: cx + 305, y: neckY + 318),
        ], color: CGColor(red: 240 / 255, green: 242 / 255, blue: 248 / 255, alpha: 1))

        guard let cgImage = ctx.makeImage() else { return nil }
        return CIImage(cgImage: cgImage)
    }

    public static func loadCustomImage(url: URL) -> CIImage? {
        CIImage(contentsOf: url)
    }

    private static func fillPolygon(_ ctx: CGContext, points: [CGPoint], color: CGColor) {
        guard let first = points.first else { return }
        ctx.beginPath()
        ctx.move(to: first)
        for p in points.dropFirst() {
            ctx.addLine(to: p)
        }
        ctx.closePath()
        ctx.setFillColor(color)
        ctx.fillPath()
    }
}
