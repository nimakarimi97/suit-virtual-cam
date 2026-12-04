import AppKit
import CoreGraphics
import CoreImage
import Foundation

public struct RGBColor: Sendable, Hashable {
    public let r: Double
    public let g: Double
    public let b: Double

    public init(r: Double, g: Double, b: Double) {
        self.r = r / 255.0
        self.g = g / 255.0
        self.b = b / 255.0
    }

    public var cgColor: CGColor {
        CGColor(red: r, green: g, blue: b, alpha: 1.0)
    }

    public func scaled(_ factor: Double) -> CGColor {
        CGColor(
            red: min(1.0, max(0.0, r * factor)),
            green: min(1.0, max(0.0, g * factor)),
            blue: min(1.0, max(0.0, b * factor)),
            alpha: 1.0
        )
    }
}

public enum SuitJacketStyle: String, CaseIterable, Identifiable, Sendable {
    case navy = "Classic Navy"
    case charcoal = "Charcoal Gray"
    case jetBlack = "Jet Black"
    case midnightBlue = "Midnight Blue"
    case slateGray = "Slate Gray"
    case espresso = "Espresso Brown"
    case forestGreen = "Forest Green"
    case burgundy = "Deep Burgundy"
    case camel = "Camel Tan"
    case ivory = "Ivory Linen"

    public var id: String { rawValue }

    public var baseColor: RGBColor {
        switch self {
        case .navy: return RGBColor(r: 22, g: 34, b: 62)
        case .charcoal: return RGBColor(r: 42, g: 45, b: 52)
        case .jetBlack: return RGBColor(r: 20, g: 21, b: 25)
        case .midnightBlue: return RGBColor(r: 18, g: 26, b: 48)
        case .slateGray: return RGBColor(r: 76, g: 84, b: 96)
        case .espresso: return RGBColor(r: 58, g: 40, b: 32)
        case .forestGreen: return RGBColor(r: 24, g: 52, b: 40)
        case .burgundy: return RGBColor(r: 78, g: 24, b: 36)
        case .camel: return RGBColor(r: 158, g: 126, b: 92)
        case .ivory: return RGBColor(r: 226, g: 222, b: 212)
        }
    }

    public var lapelColor: CGColor {
        switch self {
        case .ivory, .camel: return baseColor.scaled(0.92)
        default: return baseColor.scaled(1.28)
        }
    }

    public var edgeColor: CGColor {
        baseColor.scaled(0.72)
    }
}

public enum ShirtStyle: String, CaseIterable, Identifiable, Sendable {
    case crispWhite = "Crisp White"
    case skyBlue = "Sky Blue"
    case palePink = "Pale Pink"
    case ivory = "Ivory Cream"
    case lavender = "Soft Lavender"
    case lightGray = "Silver Gray"
    case charcoal = "Charcoal"
    case black = "Jet Black"

    public var id: String { rawValue }

    public var baseColor: RGBColor {
        switch self {
        case .crispWhite: return RGBColor(r: 245, g: 247, b: 251)
        case .skyBlue: return RGBColor(r: 204, g: 226, b: 248)
        case .palePink: return RGBColor(r: 246, g: 222, b: 228)
        case .ivory: return RGBColor(r: 244, g: 238, b: 224)
        case .lavender: return RGBColor(r: 226, g: 218, b: 244)
        case .lightGray: return RGBColor(r: 212, g: 216, b: 222)
        case .charcoal: return RGBColor(r: 58, g: 62, b: 70)
        case .black: return RGBColor(r: 28, g: 30, b: 35)
        }
    }
}

public enum TieStyle: String, CaseIterable, Identifiable, Sendable {
    case burgundy = "Burgundy Silk"
    case navy = "Navy Silk"
    case royalBlue = "Royal Blue"
    case crimson = "Crimson Red"
    case emerald = "Emerald Green"
    case champagneGold = "Champagne Gold"
    case black = "Black Silk"
    case silver = "Silver Slate"
    case burntOrange = "Burnt Orange"
    case none = "Open Collar (No Tie)"

    public var id: String { rawValue }

    public var baseColor: RGBColor? {
        switch self {
        case .burgundy: return RGBColor(r: 146, g: 24, b: 44)
        case .navy: return RGBColor(r: 24, g: 44, b: 86)
        case .royalBlue: return RGBColor(r: 32, g: 78, b: 152)
        case .crimson: return RGBColor(r: 178, g: 28, b: 36)
        case .emerald: return RGBColor(r: 24, g: 98, b: 68)
        case .champagneGold: return RGBColor(r: 184, g: 152, b: 86)
        case .black: return RGBColor(r: 24, g: 25, b: 30)
        case .silver: return RGBColor(r: 136, g: 144, b: 156)
        case .burntOrange: return RGBColor(r: 176, g: 78, b: 32)
        case .none: return nil
        }
    }
}

public enum SuitTheme: String, CaseIterable, Identifiable, Sendable {
    case executiveNavy = "1. Executive Navy"
    case wallStreetCharcoal = "2. Wall Street Charcoal"
    case classicBlackTie = "3. Classic Black"
    case boardroomMidnight = "4. Boardroom Midnight"
    case modernMonochrome = "5. Modern Monochrome"
    case savileRowSlate = "6. Savile Row Slate"
    case siliconValleySmart = "7. Silicon Valley Smart"
    case warmEspresso = "8. Warm Espresso"
    case britishRacingGreen = "9. British Racing Green"
    case summerRiviera = "10. Summer Riviera"

    public var id: String { rawValue }

    public var config: (jacket: SuitJacketStyle, shirt: ShirtStyle, tie: TieStyle) {
        switch self {
        case .executiveNavy: return (.navy, .crispWhite, .burgundy)
        case .wallStreetCharcoal: return (.charcoal, .crispWhite, .royalBlue)
        case .classicBlackTie: return (.jetBlack, .crispWhite, .black)
        case .boardroomMidnight: return (.midnightBlue, .skyBlue, .silver)
        case .modernMonochrome: return (.jetBlack, .black, .silver)
        case .savileRowSlate: return (.slateGray, .crispWhite, .crimson)
        case .siliconValleySmart: return (.navy, .skyBlue, .none)
        case .warmEspresso: return (.espresso, .ivory, .burntOrange)
        case .britishRacingGreen: return (.forestGreen, .crispWhite, .champagneGold)
        case .summerRiviera: return (.camel, .crispWhite, .navy)
        }
    }
}

public struct WardrobeSelection: Sendable, Equatable {
    public var jacket: SuitJacketStyle
    public var shirt: ShirtStyle
    public var tie: TieStyle

    public init(jacket: SuitJacketStyle = .navy, shirt: ShirtStyle = .crispWhite, tie: TieStyle = .burgundy) {
        self.jacket = jacket
        self.shirt = shirt
        self.tie = tie
    }

    public init(theme: SuitTheme) {
        let cfg = theme.config
        self.jacket = cfg.jacket
        self.shirt = cfg.shirt
        self.tie = cfg.tie
    }
}

public enum SuitAssets {
    /// Generate a crisp, shaded suit, dress shirt, and tie CIImage natively using CoreGraphics.
    public static func makeSuitImage(
        wardrobe: WardrobeSelection,
        size: CGSize = CGSize(width: 1000, height: 860)
    ) -> CIImage? {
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

        ctx.translateBy(x: 0, y: CGFloat(h))
        ctx.scaleBy(x: 1, y: -1)

        let cx = CGFloat(w) * 0.5
        let neckY: CGFloat = 75
        let height = CGFloat(h)

        let shirtColor = wardrobe.shirt.baseColor.cgColor
        let shirtPlacket = wardrobe.shirt.baseColor.scaled(0.92)
        let collarEdge = wardrobe.shirt.baseColor.scaled(0.84)

        // 1. Dress shirt V-neck area
        fillPolygon(ctx, points: [
            CGPoint(x: cx - 145, y: neckY),
            CGPoint(x: cx + 145, y: neckY),
            CGPoint(x: cx + 180, y: height),
            CGPoint(x: cx - 180, y: height),
        ], color: shirtColor)

        // Shirt button placket
        ctx.setFillColor(shirtPlacket)
        ctx.fill(CGRect(x: cx - 12, y: neckY + 65, width: 24, height: height - (neckY + 65)))

        if wardrobe.tie == .none {
            // Open collar top button detail
            ctx.setFillColor(collarEdge)
            ctx.fillEllipse(in: CGRect(x: cx - 6, y: neckY + 125, width: 12, height: 12))
            ctx.fillEllipse(in: CGRect(x: cx - 6, y: neckY + 215, width: 12, height: 12))
        }

        // 2. Tie body & knot (if enabled)
        if let tieRGB = wardrobe.tie.baseColor {
            ctx.saveGState()
            ctx.setShadow(offset: CGSize(width: 0, height: 6), blur: 10, color: CGColor(gray: 0, alpha: 0.25))
            fillPolygon(ctx, points: [
                CGPoint(x: cx - 18, y: neckY + 72),
                CGPoint(x: cx + 18, y: neckY + 72),
                CGPoint(x: cx + 44, y: height - 30),
                CGPoint(x: cx, y: height),
                CGPoint(x: cx - 44, y: height - 30),
            ], color: tieRGB.cgColor)

            // Subtle silk highlight
            fillPolygon(ctx, points: [
                CGPoint(x: cx - 7, y: neckY + 84),
                CGPoint(x: cx + 9, y: neckY + 84),
                CGPoint(x: cx + 20, y: height - 48),
                CGPoint(x: cx - 10, y: height - 48),
            ], color: tieRGB.scaled(1.18))

            fillPolygon(ctx, points: [
                CGPoint(x: cx - 30, y: neckY + 22),
                CGPoint(x: cx + 30, y: neckY + 22),
                CGPoint(x: cx + 20, y: neckY + 74),
                CGPoint(x: cx - 20, y: neckY + 74),
            ], color: tieRGB.scaled(0.82))
            ctx.restoreGState()
        }

        // 3. Shirt collar flaps
        ctx.saveGState()
        ctx.setShadow(offset: CGSize(width: 0, height: 4), blur: 8, color: CGColor(gray: 0, alpha: 0.28))
        let collarSpread: CGFloat = wardrobe.tie == .none ? 32 : 20
        fillPolygon(ctx, points: [
            CGPoint(x: cx - 126, y: neckY - 6),
            CGPoint(x: cx - collarSpread, y: neckY + 24),
            CGPoint(x: cx - (collarSpread + 26), y: neckY + 102),
            CGPoint(x: cx - 132, y: neckY + 46),
        ], color: shirtColor)
        fillPolygon(ctx, points: [
            CGPoint(x: cx + 126, y: neckY - 6),
            CGPoint(x: cx + collarSpread, y: neckY + 24),
            CGPoint(x: cx + (collarSpread + 26), y: neckY + 102),
            CGPoint(x: cx + 132, y: neckY + 46),
        ], color: shirtColor)
        ctx.restoreGState()

        // 4. Jacket shoulders & torso (wider shoulder cap to seamlessly join dynamic sleeves)
        let jacketColor = wardrobe.jacket.baseColor.cgColor
        let lapelColor = wardrobe.jacket.lapelColor

        fillPolygon(ctx, points: [
            CGPoint(x: cx - 118, y: neckY + 6),
            CGPoint(x: cx - 275, y: neckY + 46),
            CGPoint(x: cx - 445, y: neckY + 120),
            CGPoint(x: cx - 498, y: neckY + 265),
            CGPoint(x: cx - 498, y: height),
            CGPoint(x: cx - 12, y: height),
            CGPoint(x: cx - 12, y: neckY + 365),
        ], color: jacketColor)
        fillPolygon(ctx, points: [
            CGPoint(x: cx + 118, y: neckY + 6),
            CGPoint(x: cx + 275, y: neckY + 46),
            CGPoint(x: cx + 445, y: neckY + 120),
            CGPoint(x: cx + 498, y: neckY + 265),
            CGPoint(x: cx + 498, y: height),
            CGPoint(x: cx + 12, y: height),
            CGPoint(x: cx + 12, y: neckY + 365),
        ], color: jacketColor)

        // Center overlap + button
        fillPolygon(ctx, points: [
            CGPoint(x: cx - 14, y: neckY + 365),
            CGPoint(x: cx + 14, y: neckY + 365),
            CGPoint(x: cx + 16, y: height),
            CGPoint(x: cx - 16, y: height),
        ], color: jacketColor)
        ctx.setFillColor(wardrobe.jacket.edgeColor)
        ctx.fillEllipse(in: CGRect(x: cx - 13, y: neckY + 420, width: 26, height: 26))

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

        // 6. Pocket square (harmonizes with shirt)
        fillPolygon(ctx, points: [
            CGPoint(x: cx + 195, y: neckY + 310),
            CGPoint(x: cx + 228, y: neckY + 282),
            CGPoint(x: cx + 258, y: neckY + 305),
            CGPoint(x: cx + 288, y: neckY + 286),
            CGPoint(x: cx + 305, y: neckY + 318),
        ], color: shirtColor)
        ctx.setFillColor(wardrobe.jacket.edgeColor)
        ctx.fill(CGRect(x: cx + 190, y: neckY + 312, width: 120, height: 14))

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
