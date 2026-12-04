import AppKit
import Foundation

guard CommandLine.arguments.count == 2 else {
    fputs("Usage: generate_app_icon.swift output.png\n", stderr)
    exit(1)
}

let size = 1024
guard let bitmap = NSBitmapImageRep(
    bitmapDataPlanes: nil,
    pixelsWide: size,
    pixelsHigh: size,
    bitsPerSample: 8,
    samplesPerPixel: 4,
    hasAlpha: true,
    isPlanar: false,
    colorSpaceName: .deviceRGB,
    bytesPerRow: 0,
    bitsPerPixel: 0
), let graphics = NSGraphicsContext(bitmapImageRep: bitmap) else {
    fputs("Unable to create app icon canvas\n", stderr)
    exit(1)
}

NSGraphicsContext.saveGraphicsState()
NSGraphicsContext.current = graphics
graphics.imageInterpolation = .high

let canvas = CGRect(x: 0, y: 0, width: size, height: size)
let background = NSBezierPath(roundedRect: canvas.insetBy(dx: 30, dy: 30), xRadius: 220, yRadius: 220)
NSGradient(colors: [
    NSColor(calibratedRed: 0.08, green: 0.16, blue: 0.30, alpha: 1),
    NSColor(calibratedRed: 0.025, green: 0.055, blue: 0.13, alpha: 1),
])?.draw(in: background, angle: -45)

let glow = NSBezierPath(ovalIn: CGRect(x: 190, y: 175, width: 644, height: 644))
NSColor(calibratedRed: 0.20, green: 0.48, blue: 0.75, alpha: 0.12).setFill()
glow.fill()

let jacket = NSBezierPath()
jacket.move(to: NSPoint(x: 230, y: 250))
jacket.curve(to: NSPoint(x: 405, y: 750), controlPoint1: NSPoint(x: 220, y: 520), controlPoint2: NSPoint(x: 282, y: 695))
jacket.curve(to: NSPoint(x: 512, y: 826), controlPoint1: NSPoint(x: 420, y: 804), controlPoint2: NSPoint(x: 470, y: 826))
jacket.curve(to: NSPoint(x: 619, y: 750), controlPoint1: NSPoint(x: 554, y: 826), controlPoint2: NSPoint(x: 604, y: 804))
jacket.curve(to: NSPoint(x: 794, y: 250), controlPoint1: NSPoint(x: 738, y: 695), controlPoint2: NSPoint(x: 804, y: 520))
jacket.curve(to: NSPoint(x: 640, y: 168), controlPoint1: NSPoint(x: 770, y: 218), controlPoint2: NSPoint(x: 700, y: 175))
jacket.line(to: NSPoint(x: 384, y: 168))
jacket.curve(to: NSPoint(x: 230, y: 250), controlPoint1: NSPoint(x: 324, y: 175), controlPoint2: NSPoint(x: 254, y: 218))
jacket.close()
NSColor(calibratedRed: 0.055, green: 0.10, blue: 0.20, alpha: 1).setFill()
jacket.fill()

let shirt = NSBezierPath()
shirt.move(to: NSPoint(x: 390, y: 744))
shirt.line(to: NSPoint(x: 512, y: 652))
shirt.line(to: NSPoint(x: 634, y: 744))
shirt.line(to: NSPoint(x: 686, y: 235))
shirt.line(to: NSPoint(x: 338, y: 235))
shirt.close()
NSColor(calibratedRed: 0.91, green: 0.94, blue: 0.98, alpha: 1).setFill()
shirt.fill()

let leftLapel = NSBezierPath()
leftLapel.move(to: NSPoint(x: 390, y: 744))
leftLapel.line(to: NSPoint(x: 472, y: 649))
leftLapel.line(to: NSPoint(x: 493, y: 502))
leftLapel.line(to: NSPoint(x: 390, y: 338))
leftLapel.line(to: NSPoint(x: 338, y: 235))
leftLapel.close()
NSColor(calibratedRed: 0.11, green: 0.19, blue: 0.34, alpha: 1).setFill()
leftLapel.fill()

let rightLapel = NSBezierPath()
rightLapel.move(to: NSPoint(x: 634, y: 744))
rightLapel.line(to: NSPoint(x: 552, y: 649))
rightLapel.line(to: NSPoint(x: 531, y: 502))
rightLapel.line(to: NSPoint(x: 634, y: 338))
rightLapel.line(to: NSPoint(x: 686, y: 235))
rightLapel.close()
NSColor(calibratedRed: 0.11, green: 0.19, blue: 0.34, alpha: 1).setFill()
rightLapel.fill()

let tie = NSBezierPath()
tie.move(to: NSPoint(x: 475, y: 647))
tie.line(to: NSPoint(x: 549, y: 647))
tie.line(to: NSPoint(x: 574, y: 575))
tie.line(to: NSPoint(x: 536, y: 280))
tie.line(to: NSPoint(x: 488, y: 280))
tie.line(to: NSPoint(x: 450, y: 575))
tie.close()
NSColor(calibratedRed: 0.66, green: 0.14, blue: 0.24, alpha: 1).setFill()
tie.fill()

let tieKnot = NSBezierPath()
tieKnot.move(to: NSPoint(x: 463, y: 637))
tieKnot.line(to: NSPoint(x: 512, y: 680))
tieKnot.line(to: NSPoint(x: 561, y: 637))
tieKnot.line(to: NSPoint(x: 545, y: 594))
tieKnot.line(to: NSPoint(x: 479, y: 594))
tieKnot.close()
NSColor(calibratedRed: 0.78, green: 0.20, blue: 0.30, alpha: 1).setFill()
tieKnot.fill()

let recordDot = NSBezierPath(ovalIn: CGRect(x: 730, y: 730, width: 72, height: 72))
NSColor(calibratedRed: 0.28, green: 0.82, blue: 0.91, alpha: 1).setFill()
recordDot.fill()

NSGraphicsContext.restoreGraphicsState()

guard let png = bitmap.representation(using: .png, properties: [:]) else {
    fputs("Unable to encode app icon\n", stderr)
    exit(1)
}

do {
    try png.write(to: URL(fileURLWithPath: CommandLine.arguments[1]))
} catch {
    fputs("Unable to write app icon: \(error)\n", stderr)
    exit(1)
}
