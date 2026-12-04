import CoreGraphics
import CoreImage
import Foundation
import Metal
import SuitCamCore

func check(_ condition: Bool, _ message: String) {
    if !condition {
        fputs("FAIL: \(message)\n", stderr)
        exit(1)
    }
}

// 1. OneEuroFilter smoothing
var filter = OneEuroFilter(minCutoff: 1.0, beta: 0.01)
var last = 0.0
for i in 0..<25 {
    let noisy = 100.0 + (i % 2 == 0 ? 5.0 : -5.0)
    last = filter.filter(noisy, timestamp: Double(i) / 30.0)
}
check(abs(last - 100.0) < 3.5, "OneEuroFilter did not smooth oscillation")

// 2. Affine solver accuracy
let s0 = CGPoint(x: 0, y: 0)
let s1 = CGPoint(x: 100, y: 0)
let s2 = CGPoint(x: 50, y: 100)
let d0 = CGPoint(x: 200, y: 100)
let d1 = CGPoint(x: 400, y: 120)
let d2 = CGPoint(x: 300, y: 320)

let t = SuitGeometry.solveAffine(src: (s0, s1, s2), dst: (d0, d1, d2))
check(hypot(s0.applying(t).x - d0.x, s0.applying(t).y - d0.y) < 1e-3, "Affine point 0 mismatch")
check(hypot(s1.applying(t).x - d1.x, s1.applying(t).y - d1.y) < 1e-3, "Affine point 1 mismatch")
check(hypot(s2.applying(t).x - d2.x, s2.applying(t).y - d2.y) < 1e-3, "Affine point 2 mismatch")

// 3. Chin protection + articulated arm sleeves + resting vs raised hand behavior
let subject = TrackedSubject(
    leftShoulder: CGPoint(x: 420, y: 300),
    rightShoulder: CGPoint(x: 860, y: 300),
    leftElbow: CGPoint(x: 360, y: 150),
    rightElbow: CGPoint(x: 920, y: 150),
    leftWrist: CGPoint(x: 410, y: 40),    // Resting low (should NOT cut hole)
    rightWrist: CGPoint(x: 720, y: 260),  // Raised over chest (tight finger occlusion)
    chinPoint: CGPoint(x: 640, y: 360),
    jawContour: [
        CGPoint(x: 560, y: 420),
        CGPoint(x: 600, y: 375),
        CGPoint(x: 640, y: 360),
        CGPoint(x: 680, y: 375),
        CGPoint(x: 720, y: 420),
    ],
    faceCenter: CGPoint(x: 640, y: 430)
)
let placement = SuitGeometry.computePlacement(
    suitSize: CGSize(width: 1000, height: 860),
    subject: subject
)
check(placement.collarTopY < 360.0, "Collar overlapped chin")
check(placement.shoulderWidth > 400.0, "Unexpected shoulder width")
check(placement.arms.count == 2, "Expected 2 articulated arms")
check(placement.raisedHandCenters.count == 1, "Expected only 1 raised hand center (resting hand should not punch hole)")

// 4. All 10 preset themes + custom wardrobe combinations
check(SuitTheme.allCases.count == 10, "Expected 10 suit themes")
for theme in SuitTheme.allCases {
    let img = SuitAssets.makeSuitImage(wardrobe: WardrobeSelection(theme: theme))
    check(img != nil, "Failed to render theme \(theme.rawValue)")
    check(img?.extent.width == 1000 && img?.extent.height == 860, "Unexpected preset dimensions")
}

// 5. Real Metal GPU compositing benchmark (1280x720 with articulated sleeves)
guard let renderer = MetalSuitRenderer(initialTheme: .executiveNavy) else {
    fputs("FAIL: Metal device unavailable\n", stderr)
    exit(1)
}
let texDesc = MTLTextureDescriptor.texture2DDescriptor(
    pixelFormat: .bgra8Unorm,
    width: 1280,
    height: 720,
    mipmapped: false
)
texDesc.usage = [.renderTarget, .shaderWrite, .shaderRead]
guard let texture = renderer.device.makeTexture(descriptor: texDesc) else {
    fputs("FAIL: Could not allocate Metal texture\n", stderr)
    exit(1)
}

let dummyFrame = CIImage(color: CIColor(red: 0.45, green: 0.40, blue: 0.36))
    .cropped(to: CGRect(x: 0, y: 0, width: 1280, height: 720))
let tracking = TrackingOutput(subject: subject, segmentationMask: nil, inferenceMs: 0)
let settings = RenderSettings()

if let cb = renderer.commandQueue.makeCommandBuffer() {
    let out = renderer.compose(frameImage: dummyFrame, tracking: tracking, settings: settings)
    renderer.render(out, to: texture, commandBuffer: cb)
    cb.commit()
    cb.waitUntilCompleted()
}

let iterations = 30
let start = CFAbsoluteTimeGetCurrent()
for _ in 0..<iterations {
    guard let cb = renderer.commandQueue.makeCommandBuffer() else { break }
    let out = renderer.compose(frameImage: dummyFrame, tracking: tracking, settings: settings)
    renderer.render(out, to: texture, commandBuffer: cb)
    cb.commit()
    cb.waitUntilCompleted()
}
let avgMs = ((CFAbsoluteTimeGetCurrent() - start) / Double(iterations)) * 1000.0

print(String(format: "ALL SWIFT CHECKS PASSED (10 themes + sleeves) | Metal GPU 720p avg frame time: %.2f ms (%.1f max FPS)", avgMs, 1000.0 / avgMs))
