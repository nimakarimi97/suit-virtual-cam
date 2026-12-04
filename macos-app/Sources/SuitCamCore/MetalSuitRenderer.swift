import CoreGraphics
import CoreImage
import CoreImage.CIFilterBuiltins
import CoreVideo
import Foundation
import Metal

public struct RenderSettings: Sendable {
    public var collarOffset: Double = 0.0
    public var widthScale: Double = 1.0
    public var enableFaceMesh: Bool = true
    public var enableHandOcclusion: Bool = true
    public var enableArmSleeves: Bool = true
    public var enableLightingMatch: Bool = true
    public var enableSuitOverlay: Bool = true

    public init() {}
}

/// Zero-copy Metal + CoreImage GPU compositor for suit, articulated arm sleeves, occlusion, and lighting match.
public final class MetalSuitRenderer: @unchecked Sendable {
    public let device: MTLDevice
    public let commandQueue: MTLCommandQueue
    public let ciContext: CIContext

    private let assetLock = NSLock()
    private var suitImage: CIImage
    private var wardrobe: WardrobeSelection

    public init?(initialTheme: SuitTheme = .executiveNavy) {
        let initialWardrobe = WardrobeSelection(theme: initialTheme)
        guard let dev = MTLCreateSystemDefaultDevice(),
              let queue = dev.makeCommandQueue(),
              let suit = SuitAssets.makeSuitImage(wardrobe: initialWardrobe)
        else {
            return nil
        }
        self.device = dev
        self.commandQueue = queue
        self.ciContext = CIContext(mtlDevice: dev, options: [
            .cacheIntermediates: false,
            .priorityRequestLow: false,
        ])
        self.wardrobe = initialWardrobe
        self.suitImage = suit
    }

    public func setWardrobe(_ newWardrobe: WardrobeSelection) {
        guard let img = SuitAssets.makeSuitImage(wardrobe: newWardrobe) else { return }
        assetLock.lock()
        wardrobe = newWardrobe
        suitImage = img
        assetLock.unlock()
    }

    public func setCustomSuitImage(_ image: CIImage) {
        assetLock.lock()
        suitImage = image
        assetLock.unlock()
    }

    /// Composite the suit, articulated sleeves, and tie onto `frameImage` on the Apple Silicon GPU.
    public func compose(
        frameImage: CIImage,
        tracking: TrackingOutput,
        settings: RenderSettings
    ) -> CIImage {
        guard settings.enableSuitOverlay, let subject = tracking.subject else {
            return frameImage
        }

        assetLock.lock()
        let currentSuit = suitImage
        let currentWardrobe = wardrobe
        assetLock.unlock()

        let extent = frameImage.extent
        let suitSize = currentSuit.extent.size
        let placement = SuitGeometry.computePlacement(
            suitSize: suitSize,
            subject: subject,
            collarOffset: settings.collarOffset,
            widthScale: settings.widthScale
        )

        var fullSuitLayer = currentSuit.transformed(by: placement.affineTransform)

        // Render articulated sleeves covering upper arms + forearms + shirt cuffs
        if settings.enableArmSleeves && !placement.arms.isEmpty,
           let sleevesCI = renderSleeves(
               extent: extent,
               arms: placement.arms,
               shoulderWidth: placement.shoulderWidth,
               widthScale: settings.widthScale,
               wardrobe: currentWardrobe
           )
        {
            fullSuitLayer = fullSuitLayer.composited(over: sleevesCI)
        }

        if settings.enableLightingMatch {
            fullSuitLayer = matchLighting(
                suit: fullSuitLayer,
                frame: frameImage,
                faceCenter: subject.faceCenter,
                radius: max(22, placement.shoulderWidth * 0.18)
            )
        }

        let suitOverFrame = fullSuitLayer.composited(over: frameImage)

        let occlusionMask = buildOcclusionMask(
            extent: extent,
            subject: subject,
            placement: placement,
            segmentationBuffer: tracking.segmentationMask,
            enableHandOcclusion: settings.enableHandOcclusion
        )

        let blendFilter = CIFilter.blendWithMask()
        blendFilter.inputImage = frameImage
        blendFilter.backgroundImage = suitOverFrame
        blendFilter.maskImage = occlusionMask

        return (blendFilter.outputImage ?? suitOverFrame).cropped(to: extent)
    }

    public func render(_ image: CIImage, to texture: MTLTexture, commandBuffer: MTLCommandBuffer) {
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bounds = CGRect(x: 0, y: 0, width: texture.width, height: texture.height)
        let scaled = fitImage(image, into: bounds)

        let destination = CIRenderDestination(
            width: texture.width,
            height: texture.height,
            pixelFormat: texture.pixelFormat,
            commandBuffer: commandBuffer
        ) {
            texture
        }
        destination.colorSpace = colorSpace
        destination.isFlipped = true

        _ = try? ciContext.startTask(toRender: scaled, from: bounds, to: destination, at: .zero)
    }

    private func renderSleeves(
        extent: CGRect,
        arms: [ArmChain],
        shoulderWidth: CGFloat,
        widthScale: CGFloat,
        wardrobe: WardrobeSelection
    ) -> CIImage? {
        let w = Int(extent.width)
        let h = Int(extent.height)
        guard w > 0, h > 0,
              let ctx = CGContext(
                  data: nil,
                  width: w,
                  height: h,
                  bitsPerComponent: 8,
                  bytesPerRow: w * 4,
                  space: CGColorSpaceCreateDeviceRGB(),
                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
              )
        else {
            return nil
        }

        let jacketColor = wardrobe.jacket.baseColor.cgColor
        let cuffColor = wardrobe.shirt.baseColor.cgColor
        let shR = shoulderWidth * 0.21 * widthScale
        let elR = shoulderWidth * 0.165 * widthScale
        let wrR = shoulderWidth * 0.125 * widthScale

        for arm in arms {
            // Upper arm (shoulder -> elbow)
            drawTaperedLimb(ctx, from: arm.shoulder, to: arm.elbow, r1: shR, r2: elR, color: jacketColor)

            // Forearm (elbow -> just before wrist) + crisp shirt cuff
            if let wrist = arm.wrist {
                let sleeveEnd = CGPoint(
                    x: arm.elbow.x + (wrist.x - arm.elbow.x) * 0.90,
                    y: arm.elbow.y + (wrist.y - arm.elbow.y) * 0.90
                )
                let cuffEnd = CGPoint(
                    x: arm.elbow.x + (wrist.x - arm.elbow.x) * 0.97,
                    y: arm.elbow.y + (wrist.y - arm.elbow.y) * 0.97
                )
                drawTaperedLimb(ctx, from: sleeveEnd, to: cuffEnd, r1: wrR * 0.94, r2: wrR * 0.90, color: cuffColor)
                drawTaperedLimb(ctx, from: arm.elbow, to: sleeveEnd, r1: elR, r2: wrR, color: jacketColor)
            }
        }

        guard let cg = ctx.makeImage() else { return nil }
        return CIImage(cgImage: cg)
    }

    private func drawTaperedLimb(
        _ ctx: CGContext,
        from p1: CGPoint,
        to p2: CGPoint,
        r1: CGFloat,
        r2: CGFloat,
        color: CGColor
    ) {
        let dx = p2.x - p1.x
        let dy = p2.y - p1.y
        let len = hypot(dx, dy)
        guard len > 2 else { return }
        let nx = -dy / len
        let ny = dx / len

        ctx.setFillColor(color)
        ctx.beginPath()
        ctx.move(to: CGPoint(x: p1.x + nx * r1, y: p1.y + ny * r1))
        ctx.addLine(to: CGPoint(x: p2.x + nx * r2, y: p2.y + ny * r2))
        ctx.addLine(to: CGPoint(x: p2.x - nx * r2, y: p2.y - ny * r2))
        ctx.addLine(to: CGPoint(x: p1.x - nx * r1, y: p1.y - ny * r1))
        ctx.closePath()
        ctx.fillPath()

        ctx.fillEllipse(in: CGRect(x: p1.x - r1, y: p1.y - r1, width: r1 * 2, height: r1 * 2))
        ctx.fillEllipse(in: CGRect(x: p2.x - r2, y: p2.y - r2, width: r2 * 2, height: r2 * 2))
    }

    private func fitImage(_ image: CIImage, into target: CGRect) -> CIImage {
        let src = image.extent
        guard src.width > 0, src.height > 0 else { return image }
        let scale = min(target.width / src.width, target.height / src.height)
        let tx = (target.width - src.width * scale) * 0.5 - src.minX * scale
        let ty = (target.height - src.height * scale) * 0.5 - src.minY * scale
        return image
            .transformed(by: CGAffineTransform(scaleX: scale, y: scale).translatedBy(x: tx / scale, y: ty / scale))
            .cropped(to: target)
    }

    private func matchLighting(
        suit: CIImage,
        frame: CIImage,
        faceCenter: CGPoint,
        radius: CGFloat
    ) -> CIImage {
        let sampleRect = CGRect(
            x: faceCenter.x - radius,
            y: faceCenter.y - radius,
            width: radius * 2,
            height: radius * 2
        ).intersection(frame.extent)

        guard !sampleRect.isEmpty else { return suit }

        let avgFilter = CIFilter.areaAverage()
        avgFilter.inputImage = frame
        avgFilter.extent = sampleRect
        guard let avgImg = avgFilter.outputImage else { return suit }

        var pixel = [UInt8](repeating: 0, count: 4)
        ciContext.render(
            avgImg,
            toBitmap: &pixel,
            rowBytes: 4,
            bounds: CGRect(x: 0, y: 0, width: 1, height: 1),
            format: .RGBA8,
            colorSpace: CGColorSpaceCreateDeviceRGB()
        )

        let r = Double(pixel[0]) / 255.0
        let g = Double(pixel[1]) / 255.0
        let b = Double(pixel[2]) / 255.0
        let luma = (0.299 * r + 0.587 * g + 0.114 * b)
        let gain = min(1.25, max(0.72, 0.75 + luma * 0.55))

        let avgChannel = max(0.01, (r + g + b) / 3.0)
        let rScale = CGFloat(min(1.10, max(0.90, r / avgChannel)) * gain)
        let gScale = CGFloat(min(1.10, max(0.90, g / avgChannel)) * gain)
        let bScale = CGFloat(min(1.10, max(0.90, b / avgChannel)) * gain)

        let matrix = CIFilter.colorMatrix()
        matrix.inputImage = suit
        matrix.rVector = CIVector(x: rScale, y: 0, z: 0, w: 0)
        matrix.gVector = CIVector(x: 0, y: gScale, z: 0, w: 0)
        matrix.bVector = CIVector(x: 0, y: 0, z: bScale, w: 0)
        matrix.aVector = CIVector(x: 0, y: 0, z: 0, w: 1)
        return matrix.outputImage ?? suit
    }

    private func buildOcclusionMask(
        extent: CGRect,
        subject: TrackedSubject,
        placement: SuitTransformResult,
        segmentationBuffer: CVPixelBuffer?,
        enableHandOcclusion: Bool
    ) -> CIImage {
        let w = Int(extent.width)
        let h = Int(extent.height)
        guard let ctx = CGContext(
            data: nil,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: w,
            space: CGColorSpaceCreateDeviceGray(),
            bitmapInfo: CGImageAlphaInfo.none.rawValue
        ) else {
            return CIImage(color: .black).cropped(to: extent)
        }

        ctx.setFillColor(gray: 0.0, alpha: 1.0)
        ctx.fill(CGRect(x: 0, y: 0, width: w, height: h))

        // 1. Head & jaw protection polygon
        ctx.setFillColor(gray: 1.0, alpha: 1.0)
        if subject.jawContour.count >= 5 {
            ctx.beginPath()
            ctx.move(to: CGPoint(x: 0, y: CGFloat(h)))
            ctx.addLine(to: CGPoint(x: CGFloat(w), y: CGFloat(h)))
            if let last = subject.jawContour.last {
                ctx.addLine(to: CGPoint(x: CGFloat(w), y: last.y))
            }
            for pt in subject.jawContour.reversed() {
                ctx.addLine(to: pt)
            }
            if let first = subject.jawContour.first {
                ctx.addLine(to: CGPoint(x: 0, y: first.y))
            }
            ctx.closePath()
            ctx.fillPath()
        } else {
            let cutY = max(0, placement.collarTopY - placement.shoulderWidth * 0.06)
            ctx.fill(CGRect(x: 0, y: cutY, width: CGFloat(w), height: CGFloat(h) - cutY))
        }

        // 2. Natural neck column ellipse
        let neckW = max(12.0, placement.shoulderWidth * 0.16)
        let neckH = max(12.0, placement.shoulderWidth * 0.17)
        let neckRect = CGRect(
            x: placement.neckCenter.x - neckW,
            y: placement.collarTopY - neckH * 0.25,
            width: neckW * 2.0,
            height: neckH * 2.0
        )
        ctx.fillEllipse(in: neckRect)

        // 3. Tight finger-only occlusion ONLY when hand is raised over torso (never big wrist holes!)
        if enableHandOcclusion {
            let handR = max(14.0, placement.shoulderWidth * 0.115)
            for hand in placement.raisedHandCenters {
                let r = CGRect(x: hand.x - handR, y: hand.y - handR, width: handR * 2, height: handR * 2)
                ctx.fillEllipse(in: r)
            }
        }

        guard let maskCG = ctx.makeImage() else {
            return CIImage(color: .black).cropped(to: extent)
        }
        var maskCI = CIImage(cgImage: maskCG)

        if let segBuffer = segmentationBuffer {
            let segW = CGFloat(CVPixelBufferGetWidth(segBuffer))
            let segH = CGFloat(CVPixelBufferGetHeight(segBuffer))
            let segCI = CIImage(cvPixelBuffer: segBuffer)
                .transformed(by: CGAffineTransform(
                    scaleX: extent.width / max(1, segW),
                    y: extent.height / max(1, segH)
                ))
            let minFilter = CIFilter.minimumCompositing()
            minFilter.inputImage = maskCI
            minFilter.backgroundImage = segCI
            if let combined = minFilter.outputImage {
                maskCI = combined
            }
        }

        return maskCI
            .clampedToExtent()
            .applyingGaussianBlur(sigma: 4.0)
            .cropped(to: extent)
    }
}
