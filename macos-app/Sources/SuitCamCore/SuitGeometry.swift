import CoreGraphics
import Foundation

/// All coordinates are in CoreImage / Vision bottom-left pixel space.
public struct TrackedSubject: Sendable {
    public var leftShoulder: CGPoint
    public var rightShoulder: CGPoint
    public var neckPoint: CGPoint?
    public var hipCenter: CGPoint?
    public var chinPoint: CGPoint?
    public var jawContour: [CGPoint]
    public var faceCenter: CGPoint
    public var handPoints: [CGPoint]

    public init(
        leftShoulder: CGPoint,
        rightShoulder: CGPoint,
        neckPoint: CGPoint? = nil,
        hipCenter: CGPoint? = nil,
        chinPoint: CGPoint? = nil,
        jawContour: [CGPoint] = [],
        faceCenter: CGPoint = .zero,
        handPoints: [CGPoint] = []
    ) {
        self.leftShoulder = leftShoulder
        self.rightShoulder = rightShoulder
        self.neckPoint = neckPoint
        self.hipCenter = hipCenter
        self.chinPoint = chinPoint
        self.jawContour = jawContour
        self.faceCenter = faceCenter
        self.handPoints = handPoints
    }
}

public struct SuitTransformResult: Sendable {
    public var affineTransform: CGAffineTransform
    public var collarTopY: CGFloat
    public var neckCenter: CGPoint
    public var shoulderWidth: CGFloat

    public init(
        affineTransform: CGAffineTransform,
        collarTopY: CGFloat,
        neckCenter: CGPoint,
        shoulderWidth: CGFloat
    ) {
        self.affineTransform = affineTransform
        self.collarTopY = collarTopY
        self.neckCenter = neckCenter
        self.shoulderWidth = shoulderWidth
    }
}

public enum SuitGeometry {
    /// Solve a 3-point affine transform mapping `srcPoints` (in suit image space) to `dstPoints` (frame space).
    public static func solveAffine(
        src: (CGPoint, CGPoint, CGPoint),
        dst: (CGPoint, CGPoint, CGPoint)
    ) -> CGAffineTransform {
        // Solve: [x' y' 1] = [x y 1] * [a b 0; c d 0; tx ty 1]
        let (s0, s1, s2) = src
        let (d0, d1, d2) = dst

        let det = s0.x * (s1.y - s2.y) - s0.y * (s1.x - s2.x) + (s1.x * s2.y - s2.x * s1.y)
        guard abs(det) > 1e-6 else { return .identity }

        let invDet = 1.0 / det

        // Inverse of 3x3 source matrix
        let m00 = (s1.y - s2.y) * invDet
        let m01 = (s2.y - s0.y) * invDet
        let m02 = (s0.y - s1.y) * invDet

        let m10 = (s2.x - s1.x) * invDet
        let m11 = (s0.x - s2.x) * invDet
        let m12 = (s1.x - s0.x) * invDet

        let m20 = (s1.x * s2.y - s2.x * s1.y) * invDet
        let m21 = (s2.x * s0.y - s0.x * s2.y) * invDet
        let m22 = (s0.x * s1.y - s1.x * s0.y) * invDet

        let a = m00 * d0.x + m01 * d1.x + m02 * d2.x
        let c = m10 * d0.x + m11 * d1.x + m12 * d2.x
        let tx = m20 * d0.x + m21 * d1.x + m22 * d2.x

        let b = m00 * d0.y + m01 * d1.y + m02 * d2.y
        let d = m10 * d0.y + m11 * d1.y + m12 * d2.y
        let ty = m20 * d0.y + m21 * d1.y + m22 * d2.y

        return CGAffineTransform(a: a, b: b, c: c, d: d, tx: tx, ty: ty)
    }

    /// Compute 3-point affine placement in CoreImage bottom-left coordinate space.
    public static func computePlacement(
        suitSize: CGSize,
        subject: TrackedSubject,
        collarOffset: CGFloat = 0.0,
        widthScale: CGFloat = 1.0
    ) -> SuitTransformResult {
        var l = subject.leftShoulder
        var r = subject.rightShoulder
        if l.x > r.x {
            swap(&l, &r)
        }

        let svx = r.x - l.x
        let svy = r.y - l.y
        let shoulderDist = max(20.0, hypot(svx, svy))

        let midX = (l.x + r.x) * 0.5
        let midY = (l.y + r.y) * 0.5

        // Downward unit normal in bottom-left coordinates (negative y goes down)
        var downX = svy / shoulderDist
        var downY = -svx / shoulderDist
        if downY > 0 {
            downX = -downX
            downY = -downY
        }

        // Collar top sits above shoulder midpoint (higher Y in bottom-left space)
        let collarLift = shoulderDist * (0.24 - collarOffset)
        let collarX = midX - downX * collarLift
        var collarY = midY - downY * collarLift

        if let chin = subject.chinPoint {
            // In bottom-left coordinates, collar top must stay BELOW chin.y
            let maxCollarY = chin.y - shoulderDist * 0.06
            if collarY > maxCollarY {
                collarY = maxCollarY
            }
        }

        let torsoLen: CGFloat
        if let hip = subject.hipCenter {
            torsoLen = max(shoulderDist * 1.15, hypot(hip.x - midX, hip.y - midY) * 0.85)
        } else {
            torsoLen = shoulderDist * 1.35
        }

        let chestPt = CGPoint(
            x: collarX + downX * torsoLen,
            y: collarY + downY * torsoLen
        )

        let halfPad = 0.34 * widthScale
        let dstLeft = CGPoint(
            x: collarX - svx * (0.5 + halfPad),
            y: collarY - svy * (0.5 + halfPad) + downY * shoulderDist * 0.14
        )
        let dstRight = CGPoint(
            x: collarX + svx * (0.5 + halfPad),
            y: collarY + svy * (0.5 + halfPad) + downY * shoulderDist * 0.14
        )

        // Suit CIImage is also bottom-left origin: top of suit is y = suitSize.height
        let sw = suitSize.width
        let sh = suitSize.height
        let srcLeft = CGPoint(x: sw * 0.085, y: sh * (1.0 - 0.225))
        let srcRight = CGPoint(x: sw * 0.915, y: sh * (1.0 - 0.225))
        let srcChest = CGPoint(x: sw * 0.500, y: sh * (1.0 - 0.960))

        let transform = solveAffine(
            src: (srcLeft, srcRight, srcChest),
            dst: (dstLeft, dstRight, chestPt)
        )

        return SuitTransformResult(
            affineTransform: transform,
            collarTopY: collarY,
            neckCenter: CGPoint(x: collarX, y: collarY),
            shoulderWidth: shoulderDist
        )
    }
}
