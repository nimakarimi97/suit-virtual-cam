import CoreGraphics
import Foundation

/// All coordinates are in CoreImage / Vision bottom-left pixel space.
public struct TrackedSubject: Sendable {
    public var leftShoulder: CGPoint
    public var rightShoulder: CGPoint
    public var leftElbow: CGPoint?
    public var rightElbow: CGPoint?
    public var leftWrist: CGPoint?
    public var rightWrist: CGPoint?
    public var neckPoint: CGPoint?
    public var hipCenter: CGPoint?
    public var chinPoint: CGPoint?
    public var jawContour: [CGPoint]
    public var faceCenter: CGPoint

    public init(
        leftShoulder: CGPoint,
        rightShoulder: CGPoint,
        leftElbow: CGPoint? = nil,
        rightElbow: CGPoint? = nil,
        leftWrist: CGPoint? = nil,
        rightWrist: CGPoint? = nil,
        neckPoint: CGPoint? = nil,
        hipCenter: CGPoint? = nil,
        chinPoint: CGPoint? = nil,
        jawContour: [CGPoint] = [],
        faceCenter: CGPoint = .zero
    ) {
        self.leftShoulder = leftShoulder
        self.rightShoulder = rightShoulder
        self.leftElbow = leftElbow
        self.rightElbow = rightElbow
        self.leftWrist = leftWrist
        self.rightWrist = rightWrist
        self.neckPoint = neckPoint
        self.hipCenter = hipCenter
        self.chinPoint = chinPoint
        self.jawContour = jawContour
        self.faceCenter = faceCenter
    }
}

public struct ArmChain: Sendable {
    public var shoulder: CGPoint
    public var elbow: CGPoint
    public var wrist: CGPoint?
}

public struct SuitTransformResult: Sendable {
    public var affineTransform: CGAffineTransform
    public var collarTopY: CGFloat
    public var neckCenter: CGPoint
    public var shoulderWidth: CGFloat
    public var arms: [ArmChain]
    public var raisedHandCenters: [CGPoint]

    public init(
        affineTransform: CGAffineTransform,
        collarTopY: CGFloat,
        neckCenter: CGPoint,
        shoulderWidth: CGFloat,
        arms: [ArmChain] = [],
        raisedHandCenters: [CGPoint] = []
    ) {
        self.affineTransform = affineTransform
        self.collarTopY = collarTopY
        self.neckCenter = neckCenter
        self.shoulderWidth = shoulderWidth
        self.arms = arms
        self.raisedHandCenters = raisedHandCenters
    }
}

public enum SuitGeometry {
    /// Solve a 3-point affine transform mapping `srcPoints` (in suit image space) to `dstPoints` (frame space).
    public static func solveAffine(
        src: (CGPoint, CGPoint, CGPoint),
        dst: (CGPoint, CGPoint, CGPoint)
    ) -> CGAffineTransform {
        let (s0, s1, s2) = src
        let (d0, d1, d2) = dst

        let det = s0.x * (s1.y - s2.y) - s0.y * (s1.x - s2.x) + (s1.x * s2.y - s2.x * s1.y)
        guard abs(det) > 1e-6 else { return .identity }

        let invDet = 1.0 / det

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

    /// Compute 3-point affine torso mapping, articulated arm chains, and tight raised-hand centers.
    public static func computePlacement(
        suitSize: CGSize,
        subject: TrackedSubject,
        collarOffset: CGFloat = 0.0,
        widthScale: CGFloat = 1.0
    ) -> SuitTransformResult {
        var l = subject.leftShoulder
        var r = subject.rightShoulder
        var lElbow = subject.leftElbow
        var rElbow = subject.rightElbow
        var lWrist = subject.leftWrist
        var rWrist = subject.rightWrist

        if l.x > r.x {
            swap(&l, &r)
            swap(&lElbow, &rElbow)
            swap(&lWrist, &rWrist)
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

        let collarLift = shoulderDist * (0.24 - collarOffset)
        let collarX = midX - downX * collarLift
        var collarY = midY - downY * collarLift

        if let chin = subject.chinPoint {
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

        let halfPad = 0.36 * widthScale
        let dstLeft = CGPoint(
            x: collarX - svx * (0.5 + halfPad),
            y: collarY - svy * (0.5 + halfPad) + downY * shoulderDist * 0.14
        )
        let dstRight = CGPoint(
            x: collarX + svx * (0.5 + halfPad),
            y: collarY + svy * (0.5 + halfPad) + downY * shoulderDist * 0.14
        )

        let sw = suitSize.width
        let sh = suitSize.height
        let srcLeft = CGPoint(x: sw * 0.075, y: sh * (1.0 - 0.225))
        let srcRight = CGPoint(x: sw * 0.925, y: sh * (1.0 - 0.225))
        let srcChest = CGPoint(x: sw * 0.500, y: sh * (1.0 - 0.960))

        let transform = solveAffine(
            src: (srcLeft, srcRight, srcChest),
            dst: (dstLeft, dstRight, chestPt)
        )

        // Build articulated arm chains starting slightly outward on the shoulder seam
        var arms: [ArmChain] = []
        let lAnchor = CGPoint(x: l.x - svx * 0.08 * widthScale, y: l.y - svy * 0.08 * widthScale)
        let rAnchor = CGPoint(x: r.x + svx * 0.08 * widthScale, y: r.y + svy * 0.08 * widthScale)

        if let le = lElbow {
            arms.append(ArmChain(shoulder: lAnchor, elbow: le, wrist: lWrist))
        }
        if let re = rElbow {
            arms.append(ArmChain(shoulder: rAnchor, elbow: re, wrist: rWrist))
        }

        // Only treat a hand as "raised in front of suit" if wrist is above elbow or inside chest zone
        var raisedHands: [CGPoint] = []
        let chestLeftX = l.x - shoulderDist * 0.12
        let chestRightX = r.x + shoulderDist * 0.12

        for (elbowOpt, wristOpt) in [(lElbow, lWrist), (rElbow, rWrist)] {
            guard let wrist = wristOpt else { continue }
            let isInsideChestX = wrist.x >= chestLeftX && wrist.x <= chestRightX
            let isRaised = wrist.y > collarY - shoulderDist * 0.65 && (elbowOpt.map { wrist.y > $0.y + 10 } ?? isInsideChestX)
            if isRaised && isInsideChestX {
                if let elbow = elbowOpt {
                    // Project forward from wrist toward fingers so sleeve cuff stays covered
                    let dx = wrist.x - elbow.x
                    let dy = wrist.y - elbow.y
                    let len = max(1.0, hypot(dx, dy))
                    let fingerShift = min(shoulderDist * 0.16, len * 0.25)
                    raisedHands.append(CGPoint(
                        x: wrist.x + (dx / len) * fingerShift,
                        y: wrist.y + (dy / len) * fingerShift
                    ))
                } else {
                    raisedHands.append(wrist)
                }
            }
        }

        return SuitTransformResult(
            affineTransform: transform,
            collarTopY: collarY,
            neckCenter: CGPoint(x: collarX, y: collarY),
            shoulderWidth: shoulderDist,
            arms: arms,
            raisedHandCenters: raisedHands
        )
    }
}
