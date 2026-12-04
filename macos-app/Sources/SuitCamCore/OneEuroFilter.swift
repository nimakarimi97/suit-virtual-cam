import CoreGraphics
import Foundation

/// Adaptive low-pass filter that eliminates landmark jitter when still while keeping zero lag on fast movement.
public struct OneEuroFilter: Sendable {
    public var minCutoff: Double
    public var beta: Double
    public var dCutoff: Double

    private var xPrev: Double?
    private var dxPrev: Double = 0.0
    private var tPrev: Double?

    public init(minCutoff: Double = 1.4, beta: Double = 0.04, dCutoff: Double = 1.0) {
        self.minCutoff = minCutoff
        self.beta = beta
        self.dCutoff = dCutoff
    }

    private static func alpha(cutoff: Double, dt: Double) -> Double {
        let tau = 1.0 / (2.0 * .pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-4))
    }

    public mutating func filter(_ value: Double, timestamp: Double) -> Double {
        guard let prevX = xPrev, let prevT = tPrev else {
            xPrev = value
            tPrev = timestamp
            return value
        }

        let dt = max(timestamp - prevT, 1e-4)
        tPrev = timestamp

        let dx = (value - prevX) / dt
        let ad = Self.alpha(cutoff: dCutoff, dt: dt)
        let dxHat = ad * dx + (1.0 - ad) * dxPrev
        dxPrev = dxHat

        let cutoff = minCutoff + beta * abs(dxHat)
        let a = Self.alpha(cutoff: cutoff, dt: dt)
        let xHat = a * value + (1.0 - a) * prevX
        xPrev = xHat
        return xHat
    }

    public mutating func reset() {
        xPrev = nil
        dxPrev = 0.0
        tPrev = nil
    }
}

/// Pair of One-Euro filters for smoothing 2D points.
public struct Point2DFilter: Sendable {
    private var fx: OneEuroFilter
    private var fy: OneEuroFilter

    public init(minCutoff: Double = 1.4, beta: Double = 0.04) {
        self.fx = OneEuroFilter(minCutoff: minCutoff, beta: beta)
        self.fy = OneEuroFilter(minCutoff: minCutoff, beta: beta)
    }

    public mutating func filter(_ point: CGPoint, timestamp: Double) -> CGPoint {
        CGPoint(
            x: fx.filter(point.x, timestamp: timestamp),
            y: fy.filter(point.y, timestamp: timestamp)
        )
    }

    public mutating func reset() {
        fx.reset()
        fy.reset()
    }
}
