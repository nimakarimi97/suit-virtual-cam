import CoreImage
import CoreVideo
import Foundation
import Vision

private struct SendablePixelBuffer: @unchecked Sendable {
    let buffer: CVPixelBuffer
}

public struct TrackingOutput: @unchecked Sendable {
    public var subject: TrackedSubject?
    public var segmentationMask: CVPixelBuffer?
    public var inferenceMs: Double

    public init(subject: TrackedSubject? = nil, segmentationMask: CVPixelBuffer? = nil, inferenceMs: Double = 0) {
        self.subject = subject
        self.segmentationMask = segmentationMask
        self.inferenceMs = inferenceMs
    }
}

/// Runs Apple Neural Engine Vision requests (Body Pose + Face Landmarks + Person Segmentation)
/// asynchronously without ever stalling the 30-60fps video render path.
public final class VisionTracker: @unchecked Sendable {
    private let queue = DispatchQueue(label: "com.suitcam.vision", qos: .userInteractive)
    private let lock = NSLock()
    private var isProcessing = false

    private var latestOutput = TrackingOutput(subject: nil, segmentationMask: nil, inferenceMs: 0)
    private var lShoulderFilter = Point2DFilter(minCutoff: 1.4, beta: 0.05)
    private var rShoulderFilter = Point2DFilter(minCutoff: 1.4, beta: 0.05)
    private var lElbowFilter = Point2DFilter(minCutoff: 1.3, beta: 0.05)
    private var rElbowFilter = Point2DFilter(minCutoff: 1.3, beta: 0.05)
    private var lWristFilter = Point2DFilter(minCutoff: 1.5, beta: 0.06)
    private var rWristFilter = Point2DFilter(minCutoff: 1.5, beta: 0.06)
    private var hipFilter = Point2DFilter(minCutoff: 1.0, beta: 0.02)
    private var chinFilter = Point2DFilter(minCutoff: 1.8, beta: 0.06)

    private let segmentationRequest: VNGeneratePersonSegmentationRequest = {
        let req = VNGeneratePersonSegmentationRequest()
        req.qualityLevel = .balanced
        req.outputPixelFormat = kCVPixelFormatType_OneComponent8
        return req
    }()

    public init() {}

    public func currentOutput() -> TrackingOutput {
        lock.lock()
        defer { lock.unlock() }
        return latestOutput
    }

    public func submit(pixelBuffer: CVPixelBuffer, enableFaceLandmarks: Bool, enableSegmentation: Bool) {
        lock.lock()
        if isProcessing {
            lock.unlock()
            return
        }
        isProcessing = true
        lock.unlock()

        let width = CGFloat(CVPixelBufferGetWidth(pixelBuffer))
        let height = CGFloat(CVPixelBufferGetHeight(pixelBuffer))
        let boxedBuffer = SendablePixelBuffer(buffer: pixelBuffer)

        queue.async { [weak self] in
            guard let self else { return }
            let start = CFAbsoluteTimeGetCurrent()

            let poseReq = VNDetectHumanBodyPoseRequest()
            var requests: [VNRequest] = [poseReq]

            let faceReq = VNDetectFaceLandmarksRequest()
            if enableFaceLandmarks {
                requests.append(faceReq)
            }
            if enableSegmentation {
                requests.append(self.segmentationRequest)
            }

            let handler = VNImageRequestHandler(cvPixelBuffer: boxedBuffer.buffer, orientation: .up, options: [:])
            do {
                try handler.perform(requests)
            } catch {
                self.finishCycle(subject: nil, mask: nil, ms: 0)
                return
            }

            let now = CFAbsoluteTimeGetCurrent()
            let subject = self.extractSubject(
                poseObservation: poseReq.results?.first,
                faceObservation: faceReq.results?.first,
                width: width,
                height: height,
                timestamp: now
            )
            let maskBuffer = enableSegmentation ? self.segmentationRequest.results?.first?.pixelBuffer : nil
            let elapsedMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
            self.finishCycle(subject: subject, mask: maskBuffer, ms: elapsedMs)
        }
    }

    private func finishCycle(subject: TrackedSubject?, mask: CVPixelBuffer?, ms: Double) {
        lock.lock()
        if subject != nil || mask != nil {
            latestOutput = TrackingOutput(subject: subject, segmentationMask: mask, inferenceMs: ms)
        }
        isProcessing = false
        lock.unlock()
    }

    private func smoothedPoint(
        _ pose: VNHumanBodyPoseObservation,
        joint: VNHumanBodyPoseObservation.JointName,
        minConfidence: Float,
        width: CGFloat,
        height: CGFloat,
        timestamp: Double,
        filter: inout Point2DFilter
    ) -> CGPoint? {
        guard let pt = try? pose.recognizedPoint(joint), pt.confidence > minConfidence else {
            return nil
        }
        return filter.filter(CGPoint(x: pt.location.x * width, y: pt.location.y * height), timestamp: timestamp)
    }

    private func extractSubject(
        poseObservation: VNHumanBodyPoseObservation?,
        faceObservation: VNFaceObservation?,
        width: CGFloat,
        height: CGFloat,
        timestamp: Double
    ) -> TrackedSubject? {
        guard let pose = poseObservation else { return nil }
        guard
            let smoothL = smoothedPoint(pose, joint: .leftShoulder, minConfidence: 0.25, width: width, height: height, timestamp: timestamp, filter: &lShoulderFilter),
            let smoothR = smoothedPoint(pose, joint: .rightShoulder, minConfidence: 0.25, width: width, height: height, timestamp: timestamp, filter: &rShoulderFilter)
        else {
            return nil
        }

        let leftElbow = smoothedPoint(pose, joint: .leftElbow, minConfidence: 0.25, width: width, height: height, timestamp: timestamp, filter: &lElbowFilter)
        let rightElbow = smoothedPoint(pose, joint: .rightElbow, minConfidence: 0.25, width: width, height: height, timestamp: timestamp, filter: &rElbowFilter)
        let leftWrist = smoothedPoint(pose, joint: .leftWrist, minConfidence: 0.25, width: width, height: height, timestamp: timestamp, filter: &lWristFilter)
        let rightWrist = smoothedPoint(pose, joint: .rightWrist, minConfidence: 0.25, width: width, height: height, timestamp: timestamp, filter: &rWristFilter)

        let neckPoint: CGPoint? = (try? pose.recognizedPoint(.neck)).flatMap {
            $0.confidence > 0.25 ? CGPoint(x: $0.location.x * width, y: $0.location.y * height) : nil
        }

        var hipCenter: CGPoint?
        if let lHip = try? pose.recognizedPoint(.leftHip),
           let rHip = try? pose.recognizedPoint(.rightHip),
           lHip.confidence > 0.2,
           rHip.confidence > 0.2
        {
            let rawHip = CGPoint(
                x: (lHip.location.x + rHip.location.x) * 0.5 * width,
                y: (lHip.location.y + rHip.location.y) * 0.5 * height
            )
            hipCenter = hipFilter.filter(rawHip, timestamp: timestamp)
        }

        var jawContour: [CGPoint] = []
        var chinPoint: CGPoint?
        var faceCenter = CGPoint(
            x: (smoothL.x + smoothR.x) * 0.5,
            y: max(smoothL.y, smoothR.y) + abs(smoothR.x - smoothL.x) * 0.45
        )

        if let face = faceObservation {
            let bbox = face.boundingBox
            faceCenter = CGPoint(x: bbox.midX * width, y: bbox.midY * height)
            if let contour = face.landmarks?.faceContour {
                let pts = contour.pointsInImage(imageSize: CGSize(width: width, height: height))
                jawContour = pts
                if let lowest = pts.min(by: { $0.y < $1.y }) {
                    chinPoint = chinFilter.filter(lowest, timestamp: timestamp)
                }
            }
        }

        return TrackedSubject(
            leftShoulder: smoothL,
            rightShoulder: smoothR,
            leftElbow: leftElbow,
            rightElbow: rightElbow,
            leftWrist: leftWrist,
            rightWrist: rightWrist,
            neckPoint: neckPoint,
            hipCenter: hipCenter,
            chinPoint: chinPoint,
            jawContour: jawContour,
            faceCenter: faceCenter
        )
    }
}
