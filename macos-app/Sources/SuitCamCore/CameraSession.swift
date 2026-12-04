import AVFoundation
import CoreImage
import CoreVideo
import Foundation
import Metal
import MetalKit

public struct CameraDeviceInfo: Identifiable, Hashable, Sendable {
    public let id: String
    public let name: String
}

public protocol CameraPreviewTarget: AnyObject, Sendable {
    func draw(image: CIImage, renderer: MetalSuitRenderer)
}

/// Manages `AVCaptureSession`, runs ANE Vision tracking, and drives the Metal GPU renderer at full camera FPS.
public final class CameraSessionController: NSObject, @unchecked Sendable {
    private let session = AVCaptureSession()
    private let videoOutput = AVCaptureVideoDataOutput()
    private let captureQueue = DispatchQueue(label: "com.suitcam.capture", qos: .userInteractive)

    public let tracker = VisionTracker()
    public let renderer: MetalSuitRenderer?

    private let stateLock = NSLock()
    private var settings = RenderSettings()
    private var lastFrameTime = CFAbsoluteTimeGetCurrent()
    private var fpsEMA: Double = 30.0
    private var lastRenderMs: Double = 0.0

    public var onMetricsUpdate: (@Sendable (_ fps: Double, _ renderMs: Double, _ visionMs: Double) -> Void)?
    public weak var previewTarget: (any CameraPreviewTarget)?
    public var onVirtualCamFrame: (@Sendable (CVPixelBuffer, CMTime) -> Void)?

    private var frameCounter: Int = 0
    private var outputBufferPool: CVPixelBufferPool?

    public override init() {
        self.renderer = MetalSuitRenderer(initialPreset: .navy)
        super.init()
    }

    public static func availableCameras() -> [CameraDeviceInfo] {
        let discovery = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.builtInWideAngleCamera, .external],
            mediaType: .video,
            position: .unspecified
        )
        return discovery.devices.map { CameraDeviceInfo(id: $0.uniqueID, name: $0.localizedName) }
    }

    public func updateSettings(_ newSettings: RenderSettings) {
        stateLock.lock()
        settings = newSettings
        stateLock.unlock()
    }

    public func selectPreset(_ preset: SuitPreset) {
        if let img = SuitAssets.makePresetImage(preset) {
            renderer?.setSuitImage(img)
        }
    }

    public func start(deviceID: String? = nil) {
        captureQueue.async { [weak self] in
            self?.configureAndStart(deviceID: deviceID)
        }
    }

    public func stop() {
        captureQueue.async { [weak self] in
            self?.session.stopRunning()
        }
    }

    private func configureAndStart(deviceID: String?) {
        session.beginConfiguration()
        session.sessionPreset = .hd1280x720

        for input in session.inputs {
            session.removeInput(input)
        }

        let device: AVCaptureDevice?
        if let id = deviceID {
            device = AVCaptureDevice(uniqueID: id)
        } else {
            device = AVCaptureDevice.default(for: .video)
        }

        guard let camDevice = device,
              let input = try? AVCaptureDeviceInput(device: camDevice),
              session.canAddInput(input)
        else {
            session.commitConfiguration()
            return
        }
        session.addInput(input)

        videoOutput.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
        ]
        videoOutput.alwaysDiscardsLateVideoFrames = true
        videoOutput.setSampleBufferDelegate(self, queue: captureQueue)

        if !session.outputs.contains(videoOutput), session.canAddOutput(videoOutput) {
            session.addOutput(videoOutput)
        }

        if let connection = videoOutput.connection(with: .video), connection.isVideoMirroringSupported {
            connection.automaticallyAdjustsVideoMirroring = false
            connection.isVideoMirrored = true
        }

        session.commitConfiguration()
        if !session.isRunning {
            session.startRunning()
        }
    }
}

extension CameraSessionController: AVCaptureVideoDataOutputSampleBufferDelegate {
    public func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer),
              let renderer
        else {
            return
        }

        stateLock.lock()
        let currentSettings = settings
        stateLock.unlock()

        // Submit frame asynchronously to Apple Neural Engine without stalling camera thread
        if currentSettings.enableSuitOverlay {
            tracker.submit(
                pixelBuffer: pixelBuffer,
                enableFaceLandmarks: currentSettings.enableFaceMesh,
                enableSegmentation: true
            )
        }

        let renderStart = CFAbsoluteTimeGetCurrent()
        let tracking = tracker.currentOutput()
        let cameraImage = CIImage(cvPixelBuffer: pixelBuffer)
        let composed = renderer.compose(
            frameImage: cameraImage,
            tracking: tracking,
            settings: currentSettings
        )

        previewTarget?.draw(image: composed, renderer: renderer)

        if let vcamCallback = onVirtualCamFrame {
            let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
            vcamCallback(pixelBuffer, pts)
        }

        let now = CFAbsoluteTimeGetCurrent()
        let dt = max(now - lastFrameTime, 1e-4)
        lastFrameTime = now
        fpsEMA = 0.9 * fpsEMA + 0.1 * (1.0 / dt)
        lastRenderMs = (now - renderStart) * 1000.0

        frameCounter += 1
        if frameCounter % 10 == 0 {
            onMetricsUpdate?(fpsEMA, lastRenderMs, tracking.inferenceMs)
        }
    }
}
