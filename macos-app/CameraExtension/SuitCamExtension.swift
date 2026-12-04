import CoreMediaIO
import CoreVideo
import Foundation
import os.log

/// Native macOS CoreMediaIO Camera Extension provider source.
/// Package this file inside a macOS Camera Extension target in Xcode (with App Group
/// `group.com.suitcam.shared`) to expose "SuitCam Virtual Camera" system-wide in
/// Microsoft Teams, Google Meet, Zoom, and FaceTime without OBS.
final class SuitCamProviderSource: NSObject, CMIOExtensionProviderSource {
    private(set) var provider: CMIOExtensionProvider!
    private var deviceSource: SuitCamDeviceSource!

    init(clientQueue: DispatchQueue?) {
        super.init()
        provider = CMIOExtensionProvider(source: self, clientQueue: clientQueue)
        deviceSource = SuitCamDeviceSource(localizedName: "SuitCam Virtual Camera")
        do {
            try provider.addDevice(deviceSource.device)
        } catch {
            os_log("Failed to add CMIO device: %{public}@", error.localizedDescription)
        }
    }

    var availableProperties: Set<CMIOExtensionProperty> {
        [.providerManufacturer]
    }

    func providerProperties(forProperties properties: Set<CMIOExtensionProperty>) throws -> CMIOExtensionProviderProperties {
        let props = CMIOExtensionProviderProperties(dictionary: [:])
        if properties.contains(.providerManufacturer) {
            props.manufacturer = "SuitCam"
        }
        return props
    }

    func setProviderProperties(_ providerProperties: CMIOExtensionProviderProperties) throws {}

    func connect(to client: CMIOExtensionClient) throws {}
    func disconnect(from client: CMIOExtensionClient) {}
}

final class SuitCamDeviceSource: NSObject, CMIOExtensionDeviceSource {
    private(set) var device: CMIOExtensionDevice!
    private var streamSource: SuitCamStreamSource!

    init(localizedName: String) {
        super.init()
        let deviceID = UUID(uuidString: "A9F74E0C-7E8A-4D7E-A744-6B4C8D0B9E11")!
        device = CMIOExtensionDevice(localizedName: localizedName, deviceID: deviceID, legacyDeviceID: nil, source: self)
        streamSource = SuitCamStreamSource(localizedName: "SuitCam Stream", device: device)
        do {
            try device.addStream(streamSource.stream)
        } catch {
            os_log("Failed to add CMIO stream: %{public}@", error.localizedDescription)
        }
    }

    var availableProperties: Set<CMIOExtensionProperty> {
        [.deviceTransportType, .deviceModel]
    }

    func deviceProperties(forProperties properties: Set<CMIOExtensionProperty>) throws -> CMIOExtensionDeviceProperties {
        let props = CMIOExtensionDeviceProperties(dictionary: [:])
        if properties.contains(.deviceModel) {
            props.model = "SuitCam Apple Silicon"
        }
        return props
    }

    func setDeviceProperties(_ deviceProperties: CMIOExtensionDeviceProperties) throws {}
}

final class SuitCamStreamSource: NSObject, CMIOExtensionStreamSource {
    private(set) var stream: CMIOExtensionStream!
    private weak var device: CMIOExtensionDevice?
    private let timerQueue = DispatchQueue(label: "com.suitcam.cmio.timer", qos: .userInteractive)
    private var timer: DispatchSourceTimer?
    private var pixelBufferPool: CVPixelBufferPool?

    private let width = 1280
    private let height = 720
    private let fps = 30

    init(localizedName: String, device: CMIOExtensionDevice) {
        self.device = device
        super.init()

        var formatDesc: CMFormatDescription?
        CMVideoFormatDescriptionCreate(
            allocator: kCFAllocatorDefault,
            codecType: kCVPixelFormatType_32BGRA,
            width: Int32(width),
            height: Int32(height),
            extensions: nil,
            formatDescriptionOut: &formatDesc
        )

        let streamFormat = CMIOExtensionStreamFormat(
            formatDescription: formatDesc!,
            maxFrameDuration: CMTime(value: 1, timescale: Int32(fps)),
            minFrameDuration: CMTime(value: 1, timescale: 60),
            validFrameDurations: nil
        )
        let streamID = UUID(uuidString: "3C9B2A8F-41D2-4F8B-9B72-7C0B925E4412")!
        stream = CMIOExtensionStream(
            localizedName: localizedName,
            streamID: streamID,
            direction: .source,
            clockType: .hostTime,
            source: self
        )
        _ = streamFormat
    }

    var formats: [CMIOExtensionStreamFormat] {
        var formatDesc: CMFormatDescription?
        CMVideoFormatDescriptionCreate(
            allocator: kCFAllocatorDefault,
            codecType: kCVPixelFormatType_32BGRA,
            width: Int32(width),
            height: Int32(height),
            extensions: nil,
            formatDescriptionOut: &formatDesc
        )
        return [
            CMIOExtensionStreamFormat(
                formatDescription: formatDesc!,
                maxFrameDuration: CMTime(value: 1, timescale: Int32(fps)),
                minFrameDuration: CMTime(value: 1, timescale: 60),
                validFrameDurations: nil
            )
        ]
    }

    var availableProperties: Set<CMIOExtensionProperty> {
        [.streamActiveFormatIndex, .streamFrameDuration]
    }

    func streamProperties(forProperties properties: Set<CMIOExtensionProperty>) throws -> CMIOExtensionStreamProperties {
        let props = CMIOExtensionStreamProperties(dictionary: [:])
        if properties.contains(.streamActiveFormatIndex) {
            props.activeFormatIndex = 0
        }
        if properties.contains(.streamFrameDuration) {
            props.frameDuration = CMTime(value: 1, timescale: Int32(fps))
        }
        return props
    }

    func setStreamProperties(_ streamProperties: CMIOExtensionStreamProperties) throws {}

    func authorizedToStartStream(for client: CMIOExtensionClient) -> Bool { true }

    func startStream() throws {
        let source = DispatchSource.makeTimerSource(queue: timerQueue)
        source.schedule(deadline: .now(), repeating: 1.0 / Double(fps))
        source.setEventHandler { [weak self] in
            self?.emitFrame()
        }
        timer = source
        source.resume()
    }

    func stopStream() throws {
        timer?.cancel()
        timer = nil
    }

    private func emitFrame() {
        // Note: In production, read latest IOSurface / shared-memory frame published by SuitCamApp
        // via App Group (`group.com.suitcam.shared`), wrap in CMSampleBuffer, and call:
        // stream.send(sampleBuffer, discontinuity: [], hostTimeInNanoseconds: ...)
    }
}
