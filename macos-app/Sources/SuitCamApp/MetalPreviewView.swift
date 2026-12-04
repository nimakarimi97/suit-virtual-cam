import CoreImage
import MetalKit
import SuitCamCore
import SwiftUI

public final class MetalCameraView: MTKView, @unchecked Sendable {
    private let frameLock = NSLock()
    nonisolated(unsafe) private var pendingImage: CIImage?
    nonisolated(unsafe) private weak var activeRenderer: MetalSuitRenderer?

    public init(device: MTLDevice) {
        super.init(frame: .zero, device: device)
        self.framebufferOnly = false
        self.isPaused = true
        self.enableSetNeedsDisplay = false
        self.colorPixelFormat = .bgra8Unorm
        self.clearColor = MTLClearColor(red: 0.08, green: 0.09, blue: 0.11, alpha: 1.0)
        self.delegate = self
    }

    @available(*, unavailable)
    required init(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }
}

extension MetalCameraView: CameraPreviewTarget {
    nonisolated public func draw(image: CIImage, renderer: MetalSuitRenderer) {
        frameLock.lock()
        pendingImage = image
        activeRenderer = renderer
        frameLock.unlock()

        DispatchQueue.main.async { [weak self] in
            self?.draw()
        }
    }
}

extension MetalCameraView: MTKViewDelegate {
    public func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    public func draw(in view: MTKView) {
        frameLock.lock()
        let image = pendingImage
        let renderer = activeRenderer
        frameLock.unlock()

        guard let image,
              let renderer,
              let drawable = currentDrawable,
              let commandBuffer = renderer.commandQueue.makeCommandBuffer()
        else {
            return
        }

        renderer.render(image, to: drawable.texture, commandBuffer: commandBuffer)
        commandBuffer.present(drawable)
        commandBuffer.commit()
    }
}

struct MetalPreviewRepresentable: NSViewRepresentable {
    let controller: CameraSessionController

    func makeNSView(context: Context) -> MetalCameraView {
        let device = controller.renderer?.device ?? MTLCreateSystemDefaultDevice()!
        let view = MetalCameraView(device: device)
        controller.previewTarget = view
        return view
    }

    func updateNSView(_ nsView: MetalCameraView, context: Context) {
        controller.previewTarget = nsView
    }
}
