import AppKit
import SuitCamCore
import SwiftUI
import UniformTypeIdentifiers

@MainActor
final class AppViewModel: ObservableObject {
    let controller = CameraSessionController()

    @Published var cameras: [CameraDeviceInfo] = []
    @Published var selectedCameraID: String?
    @Published var selectedPreset: SuitPreset = .navy {
        didSet { controller.selectPreset(selectedPreset) }
    }

    @Published var enableSuitOverlay = true { didSet { pushSettings() } }
    @Published var enableFaceMesh = true { didSet { pushSettings() } }
    @Published var enableHandOcclusion = true { didSet { pushSettings() } }
    @Published var enableLightingMatch = true { didSet { pushSettings() } }
    @Published var collarOffset: Double = 0.0 { didSet { pushSettings() } }
    @Published var widthScale: Double = 1.0 { didSet { pushSettings() } }
    @Published var showControls: Bool = true

    @Published var fps: Double = 0.0
    @Published var renderMs: Double = 0.0
    @Published var visionMs: Double = 0.0

    init() {
        cameras = CameraSessionController.availableCameras()
        selectedCameraID = cameras.first?.id

        controller.onMetricsUpdate = { [weak self] fps, renderMs, visionMs in
            Task { @MainActor [weak self] in
                self?.fps = fps
                self?.renderMs = renderMs
                self?.visionMs = visionMs
            }
        }
    }

    func startCamera() {
        controller.start(deviceID: selectedCameraID)
    }

    func switchCamera(to id: String?) {
        selectedCameraID = id
        controller.start(deviceID: id)
    }

    func importCustomSuit() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.png]
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        if panel.runModal() == .OK, let url = panel.url, let img = SuitAssets.loadCustomImage(url: url) {
            controller.renderer?.setSuitImage(img)
        }
    }

    private func pushSettings() {
        var s = RenderSettings()
        s.enableSuitOverlay = enableSuitOverlay
        s.enableFaceMesh = enableFaceMesh
        s.enableHandOcclusion = enableHandOcclusion
        s.enableLightingMatch = enableLightingMatch
        s.collarOffset = collarOffset
        s.widthScale = widthScale
        controller.updateSettings(s)
    }
}

struct ContentView: View {
    @StateObject private var vm = AppViewModel()

    var body: some View {
        HSplitView {
            ZStack(alignment: .topLeading) {
                MetalPreviewRepresentable(controller: vm.controller)
                    .frame(minWidth: 720, minHeight: 450)
                    .background(Color.black)

                HStack {
                    if vm.showControls {
                        HStack(spacing: 12) {
                            Label(String(format: "%.1f FPS", vm.fps), systemImage: "gauge.with.dots.needle.67percent")
                            Text(String(format: "GPU: %.1f ms", vm.renderMs))
                            Text(String(format: "ANE Vision: %.1f ms", vm.visionMs))
                        }
                        .font(.system(.caption, design: .monospaced))
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .background(.ultraThinMaterial, in: Capsule())
                    }

                    Spacer()

                    Button {
                        vm.showControls.toggle()
                    } label: {
                        Image(systemName: vm.showControls ? "sidebar.right" : "slider.horizontal.3")
                            .padding(8)
                            .background(.ultraThinMaterial, in: Circle())
                    }
                    .buttonStyle(.plain)
                    .help(vm.showControls ? "Clean Feed (Hide Controls)" : "Show Controls")
                }
                .padding(12)
            }

            if vm.showControls {
            Form {
                Section("Camera") {
                    Picker("Input", selection: Binding(
                        get: { vm.selectedCameraID ?? "" },
                        set: { vm.switchCamera(to: $0.isEmpty ? nil : $0) }
                    )) {
                        ForEach(vm.cameras) { cam in
                            Text(cam.name).tag(cam.id)
                        }
                    }
                }

                Section("Suit & Tie") {
                    Toggle("Enable Suit Overlay", isOn: $vm.enableSuitOverlay)
                    Picker("Preset", selection: $vm.selectedPreset) {
                        ForEach(SuitPreset.allCases) { preset in
                            Text(preset.rawValue).tag(preset)
                        }
                    }
                    Button("Load Custom PNG...") {
                        vm.importCustomSuit()
                    }
                }

                Section("Fit & Calibration") {
                    VStack(alignment: .leading) {
                        Text("Collar Height: \(vm.collarOffset, specifier: "%.2f")")
                        Slider(value: $vm.collarOffset, in: -0.15...0.15)
                    }
                    VStack(alignment: .leading) {
                        Text("Shoulder Width: \(vm.widthScale, specifier: "%.2f")x")
                        Slider(value: $vm.widthScale, in: 0.75...1.30)
                    }
                }

                Section("Apple Neural Engine & Metal") {
                    Toggle("Jawline & Neck Protection", isOn: $vm.enableFaceMesh)
                    Toggle("Hand-in-Front Occlusion", isOn: $vm.enableHandOcclusion)
                    Toggle("Room Lighting Match", isOn: $vm.enableLightingMatch)
                }
            }
            .formStyle(.grouped)
            .frame(minWidth: 280, maxWidth: 320)
            }
        }
        .onAppear {
            vm.startCamera()
        }
    }
}

@main
struct SuitCamApp: App {
    init() {
        NSApplication.shared.setActivationPolicy(.regular)
        NSApplication.shared.activate(ignoringOtherApps: true)
    }

    var body: some Scene {
        WindowGroup("SuitCam — Apple Silicon Native") {
            ContentView()
        }
        .windowResizability(.contentSize)
    }
}
