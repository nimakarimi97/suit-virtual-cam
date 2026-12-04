import AppKit
import CoreImage
import SuitCamCore
import SwiftUI
import UniformTypeIdentifiers

@MainActor
final class AppViewModel: ObservableObject {
    let controller = CameraSessionController()

    @Published var cameras: [CameraDeviceInfo] = []
    @Published var selectedCameraID: String?

    @Published var selectedTheme: SuitTheme = .executiveNavy
    @Published var selectedJacket: SuitJacketStyle = .navy { didSet { pushWardrobe() } }
    @Published var selectedShirt: ShirtStyle = .crispWhite { didSet { pushWardrobe() } }
    @Published var selectedTie: TieStyle = .burgundy { didSet { pushWardrobe() } }

    @Published var enableSuitOverlay = true { didSet { pushSettings() } }
    @Published var enableArmSleeves = true { didSet { pushSettings() } }
    @Published var enableFaceMesh = true { didSet { pushSettings() } }
    @Published var enableHandOcclusion = true { didSet { pushSettings() } }
    @Published var enableLightingMatch = true { didSet { pushSettings() } }
    @Published var collarOffset: Double = 0.0 { didSet { pushSettings() } }
    @Published var widthScale: Double = 1.0 { didSet { pushSettings() } }
    @Published var showControls: Bool = true

    @Published var fps: Double = 0.0
    @Published var renderMs: Double = 0.0
    @Published var visionMs: Double = 0.0

    let themePreviews: [SuitTheme: NSImage]

    private var isApplyingTheme = false

    init() {
        let availableCameras = CameraSessionController.availableCameras()
        cameras = availableCameras
        selectedCameraID = availableCameras.first?.id
        let context = CIContext()
        themePreviews = Dictionary(uniqueKeysWithValues: SuitTheme.allCases.compactMap { theme in
            guard let suit = SuitAssets.makeSuitImage(wardrobe: WardrobeSelection(theme: theme)),
                  let cgImage = context.createCGImage(suit, from: suit.extent) else {
                return nil
            }
            return (theme, NSImage(cgImage: cgImage, size: NSSize(width: 160, height: 138)))
        })

        controller.onMetricsUpdate = { [weak self] fps, renderMs, visionMs in
            Task { @MainActor [weak self] in
                self?.fps = fps
                self?.renderMs = renderMs
                self?.visionMs = visionMs
            }
        }
    }

    func applyTheme(_ theme: SuitTheme) {
        isApplyingTheme = true
        selectedTheme = theme
        let cfg = theme.config
        selectedJacket = cfg.jacket
        selectedShirt = cfg.shirt
        selectedTie = cfg.tie
        isApplyingTheme = false
        pushWardrobe()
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
            controller.renderer?.setCustomSuitImage(img)
        }
    }

    private func pushWardrobe() {
        guard !isApplyingTheme else { return }
        controller.updateWardrobe(
            WardrobeSelection(jacket: selectedJacket, shirt: selectedShirt, tie: selectedTie)
        )
    }

    private func pushSettings() {
        var s = RenderSettings()
        s.enableSuitOverlay = enableSuitOverlay
        s.enableArmSleeves = enableArmSleeves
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

                    Section("Suit Looks") {
                        Toggle("Enable Suit Overlay", isOn: $vm.enableSuitOverlay)
                        LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 10) {
                            ForEach(SuitTheme.allCases) { theme in
                                Button {
                                    vm.applyTheme(theme)
                                } label: {
                                    VStack(spacing: 5) {
                                        if let preview = vm.themePreviews[theme] {
                                            Image(nsImage: preview)
                                                .resizable()
                                                .scaledToFit()
                                                .frame(height: 76)
                                                .frame(maxWidth: .infinity)
                                                .padding(.horizontal, 4)
                                        } else {
                                            Image(systemName: "person.crop.square")
                                                .resizable()
                                                .scaledToFit()
                                                .frame(height: 76)
                                                .frame(maxWidth: .infinity)
                                        }
                                        Text(theme.rawValue)
                                            .font(.caption)
                                            .lineLimit(1)
                                            .minimumScaleFactor(0.8)
                                    }
                                    .padding(8)
                                    .background(.quaternary, in: RoundedRectangle(cornerRadius: 10))
                                    .overlay {
                                        RoundedRectangle(cornerRadius: 10)
                                            .strokeBorder(
                                                vm.selectedTheme == theme ? Color.accentColor : .clear,
                                                lineWidth: 2
                                            )
                                    }
                                }
                                .buttonStyle(.plain)
                                .accessibilityLabel(theme.rawValue)
                                .accessibilityAddTraits(vm.selectedTheme == theme ? .isSelected : [])
                            }
                        }
                    }

                    Section("Customize Wardrobe") {
                        Picker("Suit Jacket", selection: $vm.selectedJacket) {
                            ForEach(SuitJacketStyle.allCases) { jacket in
                                Text(jacket.rawValue).tag(jacket)
                            }
                        }
                        Picker("Dress Shirt", selection: $vm.selectedShirt) {
                            ForEach(ShirtStyle.allCases) { shirt in
                                Text(shirt.rawValue).tag(shirt)
                            }
                        }
                        Picker("Tie", selection: $vm.selectedTie) {
                            ForEach(TieStyle.allCases) { tie in
                                Text(tie.rawValue).tag(tie)
                            }
                        }
                        Button("Load Custom Suit PNG...") {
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

                    Section("Tracking & Occlusion") {
                        Toggle("Cover Arms with Sleeves", isOn: $vm.enableArmSleeves)
                        Toggle("Jawline & Neck Protection", isOn: $vm.enableFaceMesh)
                        Toggle("Raised-Hand Occlusion", isOn: $vm.enableHandOcclusion)
                        Toggle("Room Lighting Match", isOn: $vm.enableLightingMatch)
                    }
                }
                .formStyle(.grouped)
                .frame(minWidth: 300, maxWidth: 340)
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
