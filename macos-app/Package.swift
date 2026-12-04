// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "SuitCamMac",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .library(name: "SuitCamCore", targets: ["SuitCamCore"]),
        .executable(name: "SuitCamApp", targets: ["SuitCamApp"]),
        .executable(name: "SuitCamVerify", targets: ["SuitCamVerify"]),
    ],
    targets: [
        .target(
            name: "SuitCamCore",
            path: "Sources/SuitCamCore",
            linkerSettings: [
                .linkedFramework("AVFoundation"),
                .linkedFramework("Vision"),
                .linkedFramework("CoreImage"),
                .linkedFramework("Metal"),
                .linkedFramework("MetalKit"),
                .linkedFramework("CoreMedia"),
                .linkedFramework("CoreVideo"),
                .linkedFramework("AppKit"),
            ]
        ),
        .executableTarget(
            name: "SuitCamApp",
            dependencies: ["SuitCamCore"],
            path: "Sources/SuitCamApp",
            linkerSettings: [
                .linkedFramework("SwiftUI"),
                .linkedFramework("AppKit"),
                .linkedFramework("MetalKit"),
            ]
        ),
        .executableTarget(
            name: "SuitCamVerify",
            dependencies: ["SuitCamCore"],
            path: "Sources/SuitCamVerify"
        ),
    ]
)
