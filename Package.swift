// swift-tools-version: 6.3
import PackageDescription

let package = Package(
    name: "EDiarization",
    platforms: [.macOS(.v15)],
    products: [
        .library(name: "EDiarization", targets: ["EDiarization"]),
        .library(name: "EDiarizationC", type: .dynamic, targets: ["EDiarizationC"]),
        .executable(name: "ediar-native", targets: ["EDiarizationCLI"]),
        .executable(name: "EDiarizationDemo", targets: ["EDiarizationDemo"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.33.1", traits: []),
    ],
    targets: [
        .target(name: "EDiarizationPrecision"),
        .target(name: "EDiarization", dependencies: [
            "EDiarizationPrecision",
            .product(name: "MLX", package: "mlx-swift"),
            .product(name: "MLXNN", package: "mlx-swift"),
            .product(name: "MLXFFT", package: "mlx-swift"),
        ], linkerSettings: [.linkedFramework("Accelerate"), .linkedFramework("AVFoundation")]),
        .target(name: "EDiarizationC", dependencies: ["EDiarization"]),
        .executableTarget(name: "EDiarizationCLI", dependencies: ["EDiarization"]),
        .executableTarget(name: "EDiarizationDemo", dependencies: ["EDiarization"], path: "examples/NativeDemo/Sources"),
        .testTarget(name: "EDiarizationTests", dependencies: ["EDiarization"]),
    ]
)
