import EDiarization
import Foundation

let args = Array(CommandLine.arguments.dropFirst())
do {
    if args.first == "parity", args.count == 3 {
        try Diagnostics.run(models: URL(fileURLWithPath: args[1]), fixtures: URL(fileURLWithPath: args[2]))
        print("Native fixtures written.")
    } else if args.first == "diarize", args.count >= 3 {
        let engine = try EDiarizer(modelDirectory: URL(fileURLWithPath: args[1]))
        let offline = args.contains("--offline")
        let latency: Latency = args.contains("--very-low") ? .veryLow : .low
        let start = Date()
        let segments = try await engine.diarize(fileURL: URL(fileURLWithPath: args[2]), streaming: !offline, latency: latency)
        let output = try JSONEncoder().encode(segments)
        FileHandle.standardOutput.write(output); print("")
        FileHandle.standardError.write(Data(String(format: "processing_seconds=%.4f\n", Date().timeIntervalSince(start)).utf8))
    } else {
        print("Usage: ediar-native diarize MODEL_DIRECTORY AUDIO [--offline] [--very-low]\n       ediar-native parity MODEL_DIRECTORY FIXTURE_DIRECTORY")
    }
} catch {
    FileHandle.standardError.write(Data(("\(error.localizedDescription)\n").utf8)); exit(1)
}
