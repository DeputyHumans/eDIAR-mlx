import SwiftUI
import AVFoundation
import EDiarization

private struct PCMChunk: Sendable { let channels: [[Float]]; let frames: Int }

@MainActor
private final class DemoModel: ObservableObject {
    @Published var status = "Choose a converted model directory to begin."
    @Published var segments: [SpeakerSegment] = []
    @Published var ready = false
    @Published var working = false
    @Published var recording = false
    private var diarizer: EDiarizer?
    private var modelURL: URL?
    private let audio = AVAudioEngine()
    private var continuation: AsyncThrowingStream<PCMChunk, Error>.Continuation?

    func chooseModels() {
        let panel = NSOpenPanel(); panel.canChooseDirectories = true; panel.canChooseFiles = false
        panel.message = "Choose the directory containing manifest.json and converted weights."
        guard panel.runModal() == .OK, let url = panel.url else { return }
        load(url)
    }
    func load(_ url: URL) {
        working = true; ready = false; status = "Loading models…"
        _ = url.startAccessingSecurityScopedResource()
        modelURL?.stopAccessingSecurityScopedResource(); modelURL = url
        Task {
            do {
                diarizer = try await Task.detached { try EDiarizer(modelDirectory: url) }.value
                ready = true; status = "Ready · native MLX · all audio stays on this Mac"
            } catch { status = error.localizedDescription }
            working = false
        }
    }
    func chooseAudio() {
        guard let diarizer else { return }
        let panel = NSOpenPanel(); panel.canChooseDirectories = false; panel.allowsMultipleSelection = false
        guard panel.runModal() == .OK, let url = panel.url else { return }
        working = true; status = "Diarizing \(url.lastPathComponent)…"
        _ = url.startAccessingSecurityScopedResource()
        Task {
            defer { url.stopAccessingSecurityScopedResource(); working = false }
            do {
                segments = try await diarizer.diarize(fileURL: url, streaming: false)
                status = "Finished · \(Set(segments.map(\.speakerID)).count) speakers"
            } catch { status = error.localizedDescription }
        }
    }
    func start() {
        guard let diarizer, !working else { return }
        working = true
        Task {
            guard await AVCaptureDevice.requestAccess(for: .audio) else {
                status = "Microphone access is required to record."; working = false; return
            }
            do {
                let session = try await diarizer.makeSession()
                let input = audio.inputNode, format = input.outputFormat(forBus: 0)
                let sampleRate = format.sampleRate, channelCount = Int(format.channelCount)
                guard sampleRate > 0, channelCount > 0 else { throw DiarizationError.invalidInput("No microphone is available.") }
                let (stream, continuation) = AsyncThrowingStream<PCMChunk, Error>.makeStream(bufferingPolicy: .bufferingOldest(100))
                self.continuation = continuation
                input.installTap(onBus: 0, bufferSize: 2048, format: format) { buffer, _ in
                    guard let data = buffer.floatChannelData else {
                        continuation.finish(throwing: DiarizationError.invalidInput("Microphone must supply Float32 PCM.")); return
                    }
                    let count = Int(buffer.frameLength)
                    let chunk = PCMChunk(channels: (0..<channelCount).map { Array(UnsafeBufferPointer(start: data[$0], count: count)) }, frames: count)
                    if case .dropped = continuation.yield(chunk) {
                        continuation.finish(throwing: DiarizationError.invalidInput("Audio processing could not keep up; recording stopped."))
                    }
                }
                do { try audio.start() } catch { input.removeTap(onBus: 0); throw error }
                recording = true; segments = []; status = "Listening…"
                Task.detached { [weak self] in
                    do {
                        let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: sampleRate, channels: AVAudioChannelCount(channelCount), interleaved: false)!
                        let converter = try PCMConverter(inputFormat: format)
                        for try await chunk in stream {
                            let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(chunk.frames))!
                            buffer.frameLength = AVAudioFrameCount(chunk.frames)
                            for c in 0..<channelCount { chunk.channels[c].withUnsafeBufferPointer { src in buffer.floatChannelData![c].update(from: src.baseAddress!, count: chunk.frames) } }
                            let updates = try await session.feed(converter.convert(buffer))
                            if let last = updates.last {
                                let current = try await session.segments()
                                await MainActor.run { self?.status = "Listening · \(last.speakerCount) speakers"; self?.segments = current }
                            }
                        }
                        _ = try await session.feed(converter.finish())
                        _ = try await session.finish()
                        let result = try await session.segments()
                        await MainActor.run { self?.segments = result; self?.status = "Recording finished" }
                    } catch { await MainActor.run { self?.status = error.localizedDescription } }
                    await session.cancel()
                    await MainActor.run { self?.stop(); self?.working = false }
                }
            } catch { status = error.localizedDescription; working = false }
        }
    }
    func stop() {
        if recording { audio.stop(); audio.inputNode.removeTap(onBus: 0); recording = false }
        continuation?.finish(); continuation = nil
    }
}

@main
struct EDiarizationDemo: App {
    @StateObject private var model = DemoModel()
    init() {
        if CommandLine.arguments.contains("--smoke") {
            Task {
                do {
                    guard let models = Bundle.main.url(forResource: "Models", withExtension: nil),
                          let audio = Bundle.main.url(forResource: "smoke", withExtension: "wav") else {
                        throw DiarizationError.invalidInput("Smoke mode requires bundled Models and smoke.wav.")
                    }
                    let engine = try EDiarizer(modelDirectory: models)
                    let result = try await engine.diarize(fileURL: audio)
                    guard !result.isEmpty else { throw DiarizationError.invalidInput("Smoke audio produced no segments.") }
                    FileHandle.standardOutput.write(try JSONEncoder().encode(result)); exit(0)
                } catch { FileHandle.standardError.write(Data(error.localizedDescription.utf8)); exit(1) }
            }
        }
    }
    var body: some Scene {
        WindowGroup("eDIAR — Native Swift Demo") {
            VStack(alignment: .leading, spacing: 16) {
                Text("Speaker diarization").font(.title)
                Text(model.status).foregroundStyle(.secondary)
                HStack {
                    Button("Choose models…", action: model.chooseModels).disabled(model.working)
                    Button("Open audio…", action: model.chooseAudio).disabled(!model.ready || model.working)
                    if model.recording { Button("Stop", action: model.stop) }
                    else { Button("Record microphone", action: model.start).disabled(!model.ready || model.working) }
                }
                Table(model.segments.indices.map { SegmentRow(index: $0, segment: model.segments[$0]) }) {
                    TableColumn("Speaker") { Text("Speaker \($0.segment.speakerID)") }
                    TableColumn("Start") { Text(String(format: "%.2f s", $0.segment.start)) }
                    TableColumn("End") { Text(String(format: "%.2f s", $0.segment.end)) }
                }
            }.padding(24).frame(minWidth: 620, minHeight: 420)
                .onAppear { if let url = Bundle.main.url(forResource: "Models", withExtension: nil), !CommandLine.arguments.contains("--smoke") { model.load(url) } }
        }
    }
}
private struct SegmentRow: Identifiable { let index: Int; let segment: SpeakerSegment; var id: Int { index } }
