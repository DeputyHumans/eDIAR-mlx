import Foundation
import MLX

struct IndexedRows {
    var start = 0
    var rows = [[Float]]()
    var end: Int { start + rows.count }
    mutating func append(_ values: [[Float]]) { rows += values }
    subscript(_ index: Int) -> [Float] { rows[index - start] }
    mutating func trim(before index: Int) {
        let count = max(0, min(rows.count, index - start))
        rows.removeFirst(count); start += count
    }
}

final class NativeSession {
    let nem: LiveNemotron, wes: LiveWeSpeaker, config: DiarizationConfiguration
    var probs = IndexedRows(), e0 = IndexedRows(), e9 = IndexedRows()
    var frames = [[Int]](), bank = [Int: [Double]](), slotIDs = [Int: [Int]]()
    var nextID = 0, sent = 0, samples = 0, saturated = false, closed = false
    var pendingAudio = [Float]()
    let projector = Projector()
    var lastProjection = -10_000
    init(nem: NemotronModel, wes: WeSpeakerModel, frontend: Frontend, config: DiarizationConfiguration) {
        self.nem = LiveNemotron(model: nem, frontend: frontend, latency: config.latency)
        self.wes = LiveWeSpeaker(model: wes, frontend: frontend); self.config = config
    }
    func process(_ audio: [Float], final: Bool) -> DiarizationUpdate? {
        let startTime = Date()
        samples += audio.count
        probs.append(final ? nem.finish() : nem.push(audio))
        let (causal, centered) = wes.push(audio, final: final); e0.append(causal); e9.append(centered)
        let tau = min(probs.end, e0.end)
        guard tau >= 20 || (final && tau > 0) else { return nil }
        guard final || (tau > sent && (sent == 0 || tau - sent >= config.latency.chunk)) else { return nil }
        // Include every unseen frame when initial warm-up exceeds a custom short window.
        let lo = max(0, min(sent, tau - Int(config.windowSeconds / 0.08)))
        let embeddings = (lo..<tau).map { $0 < e9.end ? e9[$0] : e0[$0] }
        let refitStart = Date()
        let fit = slotClustering(embeddings, (lo..<tau).map { probs[$0] }, forceSaturated: saturated)
        saturated = saturated || fit.saturated
        let locals = Set(fit.frames.flatMap { $0 }).sorted()
        var mapping = [Int: Int]()
        for slot in Set(locals.map { fit.tags[$0] }).sorted() {
            let ls = locals.filter { fit.tags[$0] == slot }, cs = ls.map { unit(fit.centers[$0]) }
            var registry = slotIDs[slot] ?? []
            if !registry.isEmpty {
                let similarities = cs.map { c in registry.map { dot(c, bank[$0]!) } }
                for (r, c) in assignment(similarities.map { $0.map { -$0 } }) where similarities[r][c] >= 0.4 {
                    mapping[ls[r]] = registry[c]
                }
                if ls.count == 1 && mapping[ls[0]] == nil { mapping[ls[0]] = registry[argmax(similarities[0])] }
            }
            for (r, l) in ls.enumerated() {
                if mapping[l] == nil {
                    let id = nextID; nextID += 1; registry.append(id); mapping[l] = id; bank[id] = cs[r]
                }
                let id = mapping[l]!, previous = bank[id]!
                bank[id] = unit(zip(previous, cs[r]).map { 0.9 * $0 + 0.1 * $1 })
            }
            slotIDs[slot] = registry
        }
        let frozen = max(lo, tau - Int(config.revisionSeconds / 0.08))
        while frames.count < tau { frames.append([]) }
        var revisions = [FrameAssignment]()
        // New frames always receive labels, even with a zero-length revision horizon.
        for f in min(sent, frozen)..<tau {
            let value = Set(fit.frames[f - lo].compactMap { mapping[$0] }).sorted()
            if f < sent && f >= frozen && frames[f] != value { revisions.append(.init(frameIndex: f, speakers: value)) }
            if f >= sent || f >= frozen { frames[f] = value }
        }
        let refitMS = Date().timeIntervalSince(refitStart) * 1000
        let new = (sent..<tau).map { FrameAssignment(frameIndex: $0, speakers: frames[$0], confidence: probs[$0].max() ?? 0) }
        var projected = [ProjectedFrame](), centroids = [Int: [Float]](), reprojected = false
        if config.includeProjection {
            func embedding(_ f: Int) -> [Float] { f < e9.end ? e9[f] : e0[f] }
            let active = (max(0, tau - 800)..<tau).filter { !frames[$0].isEmpty }
            if tau - lastProjection >= 38 && active.count >= 12 {
                projector.fit(active.map(embedding)); lastProjection = tau; reprojected = true
            }
            let begin = reprojected ? max(0, tau - 1500) : sent
            projected = (begin..<tau).map { f in
                let xy = projector.project(embedding(f)); return .init(frameIndex: f, x: xy[0], y: xy[1])
            }
            centroids = bank.mapValues { projector.project($0.map(Float.init)) }
        }
        sent = tau
        let keep = max(0, tau - max(1500, Int(config.windowSeconds / 0.08) + 32))
        probs.trim(before: keep); e0.trim(before: keep); e9.trim(before: keep)
        return .init(newFrames: new, revisions: revisions,
                     committedThroughFrame: final ? tau : frozen,
                     processedThroughFrame: tau, audioSamples: samples, speakerCount: bank.count,
                     processingMilliseconds: Date().timeIntervalSince(startTime) * 1000,
                     projections: projected, centroids: centroids, reprojected: reprojected, refitMilliseconds: refitMS)
    }
}

/// Native in-process model owner. All MLX arrays and mutable sessions remain isolated here.
public actor EDiarizer {
    let weights: ModelWeights
    let nem: NemotronModel, wes: WeSpeakerModel, frontend: Frontend
    private var sessions = [UUID: NativeSession]()
    /// The optional cap lowers MLX's process-wide buffer cache limit. Pass nil to
    /// leave cache policy to a host app that already manages MLX memory.
    public init(modelDirectory: URL, maximumCacheBytes: Int? = 256 * 1024 * 1024) throws {
        if let maximumCacheBytes {
            guard maximumCacheBytes >= 0 else { throw DiarizationError.invalidInput("Cache size must be nonnegative.") }
            Memory.cacheLimit = min(Memory.cacheLimit, maximumCacheBytes)
        }
        let weights = try Device.withDefaultDevice(.gpu) { try ModelWeights(directory: modelDirectory) }
        self.weights = weights; nem = NemotronModel(weights); wes = WeSpeakerModel(weights); frontend = Frontend(weights)
    }
    public func makeSession(configuration: DiarizationConfiguration = .init()) throws -> DiarizationSession {
        try configuration.validate()
        let id = UUID()
        sessions[id] = Device.withDefaultDevice(.gpu) { NativeSession(nem: nem, wes: wes, frontend: frontend, config: configuration) }
        return DiarizationSession(engine: self, id: id)
    }
    func feed(_ id: UUID, audio: [Float], final: Bool) throws -> [DiarizationUpdate] {
        try Device.withDefaultDevice(.gpu) { try feedOnGPU(id, audio: audio, final: final) }
    }
    private func feedOnGPU(_ id: UUID, audio: [Float], final: Bool) throws -> [DiarizationUpdate] {
        guard let s = sessions[id] else { throw DiarizationError.cancelled }
        if s.closed { if final { return [] }; throw DiarizationError.finished }
        guard audio.allSatisfy({ $0.isFinite }) else { throw DiarizationError.invalidInput("PCM samples must be finite.") }
        var updates = [DiarizationUpdate]()
        // Transport chunking cannot change refit scheduling or model chronology.
        s.pendingAudio += audio
        let complete = s.pendingAudio.count / 1600 * 1600
        for start in stride(from: 0, to: complete, by: 1600) {
            if let update = s.process(Array(s.pendingAudio[start..<start + 1600]), final: false) { updates.append(update) }
        }
        s.pendingAudio.removeFirst(complete)
        if final {
            if !s.pendingAudio.isEmpty {
                if let update = s.process(s.pendingAudio, final: false) { updates.append(update) }
                s.pendingAudio.removeAll()
            }
            if let update = s.process([], final: true) { updates.append(update) }; s.closed = true
        }
        return updates
    }
    func reset(_ id: UUID) throws {
        guard let old = sessions[id] else { throw DiarizationError.cancelled }
        sessions[id] = NativeSession(nem: nem, wes: wes, frontend: frontend, config: old.config)
    }
    func metrics(_ id: UUID) throws -> SessionMetrics {
        guard let s = sessions[id] else { throw DiarizationError.cancelled }
        return SessionMetrics(audioSamples: s.samples, retainedProbabilityFrames: s.probs.rows.count,
            retainedEmbeddingFrames: max(s.e0.rows.count, s.e9.rows.count),
            retainedAudioSamples: s.nem.audio.count + s.wes.audio.count + s.pendingAudio.count,
            retainedResNetFrames: s.wes.features.count, speakerCacheFrames: s.nem.cache.cache.dim(1),
            fifoFrames: s.nem.cache.fifo.dim(1), outputHistoryFrames: s.frames.count, speakerCount: s.bank.count,
            mlxActiveBytes: Memory.activeMemory, mlxCacheBytes: Memory.cacheMemory)
    }
    func release(_ id: UUID) { sessions[id] = nil }
    func result(_ id: UUID) throws -> [SpeakerSegment] {
        guard let s = sessions[id] else { throw DiarizationError.cancelled }
        return segmentsFromFrames(s.frames)
    }
    public func diarize(samples: [Float], sampleRate: Int = 16000, streaming: Bool = true, latency: Latency = .low) throws -> [SpeakerSegment] {
        guard sampleRate == 16000 else { throw DiarizationError.invalidInput("Sample arrays must be 16 kHz mono; use diarize(fileURL:) to decode and resample files.") }
        guard samples.allSatisfy({ $0.isFinite }) else { throw DiarizationError.invalidInput("PCM samples must be finite.") }
        guard !samples.isEmpty else { return [] }
        if streaming {
            var configuration = DiarizationConfiguration(); configuration.latency = latency
            let session = try makeSession(configuration: configuration)
            defer { release(session.id) }
            // Match upstream waveform-to-int16 round trip.
            let pcm = samples.map { Float(Int16(max(-1, min(1, $0)) * 32767)) / 32768 }
            _ = try feed(session.id, audio: pcm, final: true)
            return try result(session.id)
        }
        return Device.withDefaultDevice(.gpu) { offline(samples) }
    }
    private func offline(_ audio: [Float]) -> [SpeakerSegment] {
        guard audio.count >= 512 else { return [] }
        let mel = frontend.wespeaker(audio), count = mel.dim(0)
        var featureChunks = [MLXArray]()
        for start in stride(from: 0, to: count, by: 4800) {
            let end = min(count, start + 4800), left = max(0, start - 160), right = min(count, end + 160)
            let input = mel[left..<right]; let normalized = input - input.mean(axis: 0, keepDims: true)
            let output = wes.features(normalized[.newAxis])[0]
            let offset = (start - left) / 8, length = (end - start) / 8
            if length > 0 { featureChunks.append(output[offset..<offset + length]) }
        }
        guard !featureChunks.isEmpty else { return [] }
        let features = concatenated(featureChunks, axis: 0), n = features.dim(0)
        var embeddings = [[Float]]()
        for start in stride(from: 0, to: n, by: 256) {
            let end = min(n, start + 256)
            let indices = (start..<end).flatMap { f in ((f - 9)...(f + 9)).map { Int32(max(0, min(n - 1, $0))) } }
            let windows = features.take(MLXArray(indices), axis: 0).reshaped([end - start, 19, 2560])
            let values = wes.pool(windows).asArray(Float.self)
            embeddings += stride(from: 0, to: values.count, by: 256).map { Array(values[$0..<$0 + 256]) }
        }
        let valid = audio.count / 160
        // The reference extractor retains its last masked frame in offline mode.
        let f = concatenated([frontend.nemotron(audio, first: true, last: true), MLXArray.zeros([1, 128])], axis: 0)
        let cache = SpeakerCache(offline: true)
        var high = [MLXArray]()
        for start in stride(from: 0, to: (valid + 1 + 7) / 8, by: 340) {
            let end = min((valid + 1 + 7) / 8, start + 340), right = min(f.dim(0), (end + 40) * 8)
            let input = f[start * 8..<right]
            high.append(cache.run(model: nem, features: input, central: (end - start) * 8,
                                  valid: max(0, min(valid - start * 8, input.dim(0)))))
        }
        let probabilities = concatenated(high, axis: 0)
        let aligned = min(embeddings.count, (valid + 1) / 8)
        let values = probabilities[0..<aligned * 8].reshaped([aligned, 8, 8]).mean(axis: 1).asArray(Float.self)
        let p = stride(from: 0, to: values.count, by: 8).map { Array(values[$0..<$0 + 8]) }
        return segmentsFromFrames(slotClustering(Array(embeddings.prefix(aligned)), p, streaming: false).frames)
    }
}

public final class DiarizationSession: Sendable {
    let engine: EDiarizer, id: UUID
    init(engine: EDiarizer, id: UUID) { self.engine = engine; self.id = id }
    public func feed(_ samples: [Float]) async throws -> [DiarizationUpdate] { try await engine.feed(id, audio: samples, final: false) }
    public func finish() async throws -> [DiarizationUpdate] { try await engine.feed(id, audio: [], final: true) }
    public func reset() async throws { try await engine.reset(id) }
    public func cancel() async { await engine.release(id) }
    public func metrics() async throws -> SessionMetrics { try await engine.metrics(id) }
    public func segments() async throws -> [SpeakerSegment] { try await engine.result(id) }
    deinit { let owner = engine, key = id; Task { await owner.release(key) } }
}
