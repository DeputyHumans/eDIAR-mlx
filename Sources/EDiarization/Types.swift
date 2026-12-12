import Foundation

public enum DiarizationError: Error, LocalizedError, Sendable {
    case invalidInput(String), invalidModel(String), finished, cancelled
    public var errorDescription: String? {
        switch self {
        case .invalidInput(let s), .invalidModel(let s): return s
        case .finished: return "Session is finished; create or reset a session before feeding audio."
        case .cancelled: return "Session was cancelled."
        }
    }
}

public enum Latency: String, Codable, Sendable {
    case low = "low_latency", veryLow = "very_low_latency"
    var chunk: Int { self == .low ? 9 : 6 }
    var right: Int { self == .low ? 4 : 2 }
    public var inputBufferSeconds: Double { Double(chunk + right) * 0.08 }
}

public struct SpeakerSegment: Codable, Sendable, Equatable {
    public let start: Double
    public let end: Double
    public let speakerID: Int
}

public struct FrameAssignment: Codable, Sendable, Equatable {
    public let frameIndex: Int
    public let speakers: [Int]
    public var confidence: Float = 1
}

public struct ProjectedFrame: Codable, Sendable {
    public let frameIndex: Int
    public let x: Float
    public let y: Float
}

public struct DiarizationUpdate: Codable, Sendable {
    public let newFrames: [FrameAssignment]
    public let revisions: [FrameAssignment]
    public let committedThroughFrame: Int
    public let processedThroughFrame: Int
    public let audioSamples: Int
    public let speakerCount: Int
    public let processingMilliseconds: Double
    public var projections: [ProjectedFrame] = []
    public var centroids: [Int: [Float]] = [:]
    public var reprojected: Bool = false
    public var refitMilliseconds: Double = 0
}

public struct DiarizationConfiguration: Sendable {
    public var latency: Latency = .low
    public var windowSeconds: Double = 90
    public var revisionSeconds: Double = 10
    public var includeProjection: Bool = false
    public init() {}
    func validate() throws {
        guard windowSeconds.isFinite, revisionSeconds.isFinite,
              windowSeconds >= 2, windowSeconds <= 3600, revisionSeconds >= 0,
              revisionSeconds <= windowSeconds else {
            throw DiarizationError.invalidInput("Require 2 <= windowSeconds <= 3600 and 0 <= revisionSeconds <= windowSeconds.")
        }
    }
}

func segmentsFromFrames(_ frames: [[Int]], gap: Double = 0.16) -> [SpeakerSegment] {
    var open: [Int: (Double, Double)] = [:]
    var result: [SpeakerSegment] = []
    for (t, labels) in (frames + [[]]).enumerated() {
        for id in Array(open.keys).sorted() {
            let interval = open[id]!
            if !labels.contains(id), Double(t) * 0.08 - interval.1 >= gap {
                result.append(.init(start: interval.0, end: interval.1, speakerID: id)); open[id] = nil
            }
        }
        for id in labels { open[id] = (open[id]?.0 ?? Double(t) * 0.08, Double(t + 1) * 0.08) }
    }
    for (id, interval) in open { result.append(.init(start: interval.0, end: interval.1, speakerID: id)) }
    return result.sorted { ($0.start, $0.end, $0.speakerID) < ($1.start, $1.end, $1.speakerID) }
}

/// Feature buffers are bounded; output history and the speaker registry grow with the recording.
/// MLX byte counts include all MLX workloads in the process.
public struct SessionMetrics: Codable, Sendable {
    public let audioSamples: Int
    public let retainedProbabilityFrames: Int
    public let retainedEmbeddingFrames: Int
    public let retainedAudioSamples: Int
    public let retainedResNetFrames: Int
    public let speakerCacheFrames: Int
    public let fifoFrames: Int
    public let outputHistoryFrames: Int
    public let speakerCount: Int
    public let mlxActiveBytes: Int
    public let mlxCacheBytes: Int
}
