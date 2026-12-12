import Testing
@testable import EDiarization

@Test func overlapIsPreserved() {
    let result = segmentsFromFrames([[0, 1], [0, 1], [1], []])
    #expect(result.contains(SpeakerSegment(start: 0, end: 0.16, speakerID: 0)))
    #expect(result.contains(SpeakerSegment(start: 0, end: 0.24, speakerID: 1)))
}

@Test func seededPermutationMatchesNumPy() {
    var rng = NumpyRandom(seed: 42)
    #expect(rng.permutation(10) == [8, 1, 5, 0, 7, 2, 9, 4, 3, 6])
    var uniform = NumpyRandom(seed: 42)
    #expect(abs(uniform.uniform() - 0.3745401188473625) < 1e-15)
}

@Test func rectangularAssignmentFindsGlobalOptimum() {
    let pairs = assignment([[10, 1, 2], [1, 10, 3]])
    #expect(pairs.map { $0.1 } == [1, 0])
    let tall = assignment([[4, 1], [2, 3], [1, 9]])
    #expect(tall.map { $0.0 } == [0, 2])
    #expect(tall.map { $0.1 } == [1, 0])
}

@Test func inactiveFramesProduceNoSpeakers() {
    let fit = slotClustering(.init(repeating: .init(repeating: 0, count: 256), count: 32),
                             .init(repeating: .init(repeating: 0, count: 8), count: 32))
    #expect(fit.frames.allSatisfy { $0.isEmpty })
    #expect(fit.centers.isEmpty)
}

@Test func invalidRevisionWindowFails() throws {
    var config = DiarizationConfiguration(); config.revisionSeconds = 100
    #expect(throws: DiarizationError.self) { try config.validate() }
}

import AVFoundation

@Test func microphoneResamplingPreservesDurationAndChunking() throws {
    let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 48000, channels: 2, interleaved: false)!
    let input = (0..<48000).map { Float(sin(Double($0) * 2 * .pi * 440 / 48000)) * 0.2 }
    func resample(chunk: Int) throws -> [Float] {
        let converter = try PCMConverter(inputFormat: format)
        var result = [Float]()
        for start in stride(from: 0, to: input.count, by: chunk) {
            let n = min(chunk, input.count - start)
            let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(n))!
            buffer.frameLength = AVAudioFrameCount(n)
            for channel in 0..<2 { for i in 0..<n { buffer.floatChannelData![channel][i] = input[start + i] } }
            result += try converter.convert(buffer)
        }
        result += try converter.finish()
        return result
    }
    let whole = try resample(chunk: 48000), split = try resample(chunk: 997)
    #expect(abs(whole.count - 16000) <= 1)
    #expect(whole.count == split.count)
    #expect(zip(whole, split).allSatisfy { abs($0 - $1) < 1e-5 })
    #expect(whole.contains { abs($0) > 0.1 })
}

@Test func unrepresentableWindowIsRejected() {
    var config = DiarizationConfiguration(); config.windowSeconds = .greatestFiniteMagnitude
    #expect(throws: DiarizationError.self) { try config.validate() }
}
