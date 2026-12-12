import Foundation
import AVFoundation

/// A stateful resampler. Confine each instance to one serial audio-processing queue.
public final class PCMConverter {
    private let converter: AVAudioConverter
    private let format: AVAudioFormat
    public init(inputFormat: AVAudioFormat) throws {
        guard let output = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false),
              let converter = AVAudioConverter(from: inputFormat, to: output) else {
            throw DiarizationError.invalidInput("Unsupported input audio format.")
        }
        self.converter = converter; format = output
    }
    public func convert(_ input: AVAudioPCMBuffer) throws -> [Float] {
        guard input.format == converter.inputFormat else { throw DiarizationError.invalidInput("Audio format changed; create a new PCMConverter.") }
        var supplied = false, result = [Float]()
        repeat {
            let capacity = AVAudioFrameCount(ceil(Double(input.frameLength) * 16000 / input.format.sampleRate) + 512)
            let output = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: max(512, capacity))!
            var error: NSError?
            let status = converter.convert(to: output, error: &error) { _, status in
                if supplied { status.pointee = .noDataNow; return nil }
                supplied = true; status.pointee = .haveData; return input
            }
            if let error { throw error }
            result += Array(UnsafeBufferPointer(start: output.floatChannelData![0], count: Int(output.frameLength)))
            if status != .haveData || output.frameLength == 0 { break }
        } while true
        return result
    }
    public func finish() throws -> [Float] {
        let output = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 1024)!
        var error: NSError?
        _ = converter.convert(to: output, error: &error) { _, status in status.pointee = .endOfStream; return nil }
        if let error { throw error }
        return Array(UnsafeBufferPointer(start: output.floatChannelData![0], count: Int(output.frameLength)))
    }
    public func reset() { converter.reset() }
}

package func readAudio(_ url: URL) throws -> [Float] {
    let file = try AVAudioFile(forReading: url)
    let converter = try PCMConverter(inputFormat: file.processingFormat)
    let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 8192)!
    var samples = [Float]()
    while file.framePosition < file.length {
        try file.read(into: buffer)
        guard buffer.frameLength > 0 else { break }
        samples += try converter.convert(buffer)
    }
    samples += try converter.finish()
    return samples
}

extension EDiarizer {
    public func diarize(fileURL: URL, streaming: Bool = true, latency: Latency = .low) throws -> [SpeakerSegment] {
        try diarize(samples: readAudio(fileURL), streaming: streaming, latency: latency)
    }
}
