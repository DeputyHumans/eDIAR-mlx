import Foundation
import MLX
import MLXFFT

final class Frontend {
    let buffers: [String: MLXArray]
    init(_ weights: ModelWeights) { buffers = weights.frontend }

    func spectrogram(preemphasized samples: [Float], count: Int, centered: Bool, speaker: Bool) -> MLXArray {
        let bins = speaker ? 80 : 128
        guard count > 0 else { return MLXArray.zeros([0, bins]) }
        var frames = [Float](repeating: 0, count: count * 512)
        for t in 0..<count {
            let start = t * 160 - (centered ? 256 : 0)
            for j in max(0, -start)..<min(512, samples.count - start) {
                frames[t * 512 + j] = samples[start + j]
            }
        }
        let prefix = speaker ? "wespeaker" : "nemotron"
        let f = MLXArray(frames, [count, 512]) * buffers[prefix + "_window"]!
        let fft = MLXFFT.rfft(f)
        let magnitude = abs(fft)
        let power = magnitude * magnitude
        let mel = matmul(power, buffers[prefix + "_mel"]!.T)
        return speaker ? log(maximum(mel, 1e-10)) : log(mel + Float(pow(2.0, -24)))
    }

    func nemotron(_ samples: [Float], first: Bool, last: Bool) -> MLXArray {
        guard !samples.isEmpty else { return MLXArray.zeros([0, 128]) }
        var pre = samples
        for i in 1..<samples.count { pre[i] = samples[i] - 0.97 * samples[i - 1] }
        if last && !first { pre += [Float](repeating: 0, count: 96) }
        let count = first ? pre.count / 160 : max(0, (pre.count - 512) / 160 + 1)
        return spectrogram(preemphasized: pre, count: count, centered: first, speaker: false)
    }

    func wespeaker(_ samples: [Float]) -> MLXArray {
        guard samples.count >= 512 else { return MLXArray.zeros([0, 80]) }
        var pre = samples
        for i in 1..<samples.count { pre[i] = samples[i] - 0.97 * samples[i - 1] }
        pre = pre.map { $0 * 32768 }
        return spectrogram(preemphasized: pre, count: (pre.count - 512) / 160 + 1, centered: false, speaker: true)
    }
}
