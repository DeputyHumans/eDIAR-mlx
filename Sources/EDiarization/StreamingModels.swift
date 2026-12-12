import Foundation
import MLX

final class SpeakerCache {
    var cache = MLXArray.zeros([1, 0, 512]), fifo = MLXArray.zeros([1, 0, 512])
    var probabilities = [[Float]]()
    var compressed = false
    let fifoLength: Int, period: Int
    init(offline: Bool = false) { fifoLength = offline ? 40 : 264; period = offline ? 300 : 222 }

    func run(model: NemotronModel, features: MLXArray, central: Int, valid: Int) -> MLXArray {
        let chunk = model.embed(features), c = cache.dim(1), f = fifo.dim(1)
        let combined = concatenated([cache, fifo, chunk], axis: 1)
        let high = model.predict(combined, valid: c + f + (valid + 7) / 8)
        let low = high.reshaped([-1, 8, 8]).mean(axis: 1)
        let values = low.asArray(Float.self)
        var probs = stride(from: 0, to: values.count, by: 8).map { Array(values[$0..<$0 + 8]) }
        for i in (c + f + (valid + 7) / 8)..<probs.count { probs[i] = .init(repeating: 0, count: 8) }
        let output = high[(c + f) * 8..<(c + f) * 8 + central]
        fifo = concatenated([fifo, chunk[0..., 0..<((central + 7) / 8)]], axis: 1)
        if fifo.dim(1) > fifoLength {
            let pop = min(fifo.dim(1), max(period, fifo.dim(1) - fifoLength))
            cache = concatenated([cache, fifo[0..., 0..<pop]], axis: 1)
            probabilities = (compressed ? probabilities : Array(probs.prefix(c))) + Array(probs[c..<c + pop])
            fifo = fifo[0..., pop...]
            if cache.dim(1) > 264 { compress(model.w["silence_embeds"]!); compressed = true }
        }
        eval(output, cache, fifo)
        return output
    }

    private func compress(_ silence: MLXArray) {
        let n = probabilities.count
        var scores = [[Double]](repeating: .init(repeating: -.infinity, count: 8), count: n)
        for t in 0..<n {
            let p = probabilities[t].map(Double.init), complement = p.map { log(max(1 - $0, 0.25)) }
            for s in 0..<8 where p[s] > 0.5 {
                scores[t][s] = log(max(p[s], 0.25)) - complement[s] + complement.reduce(0, +) - log(0.5)
            }
        }
        for s in 0..<8 {
            let positives = scores.filter { $0[s] > 0 }.count
            if positives >= 16 { for t in 0..<n where scores[t][s] <= 0 { scores[t][s] = -.infinity } }
            for t in 264..<max(264, n) { scores[t][s] += 0.05 }
            for (count, boost) in [(24, -2 * log(0.5)), (48, -log(0.5))] {
                let order = (0..<n).sorted { scores[$0][s] == scores[$1][s] ? $0 < $1 : scores[$0][s] > scores[$1][s] }
                for t in order.prefix(count) { scores[t][s] += boost }
            }
        }
        let stride = n + 1
        var ranked = [(Int, Double)]()
        for s in 0..<8 {
            for t in 0..<n { ranked.append((s * stride + t, scores[t][s])) }
            ranked.append((s * stride + n, .infinity))
        }
        ranked.sort { $0.1 == $1.1 ? $0.0 < $1.0 : $0.1 > $1.1 }
        let selected = ranked.prefix(264).map { $0.1 == -.infinity ? stride * 8 : $0.0 }.sorted()
        let indices = selected.map { $0 == stride * 8 ? n : $0 % stride }
        let all = concatenated([cache, silence.reshaped([1, 1, 512])], axis: 1)
        cache = all.take(MLXArray(indices.map(Int32.init)), axis: 1)
        let p = probabilities + [[Float](repeating: 0, count: 8)]
        probabilities = indices.map { p[$0] }
    }
}

final class LiveNemotron {
    let model: NemotronModel, frontend: Frontend, latency: Latency
    let cache = SpeakerCache()
    var audio = [Float](), offset = 0, cursor = 0, first = true
    init(model: NemotronModel, frontend: Frontend, latency: Latency) {
        self.model = model; self.frontend = frontend; self.latency = latency
    }
    func run(_ samples: [Float], last: Bool) -> [[Float]] {
        let features = frontend.nemotron(samples, first: first, last: last)
        let count = features.dim(0)
        guard count > 0 else { return [] }
        let central = last ? count : count - latency.right * 8
        guard central > 0 else { return [] }
        let high = cache.run(model: model, features: features, central: central, valid: count)
        let n = high.dim(0) / 8
        guard n > 0 else { return [] }
        let flat = high[0..<n * 8].reshaped([n, 8, 8]).mean(axis: 1).asArray(Float.self)
        return stride(from: 0, to: flat.count, by: 8).map { Array(flat[$0..<$0 + 8]) }
    }
    func push(_ samples: [Float]) -> [[Float]] {
        audio += samples; var output = [[Float]]()
        while true {
            let start = first ? 0 : cursor * 160 - 256
            let frames = (latency.chunk + latency.right) * 8
            let need = first ? (frames - 1) * 160 + 200 : frames * 160 + 400
            guard offset + audio.count >= start + need else { break }
            output += run(Array(audio[(start - offset)..<(start - offset + need)]), last: false)
            cursor += latency.chunk * 8; first = false
            let drop = cursor * 160 - 256 - offset
            if drop > 0 { audio.removeFirst(drop); offset += drop }
        }
        return output
    }
    func finish() -> [[Float]] {
        if first && audio.count < 1600 { return [] }
        let start = first ? 0 : cursor * 160 - 256
        let segment = Array(audio[max(0, start - offset)...])
        return segment.count < 800 ? [] : run(segment, last: true)
    }
}

final class LiveWeSpeaker {
    let model: WeSpeakerModel, frontend: Frontend
    var audio = [Float](), audioOffset = 0, melCount = 0, melOffset = 0, blocks = 0
    var cumulative = [Double](repeating: 0, count: 80)
    var normalized = [[Float]](repeating: .init(repeating: 0, count: 80), count: 160)
    var features = [MLXArray](), firstFeature: MLXArray?, featureCount = 0, next0 = 0, next9 = 0
    init(model: WeSpeakerModel, frontend: Frontend) { self.model = model; self.frontend = frontend }

    func push(_ samples: [Float], final: Bool = false) -> ([[Float]], [[Float]]) {
        audio += samples
        let total = audioOffset + audio.count, have = total < 512 ? 0 : (total - 512) / 160 + 1
        if have > melCount {
            let start = melCount > 0 ? melCount * 160 - 1 : 0
            let segment = Array(audio[(start - audioOffset)..<((have - 1) * 160 + 512 - audioOffset)])
            var pre = [Float]()
            if melCount == 0 { pre.append(segment[0] * 32768) }
            for i in 1..<segment.count { pre.append((segment[i] - 0.97 * segment[i - 1]) * 32768) }
            let mel = frontend.spectrogram(preemphasized: pre, count: have - melCount, centered: false, speaker: true).asArray(Float.self)
            for t in 0..<(have - melCount) {
                var row = [Float](repeating: 0, count: 80)
                for j in 0..<80 {
                    cumulative[j] += Double(mel[t * 80 + j])
                    row[j] = Float(Double(mel[t * 80 + j]) - cumulative[j] / Double(max(melCount + t + 1, 20)))
                }
                normalized.append(row)
            }
            melCount = have
            let drop = melCount * 160 - 1 - audioOffset
            if drop > 0 { audio.removeFirst(drop); audioOffset += drop }
        }
        var windows = [Float](), batch = 0
        while melCount >= blocks * 32 + 48 || (final && blocks * 32 < melCount) {
            let start = blocks * 32 - melOffset
            for i in start..<start + 208 {
                windows += i < normalized.count ? normalized[i] : [Float](repeating: 0, count: 80)
            }
            blocks += 1; batch += 1
        }
        if batch > 0 {
            let drop = blocks * 32 - melOffset
            normalized.removeFirst(min(drop, normalized.count)); melOffset += drop
            let output = model.features(MLXArray(windows, [batch, 208, 80]))[0..., 20..<24].reshaped([-1, 2560])
            eval(output)
            for i in 0..<output.dim(0) {
                let row = output[i]; if firstFeature == nil { firstFeature = row }
                features.append(row); featureCount += 1
            }
        }
        guard featureCount > 0 else { return ([], []) }
        func pool(_ range: Range<Int>, look: Int) -> [[Float]] {
            if range.isEmpty { return [] }
            let base = featureCount - features.count
            let table = stacked([firstFeature!] + features)
            let indices = range.flatMap { f in
                ((f - (18 - look))...(f + look)).map { frame -> Int32 in
                    let clipped = min(featureCount - 1, max(0, frame))
                    return Int32(clipped == 0 ? 0 : min(features.count, max(0, clipped - base + 1)))
                }
            }
            let x = table.take(MLXArray(indices), axis: 0).reshaped([range.count, 19, 2560])
            let output = model.pool(x).asArray(Float.self)
            return stride(from: 0, to: output.count, by: 256).map { Array(output[$0..<$0 + 256]) }
        }
        let e0 = pool(next0..<featureCount, look: 0); next0 = featureCount
        let end9 = max(next9, final ? featureCount : featureCount - 9)
        let e9 = pool(next9..<end9, look: 9); next9 = end9
        if features.count > 80 { features.removeFirst(features.count - 80) }
        return (e0, e9)
    }
}
