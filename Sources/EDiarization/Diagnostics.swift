import Foundation
import MLX

package enum Diagnostics {
    package static func run(models: URL, fixtures: URL) throws {
        let weights = try ModelWeights(directory: models), input = try loadArrays(url: fixtures.appendingPathComponent("input.safetensors"))
        let frontend = Frontend(weights), nem = NemotronModel(weights), wes = WeSpeakerModel(weights)
        let audio = input["audio"]!.asArray(Float.self)
        var result = [String: MLXArray]()
        for (name, first, last) in [("first", true, false), ("later", false, false), ("final", false, true)] {
            result[name + "_features"] = frontend.nemotron(audio, first: first, last: last)
            let f = input[name + "_features"]!
            result[name + "_probabilities"] = SpeakerCache().run(model: nem, features: f, central: f.dim(0), valid: f.dim(0))
        }
        result["mel"] = frontend.wespeaker(audio)
        result["resnet_features"] = wes.features(input["mel"]![.newAxis])
        result["pool_embeddings"] = wes.pool(input["pool_windows"]!)
        let live = LiveWeSpeaker(model: wes, frontend: frontend)
        var a = [[Float]](), b = [[Float]]()
        for start in stride(from: 0, to: audio.count, by: 1600) {
            let (x, y) = live.push(Array(audio[start..<min(audio.count, start + 1600)])); a += x; b += y
        }
        let (x, y) = live.push([], final: true); a += x; b += y
        result["causal_embeddings"] = MLXArray(a.flatMap { $0 }, [a.count, 256])
        result["centered_embeddings"] = MLXArray(b.flatMap { $0 }, [b.count, 256])
        try save(arrays: result, url: fixtures.appendingPathComponent("native.safetensors"))
        let data = try JSONSerialization.jsonObject(with: Data(contentsOf: fixtures.appendingPathComponent("clustering.json"))) as! [String: Any]
        let cases = data["emeans"] as! [[String: Any]]
        var results = [[[Float]]]()
        for c in cases { results.append(officialEMeans((c["input"] as! [[Double]]).map { $0.map(Float.init) }, k: c["k"] as! Int)) }
        let e = (data["embeddings"] as! [[Double]]).map { $0.map(Float.init) }
        let p = (data["probabilities"] as! [[Double]]).map { $0.map(Float.init) }
        let fit = slotClustering(e, p)
        var r1 = NumpyRandom(seed: 42), r2 = NumpyRandom(seed: 42)
        let output: [String: Any] = ["centers": results, "labels": fit.frames,
                                   "random_permutation": r1.permutation(100), "random_uniform": (0..<20).map { _ in r2.uniform() }]
        try JSONSerialization.data(withJSONObject: output).write(to: fixtures.appendingPathComponent("native-clustering.json"))
    }
}
