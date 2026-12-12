// Model equations ported from eDIAR's Apache-2.0 Nemotron and WeSpeaker references.
import Foundation
import CryptoKit
import MLX
import MLXNN
import EDiarizationPrecision

final class ModelWeights {
    let nem: [String: MLXArray]
    let wes: [String: MLXArray]
    let frontend: [String: MLXArray]
    init(directory: URL) throws {
        // MLX's full-precision setting is process-wide. Set its runtime API rather
        // than an environment variable (which might already have been cached).
        ediar_full_precision()
        let manifest = try JSONSerialization.jsonObject(with: Data(contentsOf: directory.appendingPathComponent("manifest.json"))) as? [String: Any]
        guard let manifest, manifest["format_version"] as? Int == 1,
              manifest["dtype"] as? String == "float32", manifest["sample_rate"] as? Int == 16000,
              let hashes = manifest["sha256"] as? [String: String],
              let shapes = manifest["weights"] as? [String: [String: [Int]]] else {
            throw DiarizationError.invalidModel("Unsupported model manifest; run tools/convert_models.py.")
        }
        for file in ["nemotron.safetensors", "wespeaker.safetensors", "frontend.safetensors"] {
            let data = try Data(contentsOf: directory.appendingPathComponent(file), options: .mappedIfSafe)
            let hash = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
            guard hash == hashes[file] else { throw DiarizationError.invalidModel("Checksum mismatch: \(file)") }
        }
        nem = try loadArrays(url: directory.appendingPathComponent("nemotron.safetensors"))
        wes = try loadArrays(url: directory.appendingPathComponent("wespeaker.safetensors"))
        frontend = try loadArrays(url: directory.appendingPathComponent("frontend.safetensors"))
        for (name, weights) in [("nemotron", nem), ("wespeaker", wes)] {
            guard let expected = shapes[name], Set(expected.keys) == Set(weights.keys),
                  expected.allSatisfy({ weights[$0.key]?.shape == $0.value }) else {
                throw DiarizationError.invalidModel("Weight names or shapes do not match manifest: \(name)")
            }
        }
        // Architectural validation is independent of the supplied manifest.
        var expected: [String: [Int]] = [
            "model.audio_tower.embedder.projection.weight": [512, 1024],
            "model.proj.weight": [192, 512], "model.proj.bias": [192],
            "model.upsampler.conv.weight": [1536, 3, 192], "model.upsampler.conv.bias": [1536],
            "classifier.dense.weight": [192, 192], "classifier.dense.bias": [192],
            "classifier.out_proj.weight": [8, 192], "classifier.out_proj.bias": [8], "silence_embeds": [512],
        ]
        func norm(_ prefix: String) { expected[prefix + ".weight"] = [512]; expected[prefix + ".bias"] = [512] }
        norm("model.audio_tower.input_layer_norm"); norm("model.audio_tower.layer_norm")
        for i in 0..<31 {
            let p = "model.audio_tower.layers.\(i)"
            norm(p + ".layer_norm1"); norm(p + ".layer_norm2")
            for key in ["q_proj", "k_proj", "v_proj", "o_proj"] { expected[p + ".self_attn.\(key).weight"] = [512, 512] }
            expected[p + ".self_attn.o_proj.bias"] = [512]
            expected[p + ".mlp.fc1.weight"] = [2048, 512]; expected[p + ".mlp.fc1.bias"] = [2048]
            expected[p + ".mlp.fc2.weight"] = [512, 2048]; expected[p + ".mlp.fc2.bias"] = [512]
        }
        guard Set(nem.keys) == Set(expected.keys), expected.allSatisfy({ nem[$0.key]?.shape == $0.value }) else {
            throw DiarizationError.invalidModel("Nemotron checkpoint does not match the supported architecture.")
        }
        var resShapes: [String: [Int]] = [:]
        func conv(_ p: String, _ input: Int, _ output: Int, _ kernel: Int, _ bn: String) {
            resShapes[p + ".weight"] = [output, kernel, kernel, input]
            for k in ["weight", "bias", "running_mean", "running_var"] { resShapes[bn + "." + k] = [output] }
        }
        conv("conv1", 1, 32, 3, "bn1")
        var input = 32
        for (stage, blocks) in [3, 4, 6, 3].enumerated() {
            let output = 32 << stage
            for b in 0..<blocks {
                let p = "layer\(stage + 1).\(b)"
                conv(p + ".conv1", input, output, 3, p + ".bn1")
                conv(p + ".conv2", output, output, 3, p + ".bn2")
                if input != output { conv(p + ".shortcut.0", input, output, 1, p + ".shortcut.1") }
                input = output
            }
        }
        resShapes["seg_1.weight"] = [256, 5120]; resShapes["seg_1.bias"] = [256]
        guard Set(wes.keys) == Set(resShapes.keys), resShapes.allSatisfy({ wes[$0.key]?.shape == $0.value }),
              frontend["nemotron_mel"]?.shape == [128, 257], frontend["wespeaker_mel"]?.shape == [80, 257],
              frontend["nemotron_window"]?.shape == [512], frontend["wespeaker_window"]?.shape == [512] else {
            throw DiarizationError.invalidModel("WeSpeaker or preprocessing buffers do not match the supported architecture.")
        }
        guard (Array(nem.values) + Array(wes.values) + Array(frontend.values)).allSatisfy({ $0.dtype == .float32 }) else {
            throw DiarizationError.invalidModel("Only validated float32 checkpoints are supported.")
        }
        eval(Array(nem.values) + Array(wes.values) + Array(frontend.values))
    }
}

func linear(_ x: MLXArray, _ prefix: String, _ w: [String: MLXArray]) -> MLXArray {
    let y = matmul(x, w[prefix + ".weight"]!.T)
    if let bias = w[prefix + ".bias"] { return y + bias }
    return y
}

final class NemotronModel {
    let w: [String: MLXArray]
    init(_ weights: ModelWeights) { w = weights.nem }
    func embed(_ features: MLXArray) -> MLXArray {
        let n = features.dim(0), extra = (8 - n % 8) % 8
        let f = extra == 0 ? features : concatenated([features, MLXArray.zeros([extra, 128])], axis: 0)
        return linear(f.reshaped([1, -1, 1024]), "model.audio_tower.embedder.projection", w)
    }
    func norm(_ x: MLXArray, _ p: String) -> MLXArray {
        MLXFast.layerNorm(x, weight: w[p + ".weight"], bias: w[p + ".bias"], eps: 1e-5)
    }
    func predict(_ embeddings: MLXArray, valid: Int) -> MLXArray {
        let n = embeddings.dim(1)
        let position = MLXArray((0..<n).map(Float.init)).reshaped([n, 1])
        let inv = MLXArray((0..<32).map { pow(Float(10000), -Float($0 * 2) / 64) }).reshaped([1, 32])
        let phase = matmul(position, inv)
        let c = concatenated([cos(phase), cos(phase)], axis: -1)[.newAxis, .newAxis]
        let s = concatenated([sin(phase), sin(phase)], axis: -1)[.newAxis, .newAxis]
        let mask = MLXArray((0..<n).map { $0 < valid }).reshaped([1, 1, 1, n])
        func rope(_ x: MLXArray) -> MLXArray {
            x * c + concatenated([-x[.ellipsis, 32..<64], x[.ellipsis, 0..<32]], axis: -1) * s
        }
        var x = norm(embeddings, "model.audio_tower.input_layer_norm")
        for i in 0..<31 {
            let p = "model.audio_tower.layers.\(i)"
            let y = norm(x, p + ".layer_norm1")
            func project(_ name: String) -> MLXArray {
                linear(y, p + ".self_attn." + name, w).reshaped([1, n, 8, 64]).transposed(0, 2, 1, 3)
            }
            let attention = MLXFast.scaledDotProductAttention(
                queries: rope(project("q_proj")), keys: rope(project("k_proj")), values: project("v_proj"),
                scale: 0.125, mask: mask).transposed(0, 2, 1, 3).reshaped([1, n, 512])
            x = x + linear(attention, p + ".self_attn.o_proj", w)
            let h = linear(norm(x, p + ".layer_norm2"), p + ".mlp.fc1", w)
            let g = 0.5 * h * (1 + erf(h / sqrt(Float(2))))
            x = x + linear(g, p + ".mlp.fc2", w)
        }
        x = linear(norm(x, "model.audio_tower.layer_norm"), "model.proj", w)
        x = conv1d(x, w["model.upsampler.conv.weight"]!, padding: 1) + w["model.upsampler.conv.bias"]!
        x = x.reshaped([1, n * 8, 192])
        x = linear(maximum(x, 0), "classifier.dense", w)
        return sigmoid(linear(maximum(x, 0), "classifier.out_proj", w))[0]
    }
}

final class WeSpeakerModel {
    let w: [String: MLXArray]
    init(_ weights: ModelWeights) { w = weights.wes }
    func bn(_ x: MLXArray, _ p: String) -> MLXArray {
        (x - w[p + ".running_mean"]!) * rsqrt(w[p + ".running_var"]! + 1e-5) * w[p + ".weight"]! + w[p + ".bias"]!
    }
    // Input B,T,80. Output B,T/8,2560 in the reference channel-major/frequency-major order.
    func features(_ mel: MLXArray) -> MLXArray {
        var x = mel.transposed(0, 2, 1)[.ellipsis, .newAxis]
        x = maximum(bn(conv2d(x, w["conv1.weight"]!, padding: 1), "bn1"), 0)
        for (stage, count) in [3, 4, 6, 3].enumerated() {
            for b in 0..<count {
                let p = "layer\(stage + 1).\(b)"
                let stride = stage > 0 && b == 0 ? 2 : 1
                var y = maximum(bn(conv2d(x, w[p + ".conv1.weight"]!, stride: .init(stride), padding: 1), p + ".bn1"), 0)
                y = bn(conv2d(y, w[p + ".conv2.weight"]!, padding: 1), p + ".bn2")
                let residual = stride == 1 ? x : bn(conv2d(x, w[p + ".shortcut.0.weight"]!, stride: 2), p + ".shortcut.1")
                x = maximum(y + residual, 0)
            }
        }
        return x.transposed(0, 2, 3, 1).reshaped([x.dim(0), x.dim(2), 2560])
    }
    func pool(_ windows: MLXArray) -> MLXArray {
        let stats = concatenated([windows.mean(axis: 1), sqrt(windows.variance(axis: 1, ddof: 1) + 1e-7)], axis: -1)
        let x = linear(stats, "seg_1", w)
        return x / maximum(sqrt((x * x).sum(axis: -1, keepDims: true)), 1e-12)
    }
}
