import Foundation
import MLX

/// Optional browser visualization; never participates in speaker decisions.
final class Projector {
    var center = [Float](), components = [[Float]](), mean = [Float](repeating: 0, count: 2), scale: Float = 1
    func fit(_ rows: [[Float]]) {
        guard rows.count >= 12 else { return }
        let matrix = MLXArray(rows.flatMap { $0 }, [rows.count, 256])
        let m = matrix.mean(axis: 0, stream: .cpu)
        let (_, _, vt): (MLXArray, MLXArray, MLXArray) = MLXLinalg.svd(matrix - m, stream: .cpu)
        var c = vt[0..<2]
        if !components.isEmpty {
            let previous = MLXArray(components.flatMap { $0 }, [2, 256])
            let (u, _, v): (MLXArray, MLXArray, MLXArray) = MLXLinalg.svd(matmul(previous, c.T, stream: .cpu), stream: .cpu)
            c = matmul(matmul(u, v, stream: .cpu), c, stream: .cpu)
        }
        let projected = matmul(matrix - m, c.T, stream: .cpu)
        center = m.asArray(Float.self)
        let flat = c.asArray(Float.self); components = [Array(flat[0..<256]), Array(flat[256..<512])]
        mean = projected.mean(axis: 0, stream: .cpu).asArray(Float.self)
        let deviations = sqrt(projected.variance(axis: 0, stream: .cpu)).asArray(Float.self)
        scale = max((deviations.max() ?? 0) * 3.2, 1e-6)
    }
    func project(_ row: [Float]) -> [Float] {
        guard !components.isEmpty else { return [0, 0] }
        let centered = zip(row, center).map(-)
        return (0..<2).map { ((dotF(centered, components[$0]) - mean[$0]) / scale * 1000).rounded() / 1000 }
    }
}
