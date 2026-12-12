// Swift port of the official e-means recipe (Meta, MIT) and eDIAR slot conditioning (Apache-2.0).
import Foundation
import Accelerate

func dot(_ a: [Double], _ b: [Double]) -> Double {
    a.withUnsafeBufferPointer { ap in b.withUnsafeBufferPointer { bp in
        cblas_ddot(Int32(a.count), ap.baseAddress!, 1, bp.baseAddress!, 1)
    } }
}
func dotF(_ a: [Float], _ b: [Float]) -> Float {
    a.withUnsafeBufferPointer { ap in b.withUnsafeBufferPointer { bp in
        cblas_sdot(Int32(a.count), ap.baseAddress!, 1, bp.baseAddress!, 1)
    } }
}
func unit(_ x: [Double]) -> [Double] {
    let n = sqrt(dot(x, x)) + 1e-12; return x.map { $0 / n }
}
func average(_ rows: [[Double]]) -> [Double] {
    guard let first = rows.first else { return [] }
    var s = [Double](repeating: 0, count: first.count)
    for row in rows { for j in s.indices { s[j] += row[j] } }
    return s.map { $0 / Double(rows.count) }
}
func argmax<T: Comparable>(_ values: [T]) -> Int {
    var best = 0
    for i in values.indices.dropFirst() { if values[i] > values[best] { best = i } }
    return best
}

/// NumPy RandomState's MT19937, rk_interval and random_sample. No process-global RNG.
struct NumpyRandom {
    private var state: [UInt32]
    private var index = 624
    init(seed: UInt32) {
        state = [UInt32](repeating: 0, count: 624); state[0] = seed
        for i in 1..<624 { state[i] = 1812433253 &* (state[i - 1] ^ (state[i - 1] >> 30)) &+ UInt32(i) }
    }
    mutating func next() -> UInt32 {
        if index == 624 {
            for i in 0..<624 {
                let y = (state[i] & 0x80000000) | (state[(i + 1) % 624] & 0x7fffffff)
                state[i] = state[(i + 397) % 624] ^ (y >> 1) ^ (y & 1 == 0 ? 0 : 0x9908b0df)
            }
            index = 0
        }
        var y = state[index]; index += 1
        y ^= y >> 11; y ^= (y << 7) & 0x9d2c5680; y ^= (y << 15) & 0xefc60000; y ^= y >> 18
        return y
    }
    mutating func uniform() -> Double {
        let a = next() >> 5, b = next() >> 6
        return (Double(a) * 67108864 + Double(b)) / 9007199254740992
    }
    mutating func interval(_ maximum: UInt32) -> Int {
        var mask = maximum
        mask |= mask >> 1; mask |= mask >> 2; mask |= mask >> 4; mask |= mask >> 8; mask |= mask >> 16
        var value = next() & mask
        while value > maximum { value = next() & mask }
        return Int(value)
    }
    mutating func permutation(_ n: Int) -> [Int] {
        var p = Array(0..<n)
        if n > 1 { for i in stride(from: n - 1, through: 1, by: -1) { p.swapAt(i, interval(UInt32(i))) } }
        return p
    }
}

func sphericalNormalize(_ x: [Float]) -> [Float] {
    let m = x.map { abs($0) }.max() ?? 0
    guard m > 0 else { return x }
    let scaled = x.map { $0 / m }, norm = sqrt(dotF(scaled, scaled))
    return norm > 0 ? scaled.map { $0 / norm } : scaled
}

func officialEMeans(_ x: [[Float]], k: Int, seed: UInt32 = 42) -> [[Float]] {
    let n = x.count, d = x[0].count, epochs = 5
    func powerRound(_ v: Double) -> Int {
        if v <= 1 { return 1 }
        let lo = pow(2.0, floor(log2(v))); return Int(v / lo < (2 * lo) / v ? lo : 2 * lo)
    }
    let coef = d <= 16 ? 0.00439175 : 0.035134
    let raw = coef * pow(Double(k), 0.134749) * pow(Double(n), 0.876473) * pow(5, 0.813344)
    let batch = max(1, min(powerRound(raw), d <= 16 ? n / 2 : powerRound(Double(n) / 2), n))
    let a0 = min(1, max(1e-4, 0.8244 * pow(Double(k), -0.4617) * pow(Double(batch), 0.9003) * pow(Double(n), -0.4498) * pow(5, -0.1057)))
    let steps = epochs * ((n + batch - 1) / batch)
    var random = NumpyRandom(seed: seed)
    var centers = (n == k ? Array(0..<n) : Array(random.permutation(n).prefix(k))).map { sphericalNormalize(x[$0]) }
    var usage = [Float](repeating: 1 / 65536, count: k)
    var splitRandom = NumpyRandom(seed: seed), step = 0
    var closing = [[Float]](), closingCounts = [Float]()
    for epoch in 0..<epochs {
        var rng = NumpyRandom(seed: seed &* 1000003 &+ UInt32(epoch))
        let order = rng.permutation(n)
        closing = .init(repeating: .init(repeating: 0, count: d), count: k)
        closingCounts = .init(repeating: 0, count: k)
        for begin in stride(from: 0, to: n, by: batch) {
            let directions = centers.map(sphericalNormalize)
            var sums = [[Float]](repeating: .init(repeating: 0, count: d), count: k)
            var counts = [Float](repeating: 0, count: k)
            for r in order[begin..<min(begin + batch, n)] {
                let c = argmax(directions.map { dotF(x[r], $0) }); counts[c] += 1
                for j in 0..<d { sums[c][j] += x[r][j] }
            }
            let ad = a0 * (0.1 + 0.9 * 0.5 * (1 + cos(.pi * Double(step) / Double(steps))))
            let a = Float(ad), decay = Float(1 - ad)
            for c in 0..<k {
                closingCounts[c] += counts[c]
                for j in 0..<d { closing[c][j] += sums[c][j] }
                if a != 1 { usage[c] *= decay }
                if counts[c] > 0 {
                    let mass = (a == 1 ? 0 : usage[c]) + a * counts[c]
                    let weight = a * counts[c] / mass
                    for j in 0..<d {
                        let mean = sums[c][j] / counts[c]
                        centers[c][j] = weight == 1 ? mean : centers[c][j] + weight * (mean - centers[c][j])
                    }
                    usage[c] = mass
                }
            }
            step += 1
            if step % 5 == 0 && d > 2 {
                let threshold = usage.reduce(Float(0), +) * 0.1 / Float(k)
                let targets = (0..<k).filter { usage[$0] < threshold }
                let donors = (0..<k).filter { usage[$0] >= threshold && usage[$0] > 0 }
                let count = min(targets.count, donors.count)
                if count > 0 {
                    let uniforms = (0..<k).map { _ in max(splitRandom.uniform(), Double.leastNormalMagnitude) }
                    let ranked = donors.sorted {
                        Double(log(usage[$0])) - log(-log(uniforms[$0])) > Double(log(usage[$1])) - log(-log(uniforms[$1]))
                    }
                    for i in 0..<count {
                        let donor = ranked[i], child = targets[i], base = centers[donor]
                        for j in 0..<d {
                            let offset: Float = j % 2 == 0 ? 1e-4 : -1e-4
                            centers[donor][j] = base[j] * (1 - offset); centers[child][j] = base[j] * (1 + offset)
                        }
                        if centers[child] == centers[donor] { centers[child][0] = centers[child][0].nextUp }
                        usage[donor] /= 2; usage[child] = usage[donor]
                    }
                }
            }
        }
    }
    return (0..<k).map { c in sphericalNormalize(closingCounts[c] > 0 ? closing[c].map { $0 / closingCounts[c] } : centers[c]) }
}

struct ClusterFit {
    var frames: [[Int]]
    var centers: [[Double]]
    var tags: [Int]
    var saturated: Bool
}

func slotClustering(_ embeddings: [[Float]], _ probabilities: [[Float]], forceSaturated: Bool = false, streaming: Bool = true) -> ClusterFit {
    let n = probabilities.count
    guard n > 0 else { return .init(frames: [], centers: [], tags: [], saturated: false) }
    let e = embeddings.map { $0.map(Double.init) }, p = probabilities.map { $0.map(Double.init) }
    var active = p.map { $0.map { $0 > 0.55 } }
    let used = (0..<8).filter { s in active.filter { $0[s] }.count >= 25 }.count
    let saturated = used >= 8 || forceSaturated
    var rescued = [Bool](repeating: false, count: n)
    for t in 0..<n where !active[t].contains(true) && p[t].max()! > (saturated ? 0.15 : 0.4) {
        active[t][argmax(p[t])] = true; rescued[t] = true
    }
    var centers = [[Double]](), tags = [Int]()
    for s in 0..<8 {
        let all = (0..<n).filter { active[$0][s] }
        let solo = all.filter { active[$0].filter { $0 }.count == 1 }
        if solo.count < 25 {
            if all.count >= 4 { centers.append(unit(average(all.map { e[$0] }))); tags.append(s) }
            continue
        }
        let x = solo.map { e[$0] }
        var best = [unit(average(x))]
        if saturated {
            let threshold = max(25, 0.03 * Double(x.count))
            for k in 2...4 {
                var candidate: (Double, [[Double]])?
                for r in 0..<(streaming ? 1 : 3) {
                    let c = officialEMeans(x.map { $0.map(Float.init) }, k: k, seed: UInt32(42 + r)).map { unit($0.map(Double.init)) }
                    let sims = x.map { row in c.map { dot(row, $0) } }
                    let labels = sims.map(argmax), counts = (0..<k).map { j in labels.filter { $0 == j }.count }
                    var separated = true
                    for a in 0..<k { for b in (a + 1)..<k { if dot(c[a], c[b]) >= 0.6 { separated = false } } }
                    if Double(counts.min()!) >= threshold && separated {
                        let mse = sims.map { 1 - $0.max()! }.reduce(0, +) / Double(x.count)
                        if candidate == nil || mse < candidate!.0 { candidate = (mse, c) }
                    }
                }
                guard let candidate else { break }; best = candidate.1
            }
        }
        centers += best; tags += .init(repeating: s, count: best.count)
    }
    if centers.isEmpty {
        let counts = (0..<8).map { s in active.filter { $0[s] }.count }
        guard counts.max()! > 0 else { return .init(frames: .init(repeating: [], count: n), centers: [], tags: [], saturated: used >= 8) }
        let s = argmax(counts); centers = [unit(average((0..<n).filter { active[$0][s] }.map { e[$0] }))]; tags = [s]
    }
    var label = Array(centers.indices)
    if !streaming {
        while true {
            let groups = Dictionary(grouping: Array(centers.indices), by: { label[$0] }), keys = Set(label).sorted()
            var best = 0.62, pair: (Int, Int)?
            for ai in keys.indices { for bi in keys.indices where bi > ai {
                let a = keys[ai], b = keys[bi], sa = Set(groups[a]!.map { tags[$0] }), sb = Set(groups[b]!.map { tags[$0] })
                if !sa.isDisjoint(with: sb) { continue }
                var allowed = true
                for s in sa { for t in sb {
                    let ns = active.filter { $0[s] }.count, nt = active.filter { $0[t] }.count
                    let both = active.filter { $0[s] && $0[t] }.count
                    if Double(both) / (Double(min(ns, nt)) + 1e-9) > 0.12 { allowed = false }
                } }
                let similarity = dot(unit(average(groups[a]!.map { centers[$0] })), unit(average(groups[b]!.map { centers[$0] })))
                if allowed && similarity > best { best = similarity; pair = (a, b) }
            } }
            guard let (a, b) = pair else { break }
            label = label.map { $0 == b ? a : $0 }
        }
    }
    var frames = [[Int]](repeating: [], count: n)
    for s in 0..<8 {
        let times = (0..<n).filter { active[$0][s] }
        if times.isEmpty { continue }
        var candidates = centers.indices.filter { tags[$0] == s }; let valid = !candidates.isEmpty
        if !valid { candidates = Array(centers.indices) }
        let raw = times.map { t in candidates.map { dot(e[t], centers[$0]) } }
        var smoothed = raw
        if candidates.count > 1 {
            for i in times.indices { for j in candidates.indices {
                smoothed[i][j] = (max(0, i - 2)..<min(times.count, i + 3)).reduce(0) { $0 + raw[$1][j] } / 5
            } }
        }
        let weak = valid ? 0 : argmax(centers.map { dot(unit(average(times.map { e[$0] })), $0) })
        for i in times.indices {
            let t = times[i], best = valid ? candidates[argmax(smoothed[i])] : weak
            if !valid || !rescued[t] || raw[i].max()! >= (saturated ? 0.5 : 0.55) { frames[t].append(label[best]) }
        }
    }
    var counts: [Int: Int] = [:]
    for f in frames { for l in Set(f) { counts[l, default: 0] += 1 } }
    let keep = counts.keys.filter { counts[$0]! >= 4 }.sorted()
    if !keep.isEmpty && keep.count < counts.count {
        let lc = counts.keys.reduce(into: [Int: [Double]]()) { out, l in out[l] = unit(average(centers.indices.filter { label[$0] == l }.map { centers[$0] })) }
        let mapping = counts.keys.reduce(into: [Int: Int]()) { out, l in out[l] = keep.contains(l) ? l : keep[argmax(keep.map { dot(lc[l]!, lc[$0]!) })] }
        frames = frames.map { Set($0.map { mapping[$0]! }).sorted() }
    }
    return .init(frames: frames, centers: centers, tags: tags, saturated: used >= 8)
}

/// Rectangular minimum-cost assignment, matching scipy.optimize.linear_sum_assignment.
func assignment(_ costs: [[Double]]) -> [(Int, Int)] {
    guard let first = costs.first, !first.isEmpty else { return [] }
    if costs.count > first.count {
        return assignment(first.indices.map { j in costs.map { $0[j] } }).map { ($0.1, $0.0) }.sorted { $0.0 < $1.0 }
    }
    let n = costs.count, m = first.count
    var u = [Double](repeating: 0, count: n + 1), v = [Double](repeating: 0, count: m + 1)
    var p = [Int](repeating: 0, count: m + 1), way = p
    for i in 1...n {
        p[0] = i; var j0 = 0
        var distance = [Double](repeating: .infinity, count: m + 1), used = [Bool](repeating: false, count: m + 1)
        repeat {
            used[j0] = true; let i0 = p[j0]; var delta = Double.infinity, j1 = 0
            for j in 1...m where !used[j] {
                let cur = costs[i0 - 1][j - 1] - u[i0] - v[j]
                if cur < distance[j] { distance[j] = cur; way[j] = j0 }
                if distance[j] < delta { delta = distance[j]; j1 = j }
            }
            for j in 0...m { if used[j] { u[p[j]] += delta; v[j] -= delta } else { distance[j] -= delta } }
            j0 = j1
        } while p[j0] != 0
        repeat { let j1 = way[j0]; p[j0] = p[j1]; j0 = j1 } while j0 != 0
    }
    return (1...m).filter { p[$0] != 0 }.map { (p[$0] - 1, $0 - 1) }.sorted { $0.0 < $1.0 }
}
