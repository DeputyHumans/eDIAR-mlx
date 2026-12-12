import EDiarization
import Foundation
import MLX

@_cdecl("ediar_abi_version")
public func ediarABIVersion() -> Int32 { 1 }

@_cdecl("ediar_set_metallib")
public func ediarSetMetallib(_ path: UnsafePointer<CChar>?) -> Int32 {
    guard let path else { return -1 }
    let url = URL(fileURLWithPath: String(cString: path))
    guard FileManager.default.isReadableFile(atPath: url.path) else { return -1 }
    GPU.metallib = url
    return 0
}

private final class ResultBox<T: Sendable>: @unchecked Sendable {
    let semaphore = DispatchSemaphore(value: 0)
    var result: Result<T, Error>?
}
private func blocking<T: Sendable>(_ operation: @escaping @Sendable () async throws -> T) throws -> T {
    let box = ResultBox<T>()
    Task.detached {
        do { box.result = .success(try await operation()) } catch { box.result = .failure(error) }
        box.semaphore.signal()
    }
    box.semaphore.wait()
    return try box.result!.get()
}
private final class EngineHandle: @unchecked Sendable {
    let engine: EDiarizer
    let lock = NSLock()
    // Access is serialized by lock held across the blocking request.
    var sessions: [String: DiarizationSession] = [:]
    init(_ engine: EDiarizer) { self.engine = engine }
}
private struct Command: Decodable, Sendable {
    let operation: String
    var session: String?
    var latency: Latency?
    var streaming: Bool?
    var windowSeconds: Double?
    var revisionSeconds: Double?
    var includeProjection: Bool?
}
private struct Failure: Encodable { let error: String }
private func encoded<T: Encodable>(_ value: T) throws -> String {
    String(decoding: try JSONEncoder().encode(value), as: UTF8.self)
}
private func failure(_ error: Error) -> UnsafeMutablePointer<CChar>? {
    strdup((try? encoded(Failure(error: error.localizedDescription))) ?? "{\"error\":\"Native operation failed\"}")
}

/// On failure, returns nil and writes an owned JSON error string to errorOut.
@_cdecl("ediar_open")
public func ediarOpen(_ directory: UnsafePointer<CChar>?, _ errorOut: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?) -> UnsafeMutableRawPointer? {
    do {
        guard let directory else { throw DiarizationError.invalidInput("Model directory is required.") }
        let engine = try EDiarizer(modelDirectory: URL(fileURLWithPath: String(cString: directory)))
        return Unmanaged.passRetained(EngineHandle(engine)).toOpaque()
    } catch { errorOut?.pointee = failure(error); return nil }
}

/// Requests and close must not race. Returned strings are released with ediar_string_free.
@_cdecl("ediar_request")
public func ediarRequest(_ handle: UnsafeMutableRawPointer?, _ request: UnsafePointer<CChar>?, _ pcm: UnsafePointer<Float>?, _ count: Int64) -> UnsafeMutablePointer<CChar>? {
    do {
        guard let handle, let request, count >= 0, count <= Int64(Int.max), count == 0 || pcm != nil else {
            throw DiarizationError.invalidInput("Invalid native request arguments.")
        }
        let owner = Unmanaged<EngineHandle>.fromOpaque(handle).takeUnretainedValue()
        owner.lock.lock(); defer { owner.lock.unlock() }
        let command = try JSONDecoder().decode(Command.self, from: Data(String(cString: request).utf8))
        let samples = count == 0 ? [] : Array(UnsafeBufferPointer(start: pcm, count: Int(count)))
        let response = try blocking {
            switch command.operation {
            case "diarize":
                return try encoded(await owner.engine.diarize(samples: samples, streaming: command.streaming ?? true, latency: command.latency ?? .low))
            case "session":
                var configuration = DiarizationConfiguration()
                configuration.latency = command.latency ?? .low
                configuration.windowSeconds = command.windowSeconds ?? 90
                configuration.revisionSeconds = command.revisionSeconds ?? 10
                configuration.includeProjection = command.includeProjection ?? false
                let session = try await owner.engine.makeSession(configuration: configuration)
                let key = UUID().uuidString; owner.sessions[key] = session
                return try encoded(["session": key])
            case "feed", "finish", "segments", "metrics", "reset", "cancel":
                guard let key = command.session, let session = owner.sessions[key] else { throw DiarizationError.cancelled }
                switch command.operation {
                case "feed": return try encoded(await session.feed(samples))
                case "finish": return try encoded(await session.finish())
                case "metrics": return try encoded(await session.metrics())
                case "segments": return try encoded(await session.segments())
                case "reset": try await session.reset(); return "{}"
                default: await session.cancel(); owner.sessions[key] = nil; return "{}"
                }
            default: throw DiarizationError.invalidInput("Unknown operation: \(command.operation)")
            }
        }
        return strdup(response)
    } catch { return failure(error) }
}

@_cdecl("ediar_close")
public func ediarClose(_ handle: UnsafeMutableRawPointer?) {
    if let handle { Unmanaged<EngineHandle>.fromOpaque(handle).release() }
}
@_cdecl("ediar_string_free")
public func ediarStringFree(_ string: UnsafeMutablePointer<CChar>?) { free(string) }
