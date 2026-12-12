# Embedding in a macOS app

`EDiarization` is an ordinary source Swift Package. Its two neural networks execute with MLX on Metal, and clustering uses native Swift/Accelerate. It has no runtime Python, subprocess, network or server dependency. The deployment target is macOS 15, arm64; the pinned MLX Swift version is 0.33.1 and the manifest requires Swift 6.3.

## Build and resource layout

Add `https://github.com/DeputyHumans/eDIAR-mlx` to Xcode and link the `EDiarization` product. Xcode compiles and embeds MLX's `mlx-swift_Cmlx.bundle` containing `default.metallib`. Use Xcode / `xcodebuild` for distributable applications so the Metal resources are produced and copied. See [MLX Swift's build guidance](https://github.com/ml-explore/mlx-swift/blob/0.33.1/README.md).

Convert once with `tools/convert_models.py`, then preserve this directory in your app's resources:

```text
MyApp.app/Contents/Resources/
  mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib
  Models/
    manifest.json
    nemotron.safetensors
    wespeaker.safetensors
    frontend.safetensors
    NOTICE.txt
```

Weights can also live in Application Support after your app downloads/installs them. The SDK only reads local files. It checks checksums, architecture, tensor names, shapes and FP32 dtype and throws on mismatch. Keep the source model notices/licenses when shipping these assets. No model weights are in the repository or wheel.

Avoid linking a second static copy of MLX through another framework. Resolve MLX once in the host's Swift Package graph. The Python wheel embeds a separate native runtime for Python use; a Swift app should link the Swift product directly.

`tools/bundle_demo.sh --with-models` builds the sample executable, copies resources and ad-hoc signs a standalone `.app`. The sample requests microphone permission and has sandbox entitlements for audio input and user-selected read-only files. It has no network entitlement. Add `NSMicrophoneUsageDescription` and appropriate entitlements to your own app. Replace ad-hoc signing with your distribution signing/notarization workflow.

## API and concurrency

```swift
let engine = try EDiarizer(modelDirectory: modelsURL)
var config = DiarizationConfiguration()
config.latency = .veryLow
config.includeProjection = true // Optional browser-style visualization coordinates
let session = try await engine.makeSession(configuration: config)
for chunk in orderedMono16kChunks {
    let updates = try await session.feed(chunk)
    // Apply newFrames, then revisions, using absolute frame indices.
}
let lastUpdates = try await session.finish()
let segments = try await session.segments()
let metrics = try await session.metrics()
await session.cancel()
```

`EDiarizer` is an actor. Its synchronous initializer validates and loads the weights; construct it off the main thread (for example in `Task.detached`, as the sample does). It owns immutable weights and isolates every session's mutable model, cache, clustering and speaker-ID state. Its inference operations contain no suspension while touching MLX arrays. Session objects are Sendable handles, not separate models. Multiple sessions share weights and run serially per engine. Keep one engine per workload to avoid duplicating weights. Feed each session from one ordered producer; concurrent callers are serialized but their input order is the caller's responsibility.

Inference explicitly scopes MLX operations to the GPU, even if a host uses a CPU default. Inputs are copied; caller buffers can be reused after `feed` returns. A large feed is internally divided into 100 ms blocks, preserving results across transport chunk boundaries. `finish` is idempotent; feed after finish throws until `reset`. Reset clears the session's model caches, labels and speaker registry. `cancel` releases session state. Dropping a session also schedules release, but explicit cancellation gives deterministic lifecycle control. Cancellation takes effect between synchronous inference requests, not midway through a Metal operation.

Each `DiarizationUpdate` reports:

- `newFrames`: previously unseen 80 ms frames with zero or more speaker IDs.
- `revisions`: replacements for previously emitted labels within the revision horizon.
- `committedThroughFrame`: an exclusive boundary; earlier labels are fixed for subsequent updates.
- `processedThroughFrame` / `audioSamples`: model progress and consumed 16 kHz audio.
- `processingMilliseconds`: time spent in that internal 100 ms processing call; time a request spent waiting for the actor is excluded.
- Optional PCA projections and speaker centroids, for visualization only. They do not affect labels.

`segments()` merges brief gaps like upstream and preserves overlap. IDs start at zero and persist within a session. They are anonymous labels, not recognition of known people. The default 90-second window and 10-second revision horizon are validated settings; changing them can change accuracy. Zero revision duration is supported. Windows must be between 2 and 3,600 seconds; the revision horizon must fit inside the window. Values are validated before allocating a session.

## Audio capture

The neural frontends require 16 kHz mono Float32 PCM. `PCMConverter` wraps a stateful AVAudioConverter to downmix/resample other AVAudioEngine formats. Keep each converter on one serial processing queue. Call `finish()` to drain it before finishing the session. Create a new converter when the audio route's format changes.

The sample's tap copies the incoming audio into a bounded queue, then returns. A worker resamples and feeds the model off the audio callback and updates SwiftUI on the main actor. If the queue overflows it stops with an error rather than silently dropping audio. Do not do MLX inference, synchronous C ABI calls or file decoding inside the audio tap.

`diarize(fileURL:streaming:latency:)` uses AVAudioFile and the same converter. It loads the file into memory. For long files with bounded input memory, read blocks yourself and feed a session. Offline mode processes the complete recording and retains its embeddings, so it is not a constant-memory mode.

## Precision and memory policies

FP32 is the only supported model precision in this release. M5 MLX TF32 materially changes the strict numerical comparison, so model loading uses MLX's configuration API to disable TF32. This is a **process-wide** setting and also affects a host's other MLX models. Do not re-enable it while using this SDK if you need the published parity guarantees.

MLX's default recycled-buffer cache can become large as attention shapes change. `EDiarizer(modelDirectory:)` lowers the process-wide cache limit to the smaller of its current value and 256 MiB. To retain an existing host cache policy:

```swift
let engine = try EDiarizer(modelDirectory: modelsURL, maximumCacheBytes: nil)
```

Or pass another nonnegative cap. The SDK does not change MLX's overall allocation limit. Cache and precision settings are process-wide; per-session metrics report those global MLX byte counts as well as session buffer sizes.

With default configuration, probability/embedding history is kept to approximately 1,500 frames, model audio buffers and ResNet context are bounded, and Nemotron retains at most 264 speaker-cache frames plus 264 FIFO frames. Output labels and the speaker registry are intentionally retained for `segments()` and grow with recording length / observed speaker count. A one-hour stream is therefore bounded in inference state, not strictly constant in total process memory.

## C ABI

The `EDiarizationC` dynamic product exports the declarations in `bindings/include/ediar.h`. `ediar_open` loads a local model bundle and `ediar_request` accepts a JSON command plus optional 16 kHz mono float32 samples. Operations: `session`, `feed`, `finish`, `segments`, `metrics`, `reset`, `cancel`, `diarize`. The Python wrapper is the concrete protocol example.

Every returned string is owned by the caller and must be released with `ediar_string_free`. Errors are `{"error":"..."}`. One handle serializes its requests; never close a handle while a request is in flight. Calls are blocking and must run off a UI/audio thread. The wheel calls `ediar_set_metallib` before opening the engine to select its bundled shader file. Swift/Xcode apps normally use automatic bundle discovery instead.
