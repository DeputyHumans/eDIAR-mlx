# eDIAR for Apple Silicon

Native **Swift + MLX** speaker diarization for macOS apps. Nemotron-3 Diarization and WeSpeaker ResNet34-LM run on Metal; faithful spherical e-means clustering runs with Accelerate. Everything runs in your process, with no Python, subprocess, or server required by the Swift SDK.

This is an Apple Silicon port of [KyuDan1/eDIAR](https://github.com/KyuDan1/eDIAR), based on commit `0b473dea`. It preserves streaming speaker IDs, overlapping speakers, a 90-second clustering window, and a 10-second revision horizon. [Original project documentation](docs/UPSTREAM_README.md) remains available.

| Interface | Intended use |
|---|---|
| `EDiarization` Swift package | Embed directly into a macOS application |
| `ediar-mlx` Python wheel / CLI | uv installation, batch processing and browser demo |
| `EDiarizationC` C ABI | In-process bindings; used by the Python package |

Requirements: **Apple Silicon, macOS 15+, Swift 6.3+ and full Xcode for source builds**. Python wheels require Python 3.11+ and do not require Xcode. The initial release supports macOS, not iOS or Intel Macs. Both models use validated FP32; quantization and reduced precision are not enabled. See [validation and measurements](docs/VALIDATION.md) for tested hardware and scope.

## Embed in a Swift app

Add this repository as a package dependency in Xcode, select the `EDiarization` library product, and build for arm64. A package manifest can use:

```swift
.package(url: "https://github.com/DeputyHumans/eDIAR-mlx", from: "0.1.0")
// Target dependency:
.product(name: "EDiarization", package: "ediar-mlx")
```

Convert the models once using the command below, then add the resulting `Models` directory to your app's resources, preserving its directory structure.

```swift
import EDiarization
import Foundation

let models = Bundle.main.url(forResource: "Models", withExtension: nil)!
let diarizer = try EDiarizer(modelDirectory: models)
let segments = try await diarizer.diarize(fileURL: audioURL, streaming: false)

// Microphone/streaming input: 16 kHz mono Float32 samples.
var config = DiarizationConfiguration()
config.latency = .low             // .veryLow is also available
let session = try await diarizer.makeSession(configuration: config)
let updates = try await session.feed(samples)
let finalUpdates = try await session.finish()
let finalSegments = try await session.segments()
await session.cancel()
```

Feed every audio chunk in order. `newFrames` and `revisions` carry absolute 80 ms frame indices; a frame can contain several speaker IDs. Frames before `committedThroughFrame` will not change in subsequent updates. `finish()` drains the remaining model context and commits the result. Use `PCMConverter` to resample AVAudioEngine buffers off the audio callback.

The [Swift integration guide](docs/SWIFT.md) covers resources, concurrency, audio conversion, memory and signing. The [SwiftUI sample](examples/NativeDemo) includes microphone capture and file diarization:

```sh
EDIAR_SMOKE_AUDIO=artifacts/openspk/libri_K2_t0.wav \
  sh tools/bundle_demo.sh --with-models
open build/EDiarizationDemo.app
```

Omit `EDIAR_SMOKE_AUDIO` for ordinary use. Omit `--with-models` to choose a model directory in the app. The sample bundle is ad-hoc signed for local development; use your own signing identity and notarization for distribution.

## Install with uv

Install the release wheel directly; this does not install PyTorch:

```sh
uv venv
uv pip install 'ediar-mlx[live] @ https://github.com/DeputyHumans/eDIAR-mlx/releases/download/v0.1.0/ediar_mlx-0.1.0-py3-none-macosx_15_0_arm64.whl'
```

For a source checkout, Xcode builds the native runtime during installation:

```sh
git clone https://github.com/DeputyHumans/eDIAR-mlx
cd eDIAR-mlx
uv venv --python 3.12
uv pip install '.[live]'
```

Models are separate from the wheel and repository. Convert the pinned original checkpoints once in a conversion environment:

```sh
uv run --python 3.12 --with torch==2.8.0 --with 'huggingface_hub>=1' \
  --with safetensors --with librosa==1.0.1 --no-project \
  python tools/convert_models.py --output models
```

Alternatively install the wheel's `[convert]` extra and run `ediar-mlx convert --output models`. Conversion uses PyTorch on CPU; inference never imports it. Model loading is local-only and validates SHA-256 checksums, names, shapes and dtype. The converted FP32 bundle is about 404 MiB. Set `EDIAR_MODEL_DIR`, pass `--models`, or use the default `~/Library/Caches/ediar-mlx/models`.

```sh
.venv/bin/ediar-mlx diarize meeting.wav --models models
.venv/bin/ediar-mlx diarize meeting.wav --models models --offline
.venv/bin/ediar-mlx diarize meeting.wav --models models --latency very_low_latency
.venv/bin/ediar-mlx benchmark meeting.wav --models models
.venv/bin/ediar-mlx serve --models models
```

Open **http://127.0.0.1:8123** for the existing browser microphone demo. Choose a microphone and latency mode, start, then stop and download the labels. Audio stays in memory. One client is accepted at a time; an excessive backlog closes the session with an explicit error. Remote use needs a trusted HTTPS reverse proxy for browser microphone access.

```python
import soundfile as sf
from ediar_mlx import SlotEMeansDiarizer  # `from emeans_diar import ...` also works

wav, sr = sf.read("meeting.wav", dtype="float32")  # mono
with SlotEMeansDiarizer(model_dir="models", streaming=True) as diarizer:
    segments = diarizer.diarize(wav, sr)
    session = diarizer.new_session()
    updates = session.feed(pcm_int16_bytes)  # 16 kHz mono, any complete sample count
    updates += session.feed(None, flush=True)
    segments = session.segments()
    session.close()
```

The Python wrapper calls the same native engine through `ctypes`. It supports `device="auto"`, `"gpu"` or `"mlx"`; CUDA and CPU inference selectors from upstream are not supported. `streaming=False` selects whole-recording inference. Streaming normalizes transport chunking to 100 ms internally, so the inherited `chunk_s` argument does not alter model scheduling.

## Modes and runtime behavior

| Mode | Model input buffer | Update interval | Revision horizon |
|---|---:|---:|---:|
| Low latency | 1.04 s | 0.72 s | 10 s |
| Very low latency | 0.64 s | 0.48 s | 10 s |
| Offline | Whole recording | One final result | None |

Input-buffer sizes exclude initial clustering warm-up, model compute, audio capture and transport. Initial clustering waits for at least 20 classified frames (1.6 seconds); chunking and lookahead delay the first emitted update further. Speaker IDs are local to a session; they are not voice identities. Streaming feature buffers are bounded, while returned label history and the speaker registry grow with the recording. Offline inference retains the complete input/features.

For reproducible FP32, loading an engine disables MLX TF32 **process-wide**. The default also lowers MLX's process-wide buffer cache limit to at most 256 MiB; Swift hosts can pass `maximumCacheBytes: nil` to retain their own cache policy. These settings affect other MLX workloads in the same process. See [integration details](docs/SWIFT.md).

## Development and validation

```sh
sh tools/build_native.sh
uv pip install -e '.[live,eval,reference]'
xcodebuild -scheme EDiarization-Package -destination 'platform=macOS,arch=arm64' \
  -configuration Release -derivedDataPath build/Tests ENABLE_TESTABILITY=YES test
PYTHONPATH=python .venv/bin/python -m pytest Tests
.venv/bin/python -m build --wheel
```

Model-dependent tests need converted `models/` and reconstructed test audio. [Validation instructions](docs/VALIDATION.md) reproduce component parity, the 54 paired DER checks, timing, continuous-stream soak, wheel isolation and app bundling. CI separates model-free checks from a manually dispatched Metal run on a self-hosted Mac.

## Licenses

Port and upstream code: Apache-2.0. The native e-means adaptation retains Meta's MIT terms. MLX/MLX Swift are MIT; Swift Numerics includes its Apache-2.0 Runtime Library Exception. See [NOTICE](NOTICE) and [LICENSES](LICENSES).

Model assets retain their own licenses: [NVIDIA Nemotron-3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) (OpenMDW-1.1) and [WeSpeaker ResNet34-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM) (CC-BY-4.0). The converter records provenance, revisions and attribution in each bundle. Include those notices and source license terms when distributing model assets with an app.
