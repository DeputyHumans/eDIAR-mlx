# Validated release: 0.1.0

Validated on 2026-12-11 with **Apple M5 Max, 128 GB, macOS 27.0, Xcode 27.2, Swift 6.4.2**. The runtime's deployment target is macOS 15 arm64; macOS 15 itself and other Apple chip generations were not available for testing. Exact dependency versions and checkpoint revisions are in [environment.json](validation/environment.json).

## Accuracy and warm inference

All **54 paired cases pass**: 18 LibriSpeech-OpenSpk recordings in each of three modes. Reference: upstream `0b473dea`, PyTorch CPU FP32. Native: the shipped Swift/MLX wheel library, FP32, TF32 disabled. DER uses a 0.25 s collar and includes overlap; each number is a mean of per-recording percentages.

| Mode | Reference DER % | Native DER % | Mean delta, pp | Worst delta, pp | Mean RTF | Worst RTF |
|---|---:|---:|---:|---:|---:|---:|
| low_latency | 16.4481 | 16.4481 | +0.0000 | +0.0000 | 0.0386 | 0.0461 |
| very_low_latency | 16.7836 | 16.7836 | +0.0000 | +0.0000 | 0.0492 | 0.0615 |
| offline | 8.4451 | 8.4484 | +0.0033 | +0.0599 | 0.0022 | 0.0024 |

Both streaming modes match reference DER exactly on every recording. Offline differs on one recording (`libri_K12_t2`) by +0.05994 percentage points; the other 17 match. This passes the +0.5-point mean / +1-point individual gates. It preserves the reproduced baseline's errors; it does not establish better diarization accuracy than upstream. These results do not revalidate the paper's VoxConverse, AMI or ICSI tables.

RTF is processing time divided by audio duration (smaller is better). The final native timing run used the production wheel library after warm-up, without concurrent reference inference or builds. It excludes model loading and file decoding, includes waveform API processing and clustering, and disables optional visualization in this batch path. The largest observed RTF is below the 0.5 target. Reference timing was collected during development with other work running and is retained for provenance, not for a CPU-versus-GPU speedup claim.

[All paired scores](validation/evaluation.json) · [native timings](validation/native-recordings.json) · [reference scores](validation/reference-recordings.json)

## Independent numerical checks

Model/component fixtures pass: maximum probability difference **6.8e-6**, embedding cosine above **0.999**, identical seeded RNG and slot-cluster labels, and e-means centroid deviation below **6e-8** in the fixture. Tests cover first/later/final audio frontends, Nemotron outputs, WeSpeaker features and causal/centered pooling, and saturated slot clustering. Full recordings exercise streaming cache compression and speaker matching.

[Component report](validation/component-parity.json) · [Reproduction commands and tolerances](VALIDATION.md)

## One hour of continuous stream state

Each test processes 3,600 seconds of repeated two-speaker speech through a single session, in 100 ms transport chunks. These are accelerated audio-duration tests, not one hour of wall-clock microphone capture. Optional browser PCA is enabled. Some reference/build work overlapped the soak runs, so these are deliberately reported separately from the uncontended batch timing above.

| Mode | Time for 1 h audio | RTF | p95 update-producing feed | Largest feed |
|---|---:|---:|---:|---:|
| Low latency | 219.71 s | 0.0610 | 45.17 ms | 235.22 ms |
| Very low latency | 234.36 s | 0.0651 | 36.08 ms | 91.57 ms |

Both pass the 0.5 RTF gate and p95 limits of 720 / 480 ms. Committed labels remain immutable. After the first ten minutes of audio, active MLX memory stays at **405.6–406.1 MiB**, recycled buffers at **252.2–256.1 MiB**, and sampled process RSS at **594.6–618.0 MiB** across the two runs. Feature/audio buffers, ResNet context, speaker cache and FIFO all satisfy their bounds. Label history reaches about 45,000 frames and is intentionally retained separately; speaker count remains two.

[Low-latency samples](validation/soak-low.json) · [Very-low-latency samples](validation/soak-very-low.json)

## API, packaging and app checks

- **7 Swift tests** pass: overlap, seeded RNG, Hungarian matching, no-speech clustering, configuration bounds and stateful stereo 48 kHz resampling across arbitrary chunk boundaries.
- **8 Python/native integration tests** pass: invalid/short/silent audio, arbitrary chunks, reset/flush/isolation, committed labels, checksum rejection, short custom windows, and the live browser protocol.
- **3 original overlap-scoring regression tests** pass.
- The arm64 wheel installs with uv into a fresh environment containing neither Torch nor Transformers. All three inference modes return two-speaker results, and the compatibility import works. The library has only system-framework/Swift dependencies; its signature and macOS 15 deployment target are checked.
- A standalone, ad-hoc signed, **sandboxed `.app`** with bundled models and Metal shaders is copied outside the checkout and runs with a minimal environment and no Python runtime. Its smoke test returns six segments for the public two-speaker recording.

[Wheel smoke](validation/wheel-smoke.json) · [App smoke](validation/app-smoke.json) · [GitHub contract CI](https://github.com/DeputyHumans/eDIAR-mlx/actions/workflows/ci.yml)

Browser HTTP/WebSocket start, real-audio streaming, projections, stop/final, busy and error cleanup are tested programmatically. Browser automation was unavailable, and the native UI inspection API could not resolve the launched sample window. Interactive UI checks and a physical microphone permission/capture flow therefore remain unverified; the executable app smoke passed. The sample is for local development; notarization/App Store distribution, macOS 15 runtime testing and iOS support are outside this validation.
