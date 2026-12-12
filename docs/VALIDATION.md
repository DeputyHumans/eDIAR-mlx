# Validation

The port is checked against upstream commit `0b473dea39102c17c4e5527ebef0b78e20a1bac5`, with unmodified reference model and clustering code. Original Python code remains under `emeans_diar/`; explicit `emeans_diar.pipeline` imports select the reference, while public `emeans_diar` imports select the native engine.

## Reproduce the checks

Use Apple Silicon with Xcode/Metal and Python 3.12. Install the reference/conversion tools separately from production inference dependencies:

```sh
uv venv --python 3.12
uv pip install '.[live,convert,reference,eval]'
.venv/bin/ediar-mlx convert --output models
```

Download the official [LibriSpeech test-clean archive](https://www.openslr.org/12), extract it under `artifacts/`, and reconstruct the exact 18 recordings from upstream's checked-in manifest:

```sh
.venv/bin/python eval/build_librispeech_openspk.py \
  --librispeech artifacts/LibriSpeech/test-clean --out artifacts/openspk
```

The 18 recordings contain 2, 4, 6, 8, 10 and 12 speakers, three recordings per count, totaling 26.63 minutes. Original reference RTTMs are in `eval/manifests/librispeech_openspk/ref_rttm/`.

### Model and clustering parity

```sh
export PYTHONPATH=python
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
# PyTorch and FAISS macOS wheels can bundle conflicting OpenMP libraries.
# Select Torch's compatible libomp; do not enable KMP_DUPLICATE_LIB_OK.
export DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/torch/lib"
.venv/bin/python tools/reference_fixtures.py
build/DerivedData/Build/Products/Release/ediar-native parity models artifacts/parity
.venv/bin/python tools/check_parity.py
```

Fixtures cover first/later/final Nemotron frontends and probabilities; WeSpeaker features, unbiased pooled embeddings, causal and centered streaming pools; NumPy-compatible seeded RNG; spherical e-means centers; and a saturated 12-speaker slot-clustering case. Probability gates: mean absolute deviation below `1e-4`, maximum below `0.002`. Embedding cosine must exceed `0.999`; clustering labels and RNG output must match exactly. Real-audio end-to-end tests additionally exercise cache compression, speaker matching and revision behavior.

### All modes and DER

Run reference and native timing sequentially, with other compute workloads stopped:

```sh
.venv/bin/python tools/evaluate.py --backend reference --output artifacts/evaluation-reference
.venv/bin/python tools/evaluate.py --backend native --output artifacts/evaluation-native
.venv/bin/python tools/compare_evaluation.py
```

Each backend runs all 18 recordings in low-latency, very-low-latency and offline mode: 54 paired cases. The reference uses PyTorch CPU with four threads, FP32; native uses Swift/MLX FP32 on Metal. Both warm up before timing. DER uses pyannote.metrics, a 0.25-second collar, overlapping speech included, and independent tracks for simultaneous speakers. Scores are mean per recording. Gates permit at most +0.5 percentage points mean and +1 point on any recording relative to this pinned baseline.

This establishes port parity on LibriSpeech-OpenSpk. It does not revalidate upstream's VoxConverse, AMI or ICSI tables, and its reproduced baseline scores should not be substituted for published paper results.

### Streaming soak and timing

```sh
.venv/bin/python tools/soak.py --mode low_latency --output artifacts/soak-low.json
.venv/bin/python tools/soak.py --mode very_low_latency --output artifacts/soak-very-low.json
```

Each run feeds one hour of repeated two-speaker speech through one persistent session, in 100 ms chunks, as fast as inference allows. This is one hour of audio/state progression, not an hour of wall-clock microphone capture. The browser's optional PCA projection is enabled. The test checks immutable committed labels, bounded feature/audio/model caches, a plateau in active MLX memory, RTF ≤0.5 and update-producing feed p95 below 0.72 / 0.48 seconds respectively. Output label history and the speaker registry are reported separately because they intentionally grow.

The measurements include native C/Python calls, clustering, visualization and JSON conversion. They exclude model loading. No CPU-reference speedup claim is inferred from a GPU-vs-CPU comparison.

### API and distribution

```sh
xcodebuild -scheme EDiarization-Package -destination 'platform=macOS,arch=arm64' \
  -configuration Release -derivedDataPath build/Tests ENABLE_TESTABILITY=YES test
PYTHONPATH=python .venv/bin/python -m pytest Tests eval/tests
.venv/bin/python -m build --wheel
```

Swift contracts cover overlap retention, exact seeded RNG, rectangular Hungarian matching, no-speech clustering, invalid revision settings, and 48 kHz stereo-to-16 kHz mono resampling across arbitrary buffer boundaries. Python/native integration covers finite/mono validation, short audio, silence, session isolation, reset, flush, arbitrary chunk sizes and committed labels. Browser tests exercise HTTP and WebSocket start/audio/update/projection/stop/final/busy/error cleanup with real audio, without activating a physical microphone.

Install the wheel into a fresh environment outside the checkout and verify no Torch/Transformers imports are available before running inference. Wheels contain the native library and Metal shaders; they contain no model weights. For native app isolation:

```sh
EDIAR_SMOKE_AUDIO=artifacts/openspk/libri_K2_t0.wav sh tools/bundle_demo.sh --with-models
cp -R build/EDiarizationDemo.app /tmp/EDiarizationDemo.app
cd /tmp
env -i PATH=/usr/bin:/bin ./EDiarizationDemo.app/Contents/MacOS/EDiarizationDemo --smoke
```

This tests resource discovery after relocation, sandbox entitlements and inference without Python. The sample is ad-hoc signed. Physical microphone capture and App Store/notarized distribution are separate from this smoke check.

## Recorded results

See `docs/validation/` for machine-readable release measurements and `docs/RESULTS.md` for hardware, versions, measurements and limits. The model-free GitHub workflow runs Swift contracts; the manually dispatched `Metal model validation` workflow requires a self-hosted `ediar-metal` Mac and `LIBRISPEECH_ROOT` pointing at an extracted test-clean corpus.
