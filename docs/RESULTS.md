# Release validation results

Validation is in progress for the initial 0.1.0 release. The implementation is complete; full accuracy/timing artifacts will be added before tagging the release.

Completed locally on Apple M5 Max (128 GB), macOS 27, Xcode 27.2 / Swift 6.4.2:

- Swift contracts: 6 passed.
- Python/native and browser protocol integration: 7 passed.
- Upstream overlap-scoring regressions: 3 passed.
- Independent model/clustering fixtures pass; maximum model probability deviation below 6.8e-6, identical RNG and cluster labels.
- Fresh production-wheel environment without Torch/Transformers: all three inference modes pass.
- Relocated, ad-hoc signed sandboxed `.app` with bundled models/shaders and no Python environment: passes.

All completed reference/native LibriSpeech-OpenSpk comparisons match DER exactly. Remaining checks: finish all 54 paired cases, remeasure native performance after final memory settings, and one hour of continuous audio in each streaming mode.

Browser automation was unavailable; HTTP/WebSocket audio streaming was tested programmatically. Physical microphone interaction, macOS 15 runtime, iOS, notarization and other Apple chip generations have not been tested in this session.
