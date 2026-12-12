"""Reproducible full-recording DER/RTF benchmark; writes per-file results immediately."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "python"), str(ROOT / "eval")]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["reference", "native"], required=True)
    p.add_argument("--audio", type=Path, default=ROOT / "artifacts/openspk")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--pattern", default="*.wav")
    p.add_argument("--mode", choices=["all", "low_latency", "very_low_latency", "offline"], default="all")
    a = p.parse_args()
    import numpy as np
    import soundfile as sf
    from pyannote.core import Annotation, Segment
    from pyannote.metrics.diarization import DiarizationErrorRate
    def load_rttm(path):
        annotation = Annotation()
        for i, line in enumerate(Path(path).read_text().splitlines()):
            fields = line.split()
            if fields and fields[0] == "SPEAKER":
                start, duration = float(fields[3]), float(fields[4])
                annotation[Segment(start, start + duration), i] = fields[7]
        return annotation
    if a.backend == "reference":
        import torch
        torch.set_num_threads(4)
        from emeans_diar.pipeline import SlotEMeansDiarizer
        kwargs = {"device": "cpu"}
    else:
        from ediar_mlx import SlotEMeansDiarizer
        kwargs = {"model_dir": ROOT / "models"}
    a.output.mkdir(parents=True, exist_ok=True)
    report = []
    modes = ["low_latency", "very_low_latency", "offline"] if a.mode == "all" else [a.mode]
    for mode in modes:
        dia = SlotEMeansDiarizer(streaming=mode != "offline", latency="low_latency" if mode == "offline" else mode, **kwargs)
        # Warm inference before measuring; excludes loading and JIT initialization.
        dia.diarize(np.zeros(48000, np.float32))
        for path in sorted(a.audio.glob(a.pattern)):
            wav, sr = sf.read(path, dtype="float32")
            started = time.perf_counter(); segments = dia.diarize(wav, sr); elapsed = time.perf_counter() - started
            hyp = Annotation(uri=path.stem)
            rttm = []
            for i, (start, end, speaker) in enumerate(segments):
                hyp[Segment(start, end), i] = f"spk{speaker}"
                rttm.append(f"SPEAKER {path.stem} 1 {start:.3f} {end-start:.3f} <NA> <NA> spk{speaker} <NA> <NA>")
            reference = load_rttm(str(ROOT / "eval/manifests/librispeech_openspk/ref_rttm" / (path.stem + ".rttm")))
            metric = DiarizationErrorRate(collar=0.25, skip_overlap=False)
            der = float(metric(reference, hyp) * 100)
            row = {"recording": path.stem, "mode": mode, "der": der, "seconds": elapsed,
                   "audio_seconds": len(wav) / sr, "rtf": elapsed / (len(wav) / sr), "speakers": len(set(s[2] for s in segments))}
            report.append(row)
            (a.output / f"{mode}-{path.stem}.rttm").write_text("\n".join(rttm) + "\n")
            (a.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(row), flush=True)
        if hasattr(dia, "close"): dia.close()


if __name__ == "__main__": main()
