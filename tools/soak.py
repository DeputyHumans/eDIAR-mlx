"""Process an hour of repeated audio through one persistent streaming session."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import numpy as np
import soundfile as sf
from ediar_mlx import SlotEMeansDiarizer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audio", type=Path, default=Path("artifacts/openspk/libri_K2_t0.wav"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--seconds", type=int, default=3600)
    p.add_argument("--mode", choices=["low_latency", "very_low_latency"], default="low_latency")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    wav, sr = sf.read(a.audio, dtype="float32")
    assert sr == 16000 and wav.ndim == 1
    pcm = (np.clip(wav, -1, 1) * 32767).astype("<i2")
    timings, update_timings, snapshots = [], [], []
    with SlotEMeansDiarizer(model_dir=a.models, mode=a.mode) as engine:
        engine.diarize(np.zeros(48000, np.float32))
        session = engine.new_session()  # PCA enabled, same path as the browser demo.
        started = time.perf_counter()
        committed = 0
        for i in range(a.seconds * 10):
            indices = (np.arange(1600) + i * 1600) % len(pcm)
            chunk = pcm[indices].tobytes()
            tick = time.perf_counter(); updates = session.feed(chunk); elapsed = time.perf_counter() - tick
            timings.append(elapsed)
            if updates: update_timings.append(elapsed)
            for update in updates:
                assert all(f[0] >= committed for f in update["rev"])
                assert update["committed_through"] >= committed
                committed = update["committed_through"]
            if (i + 1) % 600 == 0:
                snapshot = session.metrics()
                snapshot["rss_bytes"] = int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())])) * 1024
                snapshot["elapsed_seconds"] = time.perf_counter() - started
                assert snapshot["retainedProbabilityFrames"] <= 1516
                assert snapshot["retainedEmbeddingFrames"] <= 1516
                assert snapshot["retainedAudioSamples"] < 40000
                assert snapshot["retainedResNetFrames"] <= 80
                assert snapshot["speakerCacheFrames"] <= 264
                assert snapshot["fifoFrames"] <= 264
                assert snapshot["mlxCacheBytes"] <= 270 * 1024**2
                snapshots.append(snapshot)
                print(json.dumps(snapshot), flush=True)
        session.feed(None, flush=True)
        elapsed = time.perf_counter() - started
        report = {"mode": a.mode, "audio_seconds": a.seconds, "processing_seconds": elapsed,
                  "rtf": elapsed / a.seconds, "projection_enabled": True,
                  "feed_p95_seconds": float(np.percentile(timings, 95)),
                  "update_feed_p95_seconds": float(np.percentile(update_timings, 95)),
                  "max_feed_seconds": max(timings), "snapshots": snapshots,
                  "segments": len(session.segments())}
        assert report["rtf"] <= 0.5
        assert report["update_feed_p95_seconds"] < (0.72 if a.mode == "low_latency" else 0.48)
        # Fixed inference state is separate from growing labels and speaker registry.
        steady = snapshots[9:]
        if steady:
            assert max(s["mlxActiveBytes"] for s in steady) - min(s["mlxActiveBytes"] for s in steady) < 64 * 1024**2
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({k: v for k, v in report.items() if k != "snapshots"}), flush=True)


if __name__ == "__main__": main()
