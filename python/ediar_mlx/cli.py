import argparse
import json
from pathlib import Path
import sys
import time


def main():
    p = argparse.ArgumentParser(description="Native Swift/MLX eDIAR")
    commands = p.add_subparsers(dest="command", required=True)
    convert = commands.add_parser("convert", help="Download and convert pinned original checkpoints")
    convert.add_argument("--output", type=Path, default=Path.home() / "Library/Caches/ediar-mlx/models")
    for name in ["diarize", "benchmark"]:
        cmd = commands.add_parser(name)
        cmd.add_argument("audio", type=Path)
        cmd.add_argument("--models", type=Path)
        cmd.add_argument("--offline", action="store_true")
        cmd.add_argument("--latency", choices=["low_latency", "very_low_latency"], default="low_latency")
    server = commands.add_parser("serve")
    server.add_argument("--models", type=Path)
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8123)
    a = p.parse_args()
    if a.command == "convert":
        from .convert import convert
        convert(a.output); return
    if a.command == "serve":
        from .server import serve
        serve(a.models, a.host, a.port); return
    import soundfile as sf
    import numpy as np
    from .native import SlotEMeansDiarizer
    audio, sr = sf.read(a.audio, dtype="float32")
    if audio.ndim == 2: audio = audio.mean(axis=1)
    with SlotEMeansDiarizer(model_dir=a.models, streaming=not a.offline, latency=a.latency) as engine:
        if a.command == "benchmark": engine.diarize(np.zeros(48000, np.float32))
        start = time.perf_counter(); segments = engine.diarize(audio, sr); elapsed = time.perf_counter() - start
    if a.command == "benchmark":
        print(json.dumps({"audio_seconds": len(audio)/sr, "processing_seconds": elapsed,
                          "rtf": elapsed/(len(audio)/sr) if len(audio) else 0, "segments": len(segments)})); return
    for start, end, speaker in segments:
        print(f"SPEAKER {a.audio.stem} 1 {start:.3f} {end-start:.3f} <NA> <NA> spk{speaker} <NA> <NA>")


if __name__ == "__main__": main()
