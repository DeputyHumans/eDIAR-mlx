"""Run outside the checkout in an environment containing only the production wheel."""
import argparse
import importlib.util
import json
import sys

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--models", required=True)
p.add_argument("--audio", required=True)
a = p.parse_args()
assert importlib.util.find_spec("torch") is None
assert importlib.util.find_spec("transformers") is None
from ediar_mlx import SlotEMeansDiarizer
from emeans_diar import SlotEMeansDiarizer as Compatible
import soundfile as sf
assert Compatible is SlotEMeansDiarizer
wav, sr = sf.read(a.audio, dtype="float32")
results = {}
for mode in ["low_latency", "very_low_latency", "offline"]:
    with SlotEMeansDiarizer(model_dir=a.models, streaming=mode != "offline",
                           mode="low_latency" if mode == "offline" else mode) as engine:
        segments = engine.diarize(wav, sr)
        assert len({row[2] for row in segments}) == 2
        results[mode] = segments
assert "torch" not in sys.modules and "transformers" not in sys.modules
print(json.dumps({"isolated_wheel": True, "torch_installed": False, "results": results}, indent=2))
