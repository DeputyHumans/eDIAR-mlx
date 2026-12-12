"""Enforce all 54 paired accuracy gates and summarize native timing."""
import argparse
import json
from pathlib import Path
import statistics

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--reference", type=Path, default=Path("artifacts/evaluation-reference/results.json"))
p.add_argument("--native", type=Path, default=Path("artifacts/evaluation-native/results.json"))
p.add_argument("--output", type=Path, default=Path("artifacts/evaluation-comparison.json"))
a = p.parse_args()
reference = {(r["mode"], r["recording"]): r for r in json.loads(a.reference.read_text())}
native = {(r["mode"], r["recording"]): r for r in json.loads(a.native.read_text())}
assert len(reference) == len(native) == 54 and reference.keys() == native.keys(), "Require all 18 recordings in all three modes"
report = {"collar_seconds": 0.25, "overlap_scored": True, "modes": {}, "recordings": []}
for mode in ["low_latency", "very_low_latency", "offline"]:
    rows = []
    for key, ref in reference.items():
        if key[0] != mode: continue
        got = native[key]
        row = {"recording": key[1], "mode": mode, "reference_der": ref["der"], "native_der": got["der"],
               "delta_pp": got["der"] - ref["der"], "native_rtf": got["rtf"], "reference_rtf": ref["rtf"]}
        assert row["delta_pp"] <= 1, row
        rows.append(row)
    mean = statistics.mean(r["delta_pp"] for r in rows)
    assert mean <= 0.5, (mode, mean)
    report["modes"][mode] = {"recordings": len(rows), "mean_reference_der": statistics.mean(r["reference_der"] for r in rows),
        "mean_native_der": statistics.mean(r["native_der"] for r in rows), "mean_delta_pp": mean,
        "max_delta_pp": max(r["delta_pp"] for r in rows), "mean_native_rtf": statistics.mean(r["native_rtf"] for r in rows),
        "max_native_rtf": max(r["native_rtf"] for r in rows)}
    report["recordings"] += rows
report["passed"] = True
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report["modes"], indent=2))
