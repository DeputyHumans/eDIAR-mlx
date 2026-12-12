"""Check independent Swift outputs against upstream numerical fixtures."""
import json
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file

root = Path("artifacts/parity")
ref, actual = load_file(root / "reference.safetensors"), load_file(root / "native.safetensors")
report = {}
for name in ref:
    a, b = ref[name], actual[name]
    assert a.shape == b.shape, (name, a.shape, b.shape)
    diff = np.abs(a - b)
    item = {"max_absolute": float(diff.max(initial=0)), "mean_absolute": float(diff.mean())}
    if "embeddings" in name:
        cosine = np.sum(a * b, axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)
        item["minimum_cosine"] = float(cosine.min())
        assert cosine.min() > 0.999, (name, item)
    elif "probabilities" in name:
        assert diff.mean() < 1e-4 and diff.max() < 0.002, (name, item)
    elif "features" in name or name == "mel":
        assert np.allclose(a, b, atol=0.002, rtol=0.001), (name, item)
    report[name] = item
    print(name, item)
ref = json.loads((root / "clustering.json").read_text())
actual = json.loads((root / "native-clustering.json").read_text())
assert ref["random_permutation"] == actual["random_permutation"]
assert ref["random_uniform"] == actual["random_uniform"]
assert ref["labels"] == actual["labels"], "Slot clustering labels differ"
for r, a in zip(ref["emeans"], actual["centers"]):
    assert np.allclose(r["centers"], a, atol=2e-5), np.max(np.abs(np.asarray(r["centers"]) - a))
report["clustering"] = "exact labels and RNG; centroid tolerance 2e-5"
(root / "report.json").write_text(json.dumps(report, indent=2) + "\n")
print("PARITY PASSED")
