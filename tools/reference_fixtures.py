"""Generate deterministic numerical fixtures using the untouched upstream implementation."""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OMP_NUM_THREADS", "4")


def generate(output):
    import numpy as np
    import torch
    from safetensors.torch import save_file
    from emeans_diar.pipeline import _Engine
    from emeans_diar.streaming import LiveResNet
    from emeans_diar.faiss_e_means import NumpyEmeans
    from emeans_diar.clustering import OfficialEMeansSlotDiarizer
    torch.set_num_threads(4)
    output.mkdir(parents=True, exist_ok=True)
    e = _Engine("cpu")
    rng = np.random.RandomState(42)
    audio = (rng.randn(32000) * 0.04).astype(np.float32)
    import soundfile as sf
    examples = list(Path("artifacts/LibriSpeech/test-clean").glob("*/*/*.flac"))
    if examples:
        audio, _ = sf.read(sorted(examples)[0], dtype="float32")
        audio = audio[:32000]
    source = {"audio": torch.from_numpy(audio)}
    expected = {}
    for name, first, last in [("first", True, False), ("later", False, False), ("final", False, True)]:
        fe = e.fe(audio, sampling_rate=16000, center=first, is_last_audio_chunk=last, return_tensors="pt")
        n = int(fe["attention_mask"].sum())
        source[name + "_features"] = fe["input_features"][0, :n]
        with torch.inference_mode():
            expected[name + "_features"] = fe["input_features"][0, :n]
            output_head = e.nemotron(input_features=fe["input_features"][:, :n], attention_mask=fe["attention_mask"][:, :n], num_lookahead_frames=0)
            expected[name + "_probabilities"] = output_head.logits[0].sigmoid()
    from emeans_diar.offline import _fbank
    mel = _fbank(e, audio)
    source["mel"] = torch.from_numpy(mel)
    with torch.inference_mode():
        x = source["mel"][None].permute(0, 2, 1).unsqueeze(1)
        r = e.resnet
        f = r.layer4(r.layer3(r.layer2(r.layer1(torch.relu(r.bn1(r.conv1(x)))))))
        expected["resnet_features"] = f.permute(0, 3, 1, 2).reshape(1, -1, 2560)
        win = torch.from_numpy(rng.randn(4, 19, 2560).astype(np.float32))
        source["pool_windows"] = win
        stats = torch.cat([win.mean(1), torch.sqrt(win.var(1) + 1e-7)], -1)
        expected["pool_embeddings"] = torch.nn.functional.normalize(r.seg_1(stats), dim=-1)
    expected["mel"] = torch.from_numpy(mel)
    live = LiveResNet(e); a, b = [], []
    for start in range(0, len(audio), 1600):
        c, d = live.push(audio[start:start + 1600]); a.extend(c); b.extend(d)
    c, d = live.flush(); a.extend(c); b.extend(d)
    expected["causal_embeddings"] = torch.tensor(np.asarray(a))
    expected["centered_embeddings"] = torch.tensor(np.asarray(b))
    save_file({k: v.contiguous() for k, v in source.items()}, str(output / "input.safetensors"))
    save_file({k: v.contiguous() for k, v in expected.items()}, str(output / "reference.safetensors"))
    clusters = []
    for dim in (8, 256):
        centers = rng.randn(4, dim)
        x = (centers[np.arange(240) % 4] + rng.randn(240, dim) * 0.05).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        c, _ = NumpyEmeans(dim, 4, nepochs=5, spherical=True, seed=42).train(x)
        clusters.append({"input": x.tolist(), "k": 4, "centers": c.tolist()})
    basis = rng.randn(12, 256); basis /= np.linalg.norm(basis, axis=1, keepdims=True)
    ids = np.repeat(np.arange(12), 40)
    emb = (basis[ids] + rng.randn(len(ids), 256) * 0.01).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    probs = np.full((len(ids), 8), 0.01, np.float32); probs[np.arange(len(ids)), ids % 8] = 0.95
    dia = OfficialEMeansSlotDiarizer(n_init=1, stride_ms=80, cos_merge_cross=2)
    labels, *_ = dia.fit_predict(emb, probs)
    fixture = {"emeans": clusters, "embeddings": emb.tolist(), "probabilities": probs.tolist(), "labels": labels,
               "random_permutation": np.random.RandomState(42).permutation(100).tolist(),
               "random_uniform": np.random.RandomState(42).random_sample(20).tolist()}
    (output / "clustering.json").write_text(json.dumps(fixture))
    print("Fixtures written to", output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--output", type=Path, default=Path("artifacts/parity"))
    generate(p.parse_args().output)
