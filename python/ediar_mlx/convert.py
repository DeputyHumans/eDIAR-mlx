"""Export original eDIAR checkpoints for the native Swift runtime (no MLX Python required)."""
import argparse
import hashlib
import json
from pathlib import Path

NEMOTRON_REV = "52a432672732425e4c19765b9fec9b5810e6f4ba"
WESPEAKER_REV = "f0c48c298fd835726c27956a5d617bad7115627e"


def convert(output: Path):
    import librosa
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file, save_file

    output.mkdir(parents=True, exist_ok=True)
    def fetch(repo, name, revision):
        return hf_hub_download(repo, name, revision=revision)
    nem = load_file(fetch("nvidia/Nemotron-3-Diarization", "model.safetensors", NEMOTRON_REV))
    wes = torch.load(fetch("Wespeaker/wespeaker-voxceleb-resnet34-LM", "avg_model", WESPEAKER_REV),
                     map_location="cpu", weights_only=True)
    converted = {}
    for name, weights in (("nemotron", nem), ("wespeaker", wes)):
        tensors = {}
        for key, value in weights.items():
            if name == "wespeaker" and (key.startswith("projection.") or key.endswith("num_batches_tracked")):
                continue
            value = value.float()
            if name == "wespeaker" and value.ndim == 4:
                value = value.permute(0, 2, 3, 1)
            if name == "nemotron" and key == "model.upsampler.conv.weight":
                value = value.permute(0, 2, 1)
            tensors[key] = value.contiguous()
        save_file(tensors, str(output / f"{name}.safetensors"))
        converted[name] = {k: list(v.shape) for k, v in tensors.items()}
    buffers = {
        "nemotron_mel": torch.from_numpy(librosa.filters.mel(sr=16000, n_fft=512, n_mels=128)),
        "wespeaker_mel": torch.from_numpy(librosa.filters.mel(sr=16000, n_fft=512, n_mels=80, fmin=20, fmax=8000, htk=True)),
        "nemotron_window": torch.nn.functional.pad(torch.hann_window(400, periodic=False), (56, 56)),
        "wespeaker_window": torch.from_numpy(np.pad(librosa.filters.get_window("hann", 400).astype(np.float32), (56, 56))),
    }
    save_file(buffers, str(output / "frontend.safetensors"))
    manifest = {
        "format_version": 1, "dtype": "float32", "sample_rate": 16000,
        "sources": {"nvidia/Nemotron-3-Diarization": NEMOTRON_REV,
                    "Wespeaker/wespeaker-voxceleb-resnet34-LM": WESPEAKER_REV},
        "weights": converted,
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.glob("*.safetensors")},
        "licenses": {"nemotron": "openmdw-1.1", "wespeaker": "CC-BY-4.0"},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "NOTICE.txt").write_text(
        "Nemotron-3-Diarization: NVIDIA, OpenMDW-1.1. https://huggingface.co/nvidia/Nemotron-3-Diarization\n"
        "WeSpeaker ResNet34-LM: WeSpeaker authors, CC-BY-4.0. https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM\n"
        "Weights were transposed for MLX inference; no training or quantization was performed.\n")
    print(output.resolve())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("models"))
    convert(p.parse_args().output)
