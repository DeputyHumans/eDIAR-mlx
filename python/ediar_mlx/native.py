import ctypes as C
import json
import os
from pathlib import Path
import threading

import numpy as np


def _library():
    here = Path(__file__).resolve().parent
    candidates = [here / "lib" / "libEDiarizationC.dylib",
                  here.parents[1] / "build/DerivedData/Build/Products/Release/PackageFrameworks/EDiarizationC.framework/EDiarizationC"]
    if os.environ.get("EDIAR_NATIVE_LIBRARY"):
        candidates.insert(0, Path(os.environ["EDIAR_NATIVE_LIBRARY"]))
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise RuntimeError("Native engine not found. Install the macOS arm64 wheel or run tools/build_native.sh.")
    lib = C.CDLL(str(path))
    shaders = [here / "lib" / "default.metallib",
               here.parents[1] / "build/DerivedData/Build/Products/Release/mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib"]
    shader = next((p for p in shaders if p.exists()), None)
    if shader is None:
        raise RuntimeError("MLX Metal resources are missing; rebuild or reinstall the native wheel.")
    lib.ediar_set_metallib.argtypes = [C.c_char_p]; lib.ediar_set_metallib.restype = C.c_int32
    if lib.ediar_set_metallib(os.fsencode(shader)) != 0:
        raise RuntimeError("Cannot load MLX Metal resources")
    lib.ediar_abi_version.restype = C.c_int32
    if lib.ediar_abi_version() != 1:
        raise RuntimeError("Unsupported native eDIAR ABI.")
    lib.ediar_open.argtypes = [C.c_char_p, C.POINTER(C.c_void_p)]; lib.ediar_open.restype = C.c_void_p
    lib.ediar_request.argtypes = [C.c_void_p, C.c_char_p, C.POINTER(C.c_float), C.c_int64]
    lib.ediar_request.restype = C.c_void_p
    lib.ediar_string_free.argtypes = [C.c_void_p]; lib.ediar_string_free.restype = None
    lib.ediar_close.argtypes = [C.c_void_p]; lib.ediar_close.restype = None
    return lib


class SlotEMeansDiarizer:
    def __init__(self, device="auto", mode="low_latency", token=None, streaming=True,
                 latency=None, model_dir=None, dtype="float32", **live_kwargs):
        if device not in ("auto", "gpu", "mlx"):
            raise ValueError("The native port supports MLX GPU inference; device must be auto, gpu, or mlx.")
        if dtype != "float32":
            raise ValueError("Only validated float32 precision is supported.")
        self.mode = latency or mode
        if self.mode not in ("low_latency", "very_low_latency"):
            raise ValueError("Unknown latency mode")
        unknown = set(live_kwargs) - {"window_s", "horizon_s"}
        if unknown:
            raise TypeError(f"Unsupported session options: {sorted(unknown)}")
        self.streaming, self.live_kwargs = streaming, live_kwargs
        self.model_dir = Path(model_dir or os.environ.get("EDIAR_MODEL_DIR", Path.home() / "Library/Caches/ediar-mlx/models"))
        if not (self.model_dir / "manifest.json").is_file():
            raise FileNotFoundError(f"Converted models not found in {self.model_dir}. Run ediar-mlx convert --output {self.model_dir}")
        self._lib, self._lock, self._handle = _library(), threading.RLock(), None
        error = C.c_void_p()
        self._handle = self._lib.ediar_open(os.fsencode(self.model_dir), C.byref(error))
        if not self._handle:
            message = self._decode(error.value) if error.value else {"error": "Native model loading failed"}
            raise RuntimeError(message["error"])

    def _decode(self, pointer):
        try:
            return json.loads(C.string_at(pointer))
        finally:
            self._lib.ediar_string_free(pointer)

    def _request(self, operation, audio=None, **options):
        with self._lock:
            if not self._handle:
                raise RuntimeError("Diarizer is closed")
            pcm = np.ascontiguousarray([] if audio is None else audio, dtype=np.float32)
            if pcm.ndim != 1:
                raise ValueError("Expected mono audio")
            ptr = self._lib.ediar_request(self._handle, json.dumps({"operation": operation, **options}).encode(),
                                          pcm.ctypes.data_as(C.POINTER(C.c_float)), len(pcm))
            if not ptr:
                raise RuntimeError("Native engine returned no response")
            result = self._decode(ptr)
            if isinstance(result, dict) and "error" in result:
                raise RuntimeError(result["error"])
            return result

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls(*args, **kwargs)

    def diarize(self, wav, sr=16000, chunk_s=0.1):
        wav = np.asarray(wav, dtype=np.float32)
        if wav.ndim != 1:
            raise ValueError("Expected mono audio")
        if sr != 16000:
            import soxr
            wav = soxr.resample(wav, sr, 16000)
        result = self._request("diarize", wav, streaming=self.streaming, latency=self.mode)
        return [(s["start"], s["end"], s["speakerID"]) for s in result]

    def new_session(self):
        if not self.streaming:
            raise RuntimeError("new_session requires streaming=True")
        return Session(self)

    def close(self):
        with self._lock:
            if self._handle:
                self._lib.ediar_close(self._handle); self._handle = None

    def __enter__(self): return self
    def __exit__(self, *args): self.close()
    def __del__(self):
        if getattr(self, "_handle", None): self.close()


class Session:
    def __init__(self, owner):
        self.owner = owner
        self.key = owner._request("session", latency=owner.mode,
                                  includeProjection=True,
                                  windowSeconds=owner.live_kwargs.get("window_s", 90),
                                  revisionSeconds=owner.live_kwargs.get("horizon_s", 10))["session"]
        self.closed = False

    def feed_native(self, samples=None, flush=False):
        results = []
        if samples is not None and len(samples):
            results += self.owner._request("feed", samples, session=self.key)
        if flush:
            results += self.owner._request("finish", session=self.key)
        return results

    def feed(self, pcm_i16=None, flush=False):
        if pcm_i16 is not None and len(pcm_i16) % 2:
            raise ValueError("16-bit PCM must contain complete samples")
        samples = None if not pcm_i16 else np.frombuffer(pcm_i16, dtype="<i2").astype(np.float32) / 32768
        updates = self.feed_native(samples, flush=flush or pcm_i16 is None)
        result = []
        for u in updates:
            xy = {p["frameIndex"]: [p["x"], p["y"]] for p in u["projections"]}
            message = {"type": "update", "tau": u["processedThroughFrame"],
                 "frame_end_t": u["processedThroughFrame"] * 0.08, "audio_t": u["audioSamples"] / 16000,
                 "committed_through": u["committedThroughFrame"],
                 "new": [[f["frameIndex"], *xy.get(f["frameIndex"], [0.0, 0.0]), f["speakers"], f["confidence"]] for f in u["newFrames"]],
                 "rev": [[f["frameIndex"], f["speakers"]] for f in u["revisions"]],
                 "cent": u["centroids"], "nspk": u["speakerCount"], "refit_ms": u["refitMilliseconds"],
                 "proc_ms": u["processingMilliseconds"]}
            if u["reprojected"]:
                message["reproj"] = [[p["frameIndex"], p["x"], p["y"]] for p in u["projections"]]
            result.append(message)
        return result

    def segments(self):
        return [(s["start"], s["end"], s["speakerID"]) for s in self.owner._request("segments", session=self.key)]

    def metrics(self): return self.owner._request("metrics", session=self.key)

    def reset(self): self.owner._request("reset", session=self.key)
    def close(self):
        if not self.closed:
            if self.owner._handle: self.owner._request("cancel", session=self.key)
            self.closed = True
    def __del__(self):
        if hasattr(self, "closed"):
            try: self.close()
            except Exception: pass
