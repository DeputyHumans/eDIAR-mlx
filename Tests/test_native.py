import os
from pathlib import Path
import numpy as np
import pytest

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def engine():
    from ediar_mlx import SlotEMeansDiarizer
    with SlotEMeansDiarizer(model_dir=os.environ.get("EDIAR_MODEL_DIR", "models")) as e:
        yield e


def test_empty_and_invalid(engine):
    assert engine.diarize(np.zeros(0, np.float32)) == []
    with pytest.raises(ValueError): engine.diarize(np.zeros((10, 2)))
    with pytest.raises(RuntimeError, match="finite"): engine.diarize(np.array([np.nan], np.float32))
    with pytest.raises(RuntimeError, match="finite"): engine.new_session().feed_native(np.array([np.inf], np.float32))


def test_chunk_boundaries_flush_reset_and_isolation(engine):
    import soundfile as sf
    audio, _ = sf.read("artifacts/openspk/libri_K2_t0.wav", dtype="float32")
    audio = audio[: 16 * 16000]
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
    sessions = [engine.new_session() for _ in range(2)]
    all_updates = []
    for session, size in zip(sessions, [3200, 1394]):
        updates = []
        for i in range(0, len(pcm), size): updates += session.feed(pcm[i:i+size])
        updates += session.feed(None, flush=True)
        assert session.feed(None, flush=True) == []
        assert any(u["new"] for u in updates)
        assert any(u.get("reproj") for u in updates)
        committed = 0
        for update in updates:
            assert all(f[0] >= committed for f in update["rev"])
            assert update["committed_through"] >= committed
            committed = update["committed_through"]
        with pytest.raises(RuntimeError, match="finished"): session.feed(b"\0\0")
        all_updates.append(updates)
    assert sessions[0].segments() == sessions[1].segments()
    assert [u["new"] for u in all_updates[0]] == [u["new"] for u in all_updates[1]]
    sessions[0].reset()
    sessions[0].feed(pcm); sessions[0].feed(None, flush=True)
    assert sessions[0].segments() == sessions[1].segments()
    for session in sessions: session.close()


def test_odd_pcm_and_closed_session(engine):
    session = engine.new_session()
    with pytest.raises(ValueError, match="complete samples"): session.feed(b"x")
    session.close()
    with pytest.raises(RuntimeError, match="cancelled"): session.feed(b"\0\0")


def test_silence_and_short_audio(engine):
    assert engine.diarize(np.zeros(32000, np.float32)) == []
    for length in [1, 159, 160, 511, 512, 799, 800, 1599, 1600]:
        assert engine.diarize(np.zeros(length, np.float32)) == []


def test_model_checksum_is_checked(tmp_path):
    import json
    from ediar_mlx import SlotEMeansDiarizer
    source = Path(os.environ.get("EDIAR_MODEL_DIR", "models")).resolve()
    manifest = json.loads((source / "manifest.json").read_text())
    manifest["sha256"]["nemotron.safetensors"] = "0" * 64
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    for name in ["nemotron", "wespeaker", "frontend"]:
        (tmp_path / f"{name}.safetensors").symlink_to(source / f"{name}.safetensors")
    with pytest.raises(RuntimeError, match="Checksum mismatch"):
        SlotEMeansDiarizer(model_dir=tmp_path)


def test_offline_empty_silence_and_short_audio(engine):
    engine.streaming = False
    try:
        for length in [0, 1, 511, 512, 800, 1600, 32000]:
            assert engine.diarize(np.zeros(length, np.float32)) == []
    finally:
        engine.streaming = True


def test_short_window_includes_initial_frames(engine):
    engine.live_kwargs = {"window_s": 2, "horizon_s": 0}
    try:
        session = engine.new_session()
    finally:
        engine.live_kwargs = {}
    try:
        import soundfile as sf
        audio, _ = sf.read("artifacts/openspk/libri_K2_t0.wav", dtype="float32")
        pcm = (np.clip(audio[:4*16000], -1, 1)*32767).astype("<i2").tobytes()
        updates = session.feed(pcm) + session.feed(None, flush=True)
        indices = [f[0] for u in updates for f in u["new"]]
        assert indices == list(range(updates[-1]["tau"]))
        assert session.segments()
    finally:
        session.close()
