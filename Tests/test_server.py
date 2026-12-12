import asyncio
from pathlib import Path
import numpy as np
import pytest

pytestmark = pytest.mark.integration


def test_browser_protocol_and_cleanup():
    from aiohttp.test_utils import TestClient, TestServer
    from ediar_mlx.server import build_app
    from ediar_mlx import SlotEMeansDiarizer
    import soundfile as sf

    async def check():
        engine = SlotEMeansDiarizer(model_dir="models")
        async with TestClient(TestServer(build_app(engine))) as client:
            assert (await (await client.get("/health")).json())["backend"] == "mlx-swift"
            assert "WebSocket" in await (await client.get("/")).text()
            socket = await client.ws_connect("/ws")
            busy = await client.ws_connect("/ws")
            assert (await busy.receive_json())["type"] == "busy"
            await busy.close()
            await socket.send_json({"type": "start", "mode": "very_low_latency"})
            assert (await socket.receive_json())["type"] == "ready"
            audio, _ = sf.read("artifacts/openspk/libri_K2_t0.wav", dtype="float32")
            pcm = (np.clip(audio[:8*16000], -1, 1)*32767).astype("<i2").tobytes()
            for start in range(0, len(pcm), 32000):
                await socket.send_bytes(pcm[start:start+32000])
            await socket.send_json({"type": "stop"})
            messages = []
            async for message in socket:
                import json
                messages.append(json.loads(message.data))
            assert messages[-1]["type"] == "final"
            assert any(m.get("new") for m in messages)
            assert any(m.get("reproj") for m in messages)
            assert not any(m["type"] == "error" for m in messages)
            assert (await (await client.get("/health")).json())["busy"] is False
            bad = await client.ws_connect("/ws")
            await bad.send_bytes(b"x")
            assert (await bad.receive_json())["type"] == "error"
            await bad.close()
    asyncio.run(check())
