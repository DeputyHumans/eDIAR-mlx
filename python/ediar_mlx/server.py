"""Browser microphone demo using the same native engine as the Swift SDK."""
import asyncio
from importlib.resources import files
import json
import logging
from concurrent.futures import ThreadPoolExecutor

from aiohttp import web, WSMsgType
from .native import SlotEMeansDiarizer

MODES = ("low_latency", "very_low_latency")


def build_app(engine):
    app = web.Application()
    state = {"busy": False}
    pool = ThreadPoolExecutor(1)

    async def native(fn, *args):
        return await asyncio.get_running_loop().run_in_executor(pool, fn, *args)

    async def index(request):
        return web.Response(text=files("ediar_mlx").joinpath("assets/live.html").read_text(), content_type="text/html")

    async def health(request):
        return web.json_response({"ok": True, "busy": state["busy"], "modes": MODES, "backend": "mlx-swift"})

    async def socket(request):
        ws = web.WebSocketResponse(max_msg_size=2*1024*1024, heartbeat=20)
        await ws.prepare(request)
        if state["busy"]:
            await ws.send_json({"type": "busy"}); await ws.close(); return ws
        state["busy"] = True
        session = None
        queue = asyncio.Queue(maxsize=100)
        queued_bytes = 0
        worker = None
        received = 0

        async def consume():
            nonlocal queued_bytes
            while True:
                pcm = await queue.get()
                if pcm is None: break
                queued_bytes -= len(pcm)
                for update in await native(session.feed, pcm):
                    if not ws.closed: await ws.send_json(update)

        try:
            async for message in ws:
                if worker and worker.done():
                    worker.result()
                if message.type == WSMsgType.TEXT:
                    command = json.loads(message.data)
                    if not isinstance(command, dict): raise ValueError("Expected a JSON object")
                    if command.get("type") == "start":
                        if session is not None: raise ValueError("Session has already started")
                        mode = command.get("mode", "low_latency")
                        if mode not in MODES: raise ValueError("Unknown latency mode")
                        engine.mode = mode
                        session = await native(engine.new_session)
                        worker = asyncio.create_task(consume())
                        await ws.send_json({"type": "ready", "mode": mode,
                                            "latency_s": 1.04 if mode == "low_latency" else 0.64,
                                            "chunk_s": 0.72 if mode == "low_latency" else 0.48})
                    elif command.get("type") == "stop": break
                elif message.type == WSMsgType.BINARY:
                    if session is None: raise ValueError("Start a session before sending PCM")
                    if len(message.data) % 2: raise ValueError("Incomplete PCM sample")
                    if queued_bytes + len(message.data) > 320000 or queue.full():
                        raise ValueError("Audio backlog exceeded 10 seconds; session stopped without dropping audio silently")
                    received += len(message.data)
                    if received > 3*3600*32000: raise ValueError("Maximum session duration is three hours")
                    queued_bytes += len(message.data); queue.put_nowait(message.data)
                elif message.type == WSMsgType.ERROR: break
            if worker:
                # The worker can fail while a producer is waiting for queue space.
                # Race the sentinel write with worker completion to avoid a deadlock.
                sentinel = asyncio.create_task(queue.put(None))
                try:
                    await asyncio.wait([sentinel, worker], return_when=asyncio.FIRST_COMPLETED)
                    if worker.done(): worker.result()
                    await sentinel
                    await worker
                finally:
                    if not sentinel.done(): sentinel.cancel()
                updates = await native(session.feed, None, True)
                for update in updates:
                    if not ws.closed: await ws.send_json(update)
                if not ws.closed:
                    await ws.send_json({"type": "final", "frames": updates[-1]["tau"] if updates else 0})
        except (ValueError, RuntimeError, json.JSONDecodeError) as error:
            if not ws.closed: await ws.send_json({"type": "error", "msg": str(error)})
        finally:
            if worker and not worker.done():
                worker.cancel()
                try: await worker
                except asyncio.CancelledError: pass
            if session: await native(session.close)
            state["busy"] = False
            if not ws.closed: await ws.close()
        return ws

    async def cleanup(app):
        await native(engine.close)
        pool.shutdown(wait=True)
    app.on_cleanup.append(cleanup)
    app.router.add_get("/", index); app.router.add_get("/health", health); app.router.add_get("/ws", socket)
    return app


def serve(models=None, host="127.0.0.1", port=8123):
    logging.basicConfig(level=logging.INFO)
    engine = SlotEMeansDiarizer(model_dir=models)
    logging.info("models ready (native Swift/MLX)")
    web.run_app(build_app(engine), host=host, port=port)
