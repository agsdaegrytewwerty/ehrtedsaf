#!/usr/bin/env python3
"""Authenticated WebSocket bridge to an RPC server bound to loopback only."""
import asyncio
import hmac
import os
import signal
import sys

import websockets

TOKEN = os.environ.get("DEEPSEEK_WORKER_TOKEN", "")
if len(TOKEN) < 32:
    sys.exit("DEEPSEEK_WORKER_TOKEN must contain at least 32 characters")


async def bridge(ws, _path):
    authorization = ws.request_headers.get("Authorization", "")
    if not hmac.compare_digest(authorization, "Bearer " + TOKEN):
        await ws.close(code=1008, reason="unauthorized")
        return
    reader, writer = await asyncio.open_connection("127.0.0.1", 50052)

    async def to_rpc():
        async for message in ws:
            if not isinstance(message, bytes):
                raise ValueError("binary frames required")
            writer.write(message)
            await writer.drain()

    async def from_rpc():
        while True:
            data = await reader.read(1024 * 1024)
            if not data:
                break
            await ws.send(data)

    try:
        tasks = [asyncio.create_task(to_rpc()), asyncio.create_task(from_rpc())]
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        writer.close()
        await writer.wait_closed()


async def main():
    proc = await asyncio.create_subprocess_exec("/opt/llama/bin/ggml-rpc-server", "-H", "127.0.0.1", "-p", "50052", "-c")
    try:
        async with websockets.serve(bridge, "0.0.0.0", 8000, max_size=None, compression=None, ping_interval=20):
            code = await proc.wait()
            raise RuntimeError(f"RPC server exited with {code}")
    finally:
        if proc.returncode is None:
            proc.send_signal(signal.SIGTERM)
            await proc.wait()


if __name__ == "__main__":
    asyncio.run(main())
