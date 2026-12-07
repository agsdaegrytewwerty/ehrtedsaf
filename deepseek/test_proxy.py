import asyncio
import os
import unittest

os.environ["DEEPSEEK_WORKER_TOKEN"] = "a" * 32
import proxy
import websockets


class ProxyTest(unittest.IsolatedAsyncioTestCase):
    async def test_authorization_and_binary_forwarding(self):
        async def echo(reader, writer):
            try:
                while data := await reader.read(65536):
                    writer.write(data)
                    await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        tcp = await asyncio.start_server(echo, "127.0.0.1", 50052)
        async with tcp, websockets.serve(proxy.bridge, "127.0.0.1", 0, max_size=None) as server:
            port = server.sockets[0].getsockname()[1]
            async with websockets.connect(f"ws://127.0.0.1:{port}") as client:
                with self.assertRaises(websockets.exceptions.ConnectionClosedError) as error:
                    await client.recv()
                self.assertEqual(error.exception.code, 1008)
            async with websockets.connect(f"ws://127.0.0.1:{port}", extra_headers={"Authorization": "Bearer " + "a" * 32}) as client:
                payload = bytes(range(256)) * 1024
                await client.send(payload)
                result = bytearray()
                while len(result) < len(payload):
                    result.extend(await client.recv())
                self.assertEqual(result, payload)


if __name__ == "__main__":
    unittest.main()
