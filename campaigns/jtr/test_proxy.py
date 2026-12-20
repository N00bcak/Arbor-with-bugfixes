"""Campaign proxy integration checks. Run with python3 -B -m unittest -v."""
import asyncio
import contextlib
from email.utils import formatdate
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from proxy import EndpointProxy, GlobalBackoffGate, PerRequestBackoff, parse_retry_after


REQUEST = b'{"model":"x-test-2","input":[{"type":"reasoning"},{"type":"message"}]}'
SUCCESS = b"event: response.completed\ndata: {}\n\n"


def response(status, body=b"", retry_after=None, length=None):
    headers = [f"HTTP/1.1 {status} Test", f"Content-Length: {len(body) if length is None else length}"]
    if retry_after is not None:
        headers.append(f"Retry-After: {retry_after}")
    return ("\r\n".join(headers) + "\r\n\r\n").encode() + body


class CampaignProxyTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log = self.root / "audit.jsonl"
        self.receipts = self.root / "receipts"
        self.receipts.mkdir()
        env = patch.dict(os.environ, {
            "DMT_PROXY_RETRY_INITIAL_SECONDS": "0.005", "DMT_PROXY_RETRY_MAX_SECONDS": "0.01",
            "DMT_PROXY_RETRY_BUDGET_SECONDS": "2", "OPENAI_API_KEY": "local-test",
            "SOCLAAS_TKAI_API_KEY": "upstream-test", "ARBOR_PROVIDER_RECEIPTS": str(self.receipts),
        })
        env.start()
        self.addCleanup(env.stop)
        self.requests = []
        self.replies = []
        self.release = asyncio.Event()
        self.peer_tasks = set()
        upstream = await asyncio.start_server(self.serve, "127.0.0.1", 0)
        self.addAsyncCleanup(upstream.wait_closed)
        self.addCleanup(upstream.close)
        self.proxy = EndpointProxy(upstream=f"http://127.0.0.1:{upstream.sockets[0].getsockname()[1]}",
                                   max_concurrent=1, log_path=str(self.log))
        await self.proxy.start("127.0.0.1", 0)
        self.port = self.proxy.server.sockets[0].getsockname()[1]
        self.addAsyncCleanup(self.teardown_proxy)

    async def teardown_proxy(self):
        self.release.set()
        await self.proxy.close()
        if self.peer_tasks:
            await asyncio.gather(*self.peer_tasks)

    async def serve(self, reader, writer):
        task = asyncio.current_task()
        self.peer_tasks.add(task)
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            length = next(int(v.split(b":", 1)[1]) for v in head.splitlines()
                          if v.lower().startswith(b"content-length:"))
            body = await reader.readexactly(length)
            index = len(self.requests)
            self.requests.append((time.monotonic(), head, body))
            reply = self.replies[min(index, len(self.replies) - 1)]
            if callable(reply):
                await reply(writer)
            else:
                writer.write(reply)
                await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()
            self.peer_tasks.discard(task)

    async def start_request(self, body=REQUEST, key="local-test", path="/v1/responses"):
        reader, writer = await asyncio.open_connection("127.0.0.1", self.port)
        writer.write((f"POST {path} HTTP/1.1\r\nAuthorization: Bearer {key}\r\n"
                      f"Content-Length: {len(body)}\r\n\r\n").encode() + body)
        await writer.drain()
        return reader, writer

    async def fetch(self, **kwargs):
        reader, writer = await self.start_request(**kwargs)
        try:
            return await asyncio.wait_for(reader.read(), timeout=4)
        finally:
            writer.close()
            await writer.wait_closed()

    def events(self, name):
        if not self.log.exists():
            return []
        return [r for line in self.log.read_text().splitlines()
                if (r := json.loads(line))["event"] == name]

    async def wait_for_event(self, name, count=1):
        async with asyncio.timeout(2):
            while len(self.events(name)) < count:
                await asyncio.sleep(0.002)

    async def test_mixed_transients_replay_exact_body_one_receipt(self):
        async def incomplete_error(writer):
            writer.write(response(503, b"maintenance", retry_after="0.04", length=999))
            await writer.drain()
            await self.release.wait()

        self.replies = [incomplete_error, response(503), response(429, retry_after="0.04"),
                        response(200, SUCCESS)]
        data = await self.fetch()
        self.assertTrue(data.startswith(b"HTTP/1.1 200"))
        self.assertTrue(data.endswith(SUCCESS))
        self.assertEqual(data.count(b"HTTP/1.1"), 1)
        self.assertEqual(len(self.requests), 4)
        for _, headers, body in self.requests:
            self.assertEqual(body, REQUEST)
            self.assertIn(b"Authorization: Bearer upstream-test", headers)
            self.assertNotIn(b"local-test", headers)
        for index in (0, 2):
            self.assertGreaterEqual(self.requests[index + 1][0] - self.requests[index][0], 0.038)
        receipts = list(self.receipts.iterdir())
        self.assertEqual(len(receipts), 1)
        self.assertEqual(json.loads(receipts[0].read_text())["input"], [{"type": "message"}])
        self.assertEqual(self.events("finished")[0]["upstream_statuses"], [503, 503, 429, 200])
        self.assertEqual(len(self.events("retry_held")), 3)

    async def test_global_429_pauses_new_requests(self):
        self.replies = [response(429, retry_after="0.09"), response(200)]
        first = asyncio.create_task(self.fetch())
        await self.wait_for_event("retry_held")
        second = asyncio.create_task(self.fetch())
        await asyncio.sleep(0.02)
        self.assertEqual(len(self.requests), 1)
        self.assertTrue(all(r.startswith(b"HTTP/1.1 200") for r in await asyncio.gather(first, second)))
        self.assertEqual(len(self.requests), 3)
        self.assertGreaterEqual(self.requests[1][0] - self.requests[0][0], 0.088)

    async def test_503_releases_concurrency_slot(self):
        self.replies = [response(503, retry_after="0.3"), response(200)]
        first = asyncio.create_task(self.fetch())
        await self.wait_for_event("retry_held")
        self.assertTrue((await self.fetch()).startswith(b"HTTP/1.1 200"))
        self.assertFalse(first.done())
        self.assertTrue((await first).startswith(b"HTTP/1.1 200"))

    async def test_persistent_503_hits_deadline(self):
        self.proxy.retry_budget = 0.12
        self.replies = [response(503, b"maintenance")]
        data = await self.fetch()
        self.assertTrue(data.startswith(b"HTTP/1.1 504"))
        self.assertGreater(len(self.requests), 1)
        self.assertEqual(self.events("finished")[0]["final_outcome"], "retry_deadline_exhausted")

    async def test_retry_budget_covers_stalled_retry_headers(self):
        async def stall(writer):
            await self.release.wait()

        self.proxy.retry_budget = 0.1
        self.replies = [response(503), stall]
        self.assertTrue((await self.fetch()).startswith(b"HTTP/1.1 504"))
        self.assertEqual(len(self.requests), 2)

    async def test_retry_budget_covers_gate_wait_on_first_send(self):
        self.proxy.retry_budget = 0.05
        self.proxy.gate.block(1)
        self.assertTrue((await self.fetch()).startswith(b"HTTP/1.1 504"))
        self.assertEqual(len(self.requests), 0)

    async def test_recovered_stream_can_outlive_retry_budget(self):
        async def slow_body(writer):
            writer.write(response(200, length=len(SUCCESS)))
            await writer.drain()
            await asyncio.sleep(0.15)
            writer.write(SUCCESS)
            await writer.drain()

        self.proxy.retry_budget = 0.08
        self.replies = [response(503), slow_body]
        self.assertTrue((await self.fetch()).endswith(SUCCESS))
        self.assertEqual(self.events("finished")[0]["final_outcome"], "forwarded")

    async def test_disconnect_during_hold_stops_retries(self):
        self.replies = [response(503, retry_after="0.1")]
        _, writer = await self.start_request()
        await self.wait_for_event("retry_held")
        writer.close()
        await writer.wait_closed()
        await self.wait_for_event("finished")
        await asyncio.sleep(0.12)
        self.assertEqual(len(self.requests), 1)
        self.assertTrue(self.events("finished")[0]["client_cancelled"])

    async def test_reset_signals_cancellation(self):
        reader = asyncio.StreamReader()
        reader.set_exception(ConnectionResetError())
        disconnected = asyncio.Event()
        sleeper = asyncio.create_task(asyncio.sleep(3))
        await self.proxy.watch_disconnect(reader, disconnected, sleeper)
        with self.assertRaises(asyncio.CancelledError):
            await sleeper
        self.assertTrue(disconnected.is_set())

    async def test_non_transient_and_truncated_stream_are_single_attempts(self):
        self.replies = [response(403, b"denied"), response(200, b"partial", length=100)]
        first = await self.fetch()
        self.assertTrue(first.startswith(b"HTTP/1.1 403"))
        self.assertTrue(first.endswith(b"denied"))
        second = await self.fetch()
        self.assertTrue(second.startswith(b"HTTP/1.1 200"))
        self.assertTrue(second.endswith(b"partial"))
        self.assertEqual(second.count(b"HTTP/1.1"), 1)
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(self.events("finished")[-1]["final_outcome"], "upstream_stream_error")

    async def test_guard_rejects_without_upstream_request_or_receipt(self):
        for params, expected in [({"key": "wrong"}, 403), ({"path": "/v1/chat"}, 403),
                                 ({"body": b'{"model":"other"}'}, 400)]:
            self.assertTrue((await self.fetch(**params)).startswith(f"HTTP/1.1 {expected}".encode()))
        self.assertEqual(self.requests, [])
        self.assertEqual(list(self.receipts.iterdir()), [])

    async def test_flash_profile_binds_one_model_and_effort(self):
        model = "deepseek-v4.1-flash"
        with self.assertRaises(ValueError):
            EndpointProxy(upstream="http://localhost", model="other")
        self.proxy.model, self.proxy.effort = model, "high"
        for bad in ({"model": "x-test-2", "reasoning": {"effort": "high"}},
                    {"model": model}, {"model": model, "reasoning": "high"},
                    {"model": model, "reasoning": {"effort": "medium"}}):
            self.assertTrue((await self.fetch(body=json.dumps(bad).encode())).startswith(b"HTTP/1.1 400"))
        self.assertEqual(self.requests, [])
        self.assertEqual(list(self.receipts.iterdir()), [])
        self.replies = [response(200, SUCCESS)]
        body = json.dumps({"model": model, "reasoning": {"effort": "high"}, "input": []}).encode()
        self.assertTrue((await self.fetch(body=body)).startswith(b"HTTP/1.1 200"))
        self.assertEqual(self.requests[0][-1], body)
        receipt, = self.receipts.glob("*.json")
        self.assertEqual(json.loads(receipt.read_text())["model"], model)

    def test_retry_after_parsing_and_backoff(self):
        self.assertEqual(parse_retry_after("9"), 9)
        with patch("proxy.time.time", return_value=100):
            self.assertEqual(parse_retry_after(formatdate(112, usegmt=True)), 12)
        self.assertIsNone(parse_retry_after("soon"))
        for backoff in (PerRequestBackoff, GlobalBackoffGate):
            b = backoff(initial_seconds=1, max_seconds=4, random_value=lambda: 1)
            if isinstance(b, PerRequestBackoff):
                self.assertEqual([b.duration(i) for i in range(1, 6)], [1, 2, 4, 4, 4])
            else:
                seconds = b.block(8)
                self.assertLessEqual(seconds, 8)
                self.assertGreater(seconds, 7.9)


if __name__ == "__main__":
    unittest.main()
