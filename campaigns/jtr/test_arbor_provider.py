"""Exercise the installed Arbor provider with synthetic loopback responses."""
import asyncio
import json
import os
import time
import unittest
from unittest.mock import patch

import test_proxy


class ArborProviderTest(test_proxy.CampaignProxyTest):
    async def test_guarded_read_timeout(self):
        from arbor.core.llm.openai_responses import OpenAIResponsesProvider

        with patch.dict(os.environ, {"ARBOR_JTR_SOCKET": "test", "JTR_RESPONSE_READ_SECONDS": "900"}):
            provider = OpenAIResponsesProvider(api_key="local-test", timeout=300)
            self.addAsyncCleanup(provider._client.close)
            timeout = provider._client.timeout
            self.assertEqual((timeout.read, timeout.connect, timeout.write, timeout.pool),
                             (900, 300, 300, 300))
            for bad in ("inf", "nan", "", "invalid", "-1", "0"):
                os.environ["JTR_RESPONSE_READ_SECONDS"] = bad
                with self.assertRaises(ValueError):
                    OpenAIResponsesProvider(api_key="local-test")
            del os.environ["ARBOR_JTR_SOCKET"]
            normal = OpenAIResponsesProvider(api_key="local-test", timeout=300)
            self.addAsyncCleanup(normal._client.close)
            self.assertEqual(getattr(normal._client.timeout, "read", normal._client.timeout), 300)

    async def test_guarded_response_identity_and_status(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock
        from arbor.core.llm.openai_responses import OpenAIResponsesProvider

        model = "deepseek-v4.1-flash"
        with patch.dict(os.environ, {"ARBOR_JTR_SOCKET": "test", "JTR_MODEL": model}):
            provider = OpenAIResponsesProvider(model=model, api_key="local-test")
            self.addAsyncCleanup(provider._client.close)
            with patch.object(provider._client.responses, "create", new_callable=AsyncMock) as create:
                for identity, status in [(None, "completed"), ("x-test-2", "completed"),
                                         (model, "failed"), (model, "incomplete"), (model, None)]:
                    create.return_value = SimpleNamespace(model=identity, status=status)
                    with self.assertRaises(ValueError):
                        await provider.create(system="test", messages=[])
                for status in ("completed", "incomplete"):
                    create.return_value = SimpleNamespace(
                        model=model, status=status, output=[],
                        incomplete_details=SimpleNamespace(reason="max_output_tokens"))
                    result = await provider.create(system="test", messages=[])
                    self.assertEqual(result.stop_reason, "end_turn" if status == "completed" else "max_tokens")

    async def test_sdk_retry(self):
        from arbor.core.llm.openai_responses import OpenAIResponsesProvider
        from arbor.core.research_time import research_run

        self.replies = [test_proxy.response(502), test_proxy.response(200, b"{}")]
        events = []
        with patch.dict(os.environ, {
            "ARBOR_JTR_SOCKET": "test", "JTR_JOB_END": str(int(time.time()+600)),
        }):
            provider = OpenAIResponsesProvider(model="x-test-2", api_key="local-test",
                base_url=f"http://127.0.0.1:{self.port}/v1", max_retries=1, timeout=5)
            self.addAsyncCleanup(provider._client.close)
            async def ask(_):
                return await provider.create(system="test", messages=[{"role":"user","content":"x"}])
            with patch.object(provider, "_parse_response", return_value="ok"):
                self.assertEqual(await research_run(ask, None, 6, 0,
                    lambda name, **data: events.append((name,data))), "ok")
        self.assertEqual(len(self.requests), 2)
        self.assertGreater(events[-1][1]["excluded_seconds"], .3)
        self.assertGreater(events[-1][1]["charged_seconds"], 0)

    async def test_arbor_provider_recovers(self):
        from arbor.core.llm.openai_responses import OpenAIResponsesProvider
        from openai import AsyncOpenAI

        payload = {
            "object": "response", "id": "resp_loopback", "created_at": 1,
            "status": "completed", "error": None, "incomplete_details": None,
            "instructions": "Reply with READY.", "model": "x-test-2",
            "output": [{"id": "msg_loopback", "type": "message", "role": "assistant",
                        "status": "completed", "content": [
                            {"type": "output_text", "text": "READY", "annotations": []}]}],
            "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
            "usage": {"input_tokens": 4, "output_tokens": 1, "total_tokens": 5,
                      "input_tokens_details": {"cached_tokens": 0},
                      "output_tokens_details": {"reasoning_tokens": 0}},
        }
        body = json.dumps(payload).encode()
        success = (f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                   f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n").encode() + body
        self.replies = [test_proxy.response(503, b"maintenance"),
                        test_proxy.response(429, retry_after="0.04"), success]

        # Make the SDK's retry count explicit even if Arbor relies on its default.
        # Network calls still go through the real SDK and provider.
        original_init = AsyncOpenAI.__init__
        clients = []

        def initialize(client, *args, **kwargs):
            kwargs["max_retries"] = 0
            original_init(client, *args, **kwargs)
            clients.append(client)

        from arbor.core.research_time import research_run
        events = []
        with patch.object(AsyncOpenAI, "__init__", initialize), patch.dict(os.environ, {
            "ARBOR_JTR_SOCKET": "test", "JTR_JOB_END": str(int(time.time()+600)),
        }):
            try:
                provider = OpenAIResponsesProvider(model="x-test-2", api_key="local-test",
                    base_url=f"http://127.0.0.1:{self.port}/v1", reasoning_effort="medium", timeout=5)
                async def ask(_):
                    return await provider.create(system="Reply with READY.",
                        messages=[{"role": "user", "content": "Reply with READY."}],
                        max_tokens=65536)
                reply = await research_run(ask, None, 6, 0, lambda name, **data: events.append((name,data)))
                self.assertGreaterEqual(events[-1][1]["excluded_seconds"], 0.04)
                self.assertGreater(events[-1][1]["charged_seconds"], 0)
                self.assertAlmostEqual(events[-1][1]["excluded_seconds"],
                                       self.events("finished")[0]["retry_seconds"])
            finally:
                for client in clients:
                    await client.close()

        self.assertTrue(clients)
        self.assertTrue(all(client.max_retries == 0 for client in clients))
        self.assertEqual(reply.model, "x-test-2")
        self.assertEqual(reply.get_text().strip(), "READY")
        self.assertEqual(len(self.requests), 3)
        bodies = [body for _, _, body in self.requests]
        self.assertEqual(bodies, [bodies[0]] * 3)
        submitted = json.loads(bodies[0])
        self.assertEqual(submitted["model"], "x-test-2")
        self.assertEqual(submitted["reasoning"]["effort"], "medium")
        self.assertEqual(len(self.events("started")), 1)
        self.assertEqual([row["status"] for row in self.events("retry_held")], [503, 429])
        self.assertEqual([row["upstream_statuses"] for row in self.events("finished")],
                         [[503, 429, 200]])
        receipts = list(self.receipts.glob("*.json"))
        self.assertEqual(len(receipts), 1)
        self.assertEqual(json.loads(receipts[0].read_text())["reasoning"]["effort"], "medium")


def load_tests(loader, tests, pattern):
    # The base class supplies the same loopback fixture as the standalone tests.
    return unittest.TestSuite([ArborProviderTest("test_arbor_provider_recovers"),
                               ArborProviderTest("test_sdk_retry"),
                               ArborProviderTest("test_guarded_response_identity_and_status"),
                               ArborProviderTest("test_guarded_read_timeout")])


if __name__ == "__main__":
    unittest.main()
