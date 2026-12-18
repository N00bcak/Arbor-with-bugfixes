"""Exercise the installed Arbor provider with synthetic loopback responses."""
import asyncio
import json
import unittest
from unittest.mock import patch

import test_proxy


class ArborProviderTest(test_proxy.CampaignProxyTest):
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

        with patch.object(AsyncOpenAI, "__init__", initialize):
            try:
                provider = OpenAIResponsesProvider(model="x-test-2", api_key="local-test",
                    base_url=f"http://127.0.0.1:{self.port}/v1", reasoning_effort="medium", timeout=5)
                reply = await asyncio.wait_for(provider.create(system="Reply with READY.",
                    messages=[{"role": "user", "content": "Reply with READY."}],
                    max_tokens=65536), timeout=6)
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
    return unittest.TestSuite([ArborProviderTest("test_arbor_provider_recovers")])


if __name__ == "__main__":
    unittest.main()
