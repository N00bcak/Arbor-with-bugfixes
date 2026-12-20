"""Only public actions and metadata should reach observers."""
import asyncio
import json

from arbor.cli.companion import _render_message
from arbor.core.agent import Agent
from arbor.core.config import AgentConfig
from arbor.core.llm.base import LLMResponse, ThinkingBlock, ToolUseBlock, Usage
from arbor.core.tools.base import Tool
from arbor.events.bus import EventBus
from arbor.events.subscribers.file_logger import JsonlFileLogger


def test_reasoning_is_private_while_tools_and_usage_are_visible(tmp_path, caplog, capsys):
    marker = "private-marker-823"
    blocks = [
        {"type": "thinking", "thinking": marker, "signature": "signed"},
        {"type": "redacted_thinking", "data": marker},
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": marker}]},
    ]
    tool = ToolUseBlock(id="id1", name="Observe", input={})
    raw = [*blocks, vars(tool)]

    class Provider:
        model = "scripted"
        count_tokens = staticmethod(len)

        async def create(self, **kwargs):
            if len(kwargs["messages"]) > 1:
                assert kwargs["messages"][-2]["content"] == raw
                raise ValueError(marker)
            return LLMResponse([ThinkingBlock(marker), tool], "tool_use",
                               usage=Usage(output_tokens=42), raw_content=raw)

    class Observe(Tool):
        name, description, input_schema = "Observe", "read", {"type": "object", "properties": {}}
        is_read_only = True

        async def execute(self, **_):
            return "public observation"

    bus = EventBus()
    seen = []
    bus.on_all(lambda e: seen.append(e.type))
    file = tmp_path / "events.jsonl"
    with JsonlFileLogger(file) as logger:
        logger.attach(bus)
        bus.emit("llm.thinking_delta", {"text": marker})
        asyncio.run(bus.aemit("llm.thinking_delta", {"text": marker}))
        config = AgentConfig(cwd=str(tmp_path), event_bus=bus, auto_git=False,
                             max_turns=2, llm_retry_attempts=1)
        agent = Agent(provider=Provider(), tools=[Observe(cwd=str(tmp_path))],
                      system_prompt="test", config=config)
        asyncio.run(agent.run("observe"))
    content = file.read_text()
    output = capsys.readouterr()
    assert marker not in caplog.text + output.out + output.err
    assert marker not in content and "llm.thinking_delta" not in seen
    assert {"tool.start", "tool.end", "llm.call", "llm.error"} <= set(seen)
    assert "public observation" in content
    assert "provider ValueError" in content
    assert any(r["data"]["output_tokens"] == 42 for r in map(json.loads, content.splitlines())
               if r["type"] == "llm.call")
    assert agent.messages[1]["content"] == raw
    assert "Observe" in _render_message(agent.messages[1])
    for value in [*blocks, raw, [{"type": "tool_result", "content": blocks}]]:
        assert marker not in _render_message({"role": "assistant", "content": value})
