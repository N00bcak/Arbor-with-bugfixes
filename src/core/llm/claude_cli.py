"""Claude Code print-mode transport. Arbor owns the tool loop."""

import asyncio
import json
import os
import tempfile
from pathlib import Path

from .base import LLMProvider, LLMResponse, TextBlock, ToolUseBlock, Usage, make_tool_use_id

_REPLY_SCHEMA = {
    "type": "object",
    "properties": {
        "text": {"type": "string"},
        "tool_calls": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "arguments_json": {"type": "string"}},
                "required": ["name", "arguments_json"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["text", "tool_calls"],
    "additionalProperties": False,
}


class ClaudeCLIProvider(LLMProvider):
    def __init__(self, model: str, timeout: float, effort: str | None = None):
        self.model = model
        self.timeout = timeout
        self.effort = effort

    def count_tokens(self, text: str) -> int:
        return (len(text) + 3) // 4

    async def create(self, *, system, messages, tools=None, max_tokens=16384):
        rules = (
            "Continue the supplied conversation as the assistant. To request an Arbor "
            "tool, return its exact name and a JSON object encoded as arguments_json. "
            "Arbor executes tool calls and supplies results in the next request. "
            "Return an empty tool_calls array for a final response."
        )
        prompt = json.dumps({"tools": tools or [], "messages": messages}, ensure_ascii=False)
        system = f"{system}\n\n{rules}"
        socket_path = os.environ.get("ARBOR_CLAUDE_SOCKET")
        if socket_path:
            reader, writer = await asyncio.open_unix_connection(socket_path)
            try:
                request = json.dumps({"system": system, "prompt": prompt}, ensure_ascii=False)
                writer.write(request.encode("utf-8"))
                writer.write_eof()
                await writer.drain()
                wire = await asyncio.wait_for(reader.read(), timeout=self.timeout)
                returncode, stdout, stderr = json.loads(wire)
                stdout, stderr = stdout.encode(), stderr.encode()
            finally:
                writer.close()
                await writer.wait_closed()
        else:
            returncode, stdout, stderr = await invoke_claude(
                system, prompt, self.model, self.timeout, max_tokens, self.effort,
            )

        try:
            result = json.loads(stdout)
        except ValueError as exc:
            detail = (stderr or stdout).decode(errors="replace").strip()
            raise RuntimeError(f"claude -p returned invalid JSON (exit {returncode}): {detail[:500]}") from exc
        if returncode or result.get("is_error") or result.get("subtype") != "success":
            detail = result.get("errors") or result.get("result") or stderr.decode(errors="replace")
            raise RuntimeError(f"claude -p failed (exit {returncode}): {str(detail)[:500]}")

        reply = result["structured_output"]
        content = [TextBlock(reply["text"])] if reply["text"] else []
        names = {tool["name"] for tool in tools or []}
        for call in reply["tool_calls"]:
            arguments = json.loads(call["arguments_json"])
            if call["name"] not in names or not isinstance(arguments, dict):
                raise ValueError(f"Invalid Arbor tool call from claude -p: {call['name']!r}")
            content.append(ToolUseBlock(make_tool_use_id(), call["name"], arguments))

        usage = result.get("usage") or {}
        return LLMResponse(
            content=content,
            stop_reason="tool_use" if reply["tool_calls"] else "end_turn",
            raw_content=[vars(block).copy() for block in content],
            model=next(iter(result.get("modelUsage") or {}), self.model),
            usage=Usage(
                input_tokens=usage.get("input_tokens", 0),
                output_tokens=usage.get("output_tokens", 0),
                cache_read_tokens=usage.get("cache_read_input_tokens", 0),
                cache_creation_tokens=usage.get("cache_creation_input_tokens", 0),
            ),
        )


async def invoke_claude(system, prompt, model, timeout, max_tokens, effort=None):
    env = dict(os.environ, CLAUDE_CODE_MAX_OUTPUT_TOKENS=str(max_tokens))
    env.pop("CLAUDECODE", None)
    # The empty directory avoids loading project instructions from the task worktree.
    with tempfile.TemporaryDirectory(prefix="arbor-claude-") as cwd:
        system_path = Path(cwd) / "system.txt"
        system_path.write_text(system, encoding="utf-8")
        proc = await asyncio.create_subprocess_exec(
            "claude", "-p", "--model", model, "--output-format", "json",
            *(["--effort", effort] if effort else []),
            "--no-session-persistence", "--setting-sources", "",
            "--strict-mcp-config", "--tools", "", "--disable-slash-commands",
            "--system-prompt-file", str(system_path),
            "--json-schema", json.dumps(_REPLY_SCHEMA),
            cwd=cwd, env=env, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(prompt.encode("utf-8")), timeout=timeout,
            )
        except (TimeoutError, asyncio.CancelledError):
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
            await proc.wait()
            raise

    return proc.returncode, stdout, stderr
