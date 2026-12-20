"""Claude Code CLI provider: each Arbor conversation is one ``claude -p`` session.

Adapted from zeruic/Arbor at eda19d5, alongside our existing JSON CLI transport.

It runs on whichever account the local Claude Code is logged in to, a Claude
subscription included, with no API key. Ported from the cc-arbor backend.

Claude Code is an agent harness that runs tools itself, while Arbor must run
its own. Each conversation (the coordinator, each executor, each one-shot
helper call) therefore owns one Claude Code session whose only tools are
Arbor's, served by a trampoline MCP server (``claude_cli_trampoline``) that
records each call and blocks. ``create`` returns the call to Arbor as a
``tool_use``; Arbor runs it; the next ``create`` hands the real result to the
blocked trampoline and the same CLI turn continues. The model sees genuine tool
calls and results, with its thinking carried across them, as through the API.
Claude Code runs a message's tool calls one at a time, so Arbor receives them
one per turn.

Arbor's contract is stateless: every ``create`` passes the whole history. Each
conversation remembers how much of that history its session holds and delivers
only what Arbor added since. User text Arbor adds after tool results (dashboard
notes, finished background jobs) rides along with the last result, because a
live turn takes no new message. When Arbor rewrites the history from the top
(compaction), a call fails, or a turn can no longer continue, a fresh session is
rebuilt from a tagged transcript of the history: the one degraded path, and the
only place assistant turns become text.

Claude Code is held close to a plain model: no built-in tools, settings,
CLAUDE.md, skills or inherited session state, tools loaded upfront, and an
empty working directory. ``--bare`` would go further but only accepts API-key
auth.
"""

from __future__ import annotations

import asyncio
import atexit
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tiktoken

from .base import LLMProvider, LLMResponse, TextBlock, ToolUseBlock, Usage

TOOL_PREFIX = "mcp__arbor__"
POLL_SECONDS = 0.05

REBUILD_NOTE = (
    "This session was restarted, so the conversation so far is replayed below, oldest "
    "first, one block per turn. <user> blocks are messages to you and the results of "
    "your tool calls (<tool_result>). <assistant> blocks are your own earlier replies, "
    "with the tools you called shown as <tool_call>. Continue from the last block as "
    "the assistant, calling your tools directly."
)

# User choices about which Claude Code account to use, kept when the rest of a
# parent session's variables and any API credentials are dropped.
_KEPT_ENV = {"CLAUDE_CONFIG_DIR", "CLAUDE_CODE_OAUTH_TOKEN"}

# A blocked call lasts as long as Arbor's tool (an executor can run for hours),
# and Arbor enforces its own tool timeouts, so Claude Code's is moved out of the way.
_MCP_TOOL_TIMEOUT_MS = str(7 * 24 * 3600 * 1000)

def cli_env() -> dict[str, str]:
    """The environment for the CLI: the logged-in account and nothing inherited.

    Drops a parent Claude Code session's variables (``CLAUDECODE``,
    ``CLAUDE_EFFORT``, ``AI_AGENT``, its session and socket ids), which would
    carry its effort and session context, and ``ANTHROPIC_*``: ``claude -p``
    always bills an ``ANTHROPIC_API_KEY`` or ``ANTHROPIC_AUTH_TOKEN`` when set,
    ahead of the subscription.
    """
    env = {
        k: v for k, v in os.environ.items()
        if k in _KEPT_ENV or not (k.upper().startswith(("CLAUDE", "ANTHROPIC")) or k == "AI_AGENT")
    }
    env["MCP_TOOL_TIMEOUT"] = _MCP_TOOL_TIMEOUT_MS
    # Load Arbor's tools upfront, as the API path sends them on every call.
    env["ENABLE_TOOL_SEARCH"] = "false"
    return env


@dataclass
class Call:
    index: int  # position in the session's ledger
    name: str
    arguments: dict[str, Any]


@dataclass
class Completion:
    text: str = ""
    calls: list[Call] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    model: str = ""


class ClaudeSession:
    """One conversation held by Claude Code.

    A CLI process lives for one turn: it stays alive, blocked in the trampoline,
    while Arbor runs each tool, and exits when the model ends the turn. The next
    turn resumes the session by id.
    """

    def __init__(self, *, model: str, effort: str | None, system: str,
                 tools: list[dict[str, Any]], timeout: float, executable: str = "claude") -> None:
        self.model, self.effort, self.system = model, effort, system
        self.tool_names = {t["name"] for t in tools}
        self.has_tools = bool(tools)
        self.timeout = timeout
        self.executable = executable
        self.session_id = str(uuid.uuid4())
        self.started = False
        self.process: subprocess.Popen[str] | None = None
        self.reader: threading.Thread | None = None
        self.returned = 0  # ledger calls handed to Arbor, across the session's processes
        self._reset_stream()

        self.state = Path(tempfile.mkdtemp(prefix="arbor-claude-cli-"))
        self.ledger = self.state / "calls.jsonl"
        (self.state / "tools.json").write_text(json.dumps([
            {"name": t["name"], "description": t.get("description", ""), "inputSchema": t["input_schema"]}
            for t in tools
        ]))
        trampoline = {
            "command": sys.executable,
            "args": ["-m", f"{__package__}.claude_cli_trampoline",
                     str(self.state / "tools.json"), str(self.ledger), str(os.getpid())],
        }
        (self.state / "mcp.json").write_text(json.dumps({"mcpServers": {"arbor": trampoline}}))

    def argv(self) -> list[str]:
        # The prompt travels over stdin: a rebuilt conversation can exceed ARG_MAX.
        args = [
            self.executable, "-p", "--model", self.model, "--system-prompt", self.system,
            "--tools", "", "--strict-mcp-config", "--setting-sources", "",
            "--disable-slash-commands", "--permission-mode", "dontAsk",
            "--output-format", "stream-json", "--verbose",
        ]
        if self.has_tools:
            args += ["--mcp-config", str(self.state / "mcp.json"), "--allowedTools", "mcp__arbor"]
        if self.effort:
            args += ["--effort", self.effort]
        return args + (["--resume", self.session_id] if self.started else ["--session-id", self.session_id])

    def send(self, prompt: str) -> Completion:
        """Start a turn and run it until it captures a tool call or ends."""
        if self.process is not None:
            raise RuntimeError("a turn is already in flight; supply its tool result first")
        cwd = self.state / "empty"
        cwd.mkdir(exist_ok=True)
        self.process = subprocess.Popen(
            self.argv(), cwd=cwd, env=cli_env(), text=True,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        self._reset_stream()
        # Written from a thread: a large prompt fills the pipe before the CLI reads it all.
        threading.Thread(target=_feed, args=(self.process, prompt), daemon=True).start()
        self.reader = threading.Thread(target=self.lines.extend, args=(self.process.stdout,), daemon=True)
        self.reader.start()
        self.started = True
        return self.wait()

    def publish(self, index: int, content: str, is_error: bool) -> None:
        """Hand Arbor's real result for call ``index`` to the trampoline."""
        path = Path(f"{self.ledger}.result.{index}")
        # The trampoline acts the moment the path exists, so publish it whole.
        staging = path.with_name(path.name + ".tmp")
        staging.write_text(json.dumps({"content": content, "is_error": is_error}))
        os.replace(staging, path)

    def wait(self) -> Completion:
        """Block until a new tool call is captured or the turn ends."""
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            process = self.process  # terminate() may clear it from another thread
            if process is None:
                return Completion()
            calls = self._captured()
            if len(calls) > self.returned:
                fresh, self.returned = calls[self.returned:], len(calls)
                self._settle()
                return Completion(text=self._take_text(), calls=fresh, model=self.model)
            if process.poll() is not None:
                return self._finish()
            time.sleep(POLL_SECONDS)
        self.terminate()
        raise TimeoutError(f"claude -p timed out after {self.timeout:.0f}s without a reply")

    def terminate(self) -> None:
        """End the turn in flight."""
        process, self.process = self.process, None
        if process is not None:
            process.kill()
            process.wait()
        if self.reader is not None:
            self.reader.join(timeout=5)
            self.reader = None

    def dispose(self) -> None:
        """End the session for good and remove its rendezvous."""
        self.terminate()
        shutil.rmtree(self.state, ignore_errors=True)

    def _finish(self) -> Completion:
        if self.reader is not None:
            self.reader.join(timeout=5)
            self.reader = None
        self.process = None
        text = self._take_text()
        events = _events(self.lines)
        init = next((e for e in events if e.get("type") == "system" and e.get("subtype") == "init"), {})
        result = next((e for e in events if e.get("type") == "result"), None)
        # Raw CLI output can contain thinking blocks. Exceptions enter llm.error.
        if result is None:
            raise RuntimeError("claude -p failed: no result line")
        if result.get("is_error") or result.get("subtype") != "success":
            detail = str(result.get("result", "")).lower()
            category = next((tag for tag in ("usage limit reached", "rate limit", "timed out",
                                             "context length", "service unavailable")
                             if tag in detail), "unsuccessful result")
            raise RuntimeError(f"claude -p failed: {category}")
        # Claude Code answers normally when the tools are missing, so check they arrived.
        if not {TOOL_PREFIX + name for name in self.tool_names}.issubset(init.get("tools", [])):
            raise RuntimeError("claude -p did not give the model Arbor's tools")
        # Usage arrives once per turn: the result covers every model call in it.
        return Completion(text=text, usage=result.get("usage") or {}, model=self.model)

    def _reset_stream(self) -> None:
        self.lines: list[str] = []
        self.scanned = 0  # stdout lines already parsed
        self.texts: list[str] = []  # assistant text not yet handed to Arbor
        self.announced = 0  # tool_use blocks this process has streamed
        self.first_call = self.returned  # ledger position this process started at

    def _scan(self) -> None:
        end = len(self.lines)
        for event in _events(self.lines[self.scanned:end]):
            if event.get("type") == "assistant":
                message = event["message"]
                self.model = message.get("model") or self.model
                for block in message["content"]:
                    if block.get("type") == "text" and block["text"].strip():
                        self.texts.append(block["text"])
                    elif block.get("type") == "tool_use":
                        self.announced += 1
        self.scanned = end

    def _settle(self) -> None:
        """Let the stream catch up with the ledger, so text written before a
        call is handed over with it rather than after its result."""
        deadline = time.monotonic() + 2.0
        self._scan()
        while self.announced < self.returned - self.first_call and time.monotonic() < deadline:
            time.sleep(POLL_SECONDS)
            self._scan()

    def _take_text(self) -> str:
        self._scan()
        text, self.texts = "\n\n".join(self.texts), []
        return text

    def _captured(self) -> list[Call]:
        if not self.ledger.exists():
            return []
        calls = []
        lines = [line for line in self.ledger.read_text().splitlines() if line.strip()]
        for position, line in enumerate(lines):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if position == len(lines) - 1:  # torn tail: the rest lands before the next poll
                    break
                raise
            if row.get("name") not in self.tool_names or not isinstance(row.get("arguments"), dict):
                raise RuntimeError("Invalid native Arbor tool request")
            calls.append(Call(index=row["index"], name=row["name"], arguments=row["arguments"]))
        return calls


@dataclass
class Scope:
    """One Arbor conversation and the session that holds it."""

    key: str
    session: ClaudeSession
    first: str = ""  # fingerprint of the opening message the session was given
    seen: int = 0  # messages of Arbor's history the session already holds
    pending: dict[str, int] = field(default_factory=dict)  # tool_use id -> ledger index
    busy: bool = False  # a create() for it is in flight


class ClaudeNativeProvider(LLMProvider):
    """Messages provider backed by ``claude -p`` sessions.

    One provider serves the coordinator, its executors and the helper calls,
    concurrently, so conversations are kept apart by :class:`Scope`: found by
    the blocked call a history answers, else by system prompt and opening message.
    """

    def __init__(self, model: str = "sonnet", *, timeout: float = 600.0,
                 reasoning_effort: str | None = None, executable: str = "claude", **_ignored: Any) -> None:
        self.model = model
        self.timeout = timeout
        self.reasoning_effort = reasoning_effort
        self.executable = executable
        self.scopes: dict[str, Scope] = {}
        self._enc = tiktoken.get_encoding("cl100k_base")
        atexit.register(self.close)

    async def create(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 16384,
    ) -> LLMResponse:
        scope = self._scope_for(system, messages, tools or [])
        scope.busy = True
        try:
            return await self._advance(scope, messages, tools or [])
        finally:
            scope.busy = False

    def release(self, system: str, messages: list[dict[str, Any]]) -> None:
        """The agent loop holding this conversation ended: end a turn still
        blocked on a call whose result will never come."""
        scope, _ = self._find(system, messages)
        if scope is not None:
            scope.session.dispose()
            del self.scopes[scope.key]

    async def _advance(self, scope: Scope, messages: list[dict[str, Any]],
                       tools: list[dict[str, Any]]) -> LLMResponse:
        first = _fingerprint(messages[0])
        session = scope.session
        # Arbor edits earlier messages in place (pruning, light compaction) but
        # only appends after them; the session keeps its own copy of the rest.
        fresh = messages[scope.seen:] if first == scope.first else []
        owed = [b for m in fresh if m.get("role") == "user" for b in _blocks(m.get("content"))
                if b.get("type") == "tool_result" and b.get("tool_use_id") in scope.pending]
        note = _user_text(fresh)
        try:
            if owed and session.process is not None:
                for block in owed:
                    content = _text(block.get("content"))
                    if note and block is owed[-1]:
                        content = f"{content}\n\n{note}"
                    session.publish(scope.pending.pop(block["tool_use_id"]), content, bool(block.get("is_error")))
                completion = await asyncio.to_thread(session.wait)
            elif note and not owed and session.started and session.process is None:
                completion = await asyncio.to_thread(session.send, note)
            else:
                # A first turn, or one the session cannot continue: a rewritten
                # history, a result for a turn that ended, a call Arbor discarded.
                if session.started:
                    session = self._rebuild(scope, tools)
                has_replies = any(m.get("role") == "assistant" for m in messages)
                prompt = transcript(messages) if has_replies else _user_text(messages)
                completion = await asyncio.to_thread(session.send, prompt)
        except BaseException:
            self._rebuild(scope, tools)  # the turn's state is unknown; the next call starts over
            raise
        response = self._response(scope, completion)
        scope.first = first
        scope.seen = len(messages) + (1 if response.raw_content else 0)
        return response

    def _find(self, system: str, messages: list[dict[str, Any]]) -> tuple[Scope | None, str]:
        key = hashlib.sha256(f"{system}\x1f{_fingerprint(messages[0]) if messages else ''}".encode()).hexdigest()
        # A history answering a session's blocked call is that conversation,
        # even after compaction has replaced its opening message.
        answered = {b.get("tool_use_id") for m in messages for b in _blocks(m.get("content"))
                    if b.get("type") == "tool_result"}
        for scope in self.scopes.values():
            if not scope.busy and answered & scope.pending.keys():
                return scope, key
        scope = self.scopes.get(key)
        return (scope if scope is not None and not scope.busy else None), key

    def _scope_for(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Scope:
        scope, key = self._find(system, messages)
        if scope is not None:
            if scope.key != key and key not in self.scopes:  # its opening message was compacted
                self.scopes[key] = self.scopes.pop(scope.key)
                scope.key = key
            return scope
        if key in self.scopes:  # a twin with the same prompt and opening is mid-call
            key = f"{key}:{uuid.uuid4().hex}"
        scope = Scope(key=key, session=self._session(system, tools))
        self.scopes[key] = scope
        return scope

    def _session(self, system: str, tools: list[dict[str, Any]]) -> ClaudeSession:
        return ClaudeSession(model=self.model, effort=self.reasoning_effort, system=system,
                             tools=tools, timeout=self.timeout, executable=self.executable)

    def _rebuild(self, scope: Scope, tools: list[dict[str, Any]]) -> ClaudeSession:
        scope.session.dispose()
        scope.pending.clear()
        scope.session = self._session(scope.session.system, tools)
        return scope.session

    def _response(self, scope: Scope, completion: Completion) -> LLMResponse:
        content: list[Any] = []
        raw: list[dict[str, Any]] = []
        if completion.text:
            content.append(TextBlock(text=completion.text))
            raw.append({"type": "text", "text": completion.text})
        for call in completion.calls:
            use_id = f"toolu_{uuid.uuid4().hex[:24]}"
            scope.pending[use_id] = call.index
            content.append(ToolUseBlock(id=use_id, name=call.name, input=call.arguments))
            raw.append({"type": "tool_use", "id": use_id, "name": call.name, "input": call.arguments})
        usage = completion.usage
        return LLMResponse(
            content=content,
            stop_reason="tool_use" if completion.calls else "end_turn",
            usage=Usage(
                input_tokens=usage.get("input_tokens", 0),
                output_tokens=usage.get("output_tokens", 0),
                cache_read_tokens=usage.get("cache_read_input_tokens", 0),
                cache_creation_tokens=usage.get("cache_creation_input_tokens", 0),
            ),
            model=completion.model or self.model,
            raw_content=raw,
        )

    def count_tokens(self, text: str) -> int:
        return len(self._enc.encode(text))

    def close(self) -> None:
        """End every session, so no CLI is left blocked on a tool call."""
        for scope in self.scopes.values():
            scope.session.dispose()
        self.scopes.clear()


def transcript(messages: list[dict[str, Any]]) -> str:
    """A rebuild prompt: the history as one tagged block per turn; thinking is dropped."""
    tool_names: dict[str, str] = {}
    blocks = [REBUILD_NOTE]
    for msg in messages:
        parts = []
        for blk in _blocks(msg.get("content")):
            kind = blk.get("type")
            if kind == "text":
                parts.append(blk["text"])
            elif kind == "tool_use":
                tool_names[blk["id"]] = blk["name"]
                args = json.dumps(blk.get("input") or {}, ensure_ascii=False)
                parts.append(f'<tool_call name="{blk["name"]}">{args}</tool_call>')
            elif kind == "tool_result":
                name = tool_names.get(blk.get("tool_use_id"), "")
                error = ' error="true"' if blk.get("is_error") else ""
                parts.append(f'<tool_result name="{name}"{error}>\n{_text(blk.get("content"))}\n</tool_result>')
        role = msg["role"]
        blocks.append(f"<{role}>\n" + "\n".join(parts) + f"\n</{role}>")
    return "\n\n".join(blocks)


def _user_text(messages: list[dict[str, Any]]) -> str:
    """New user turns for a session; tool results travel through the trampoline."""
    return "\n\n".join(
        b["text"] for m in messages if m.get("role") == "user"
        for b in _blocks(m.get("content")) if b.get("type") == "text" and b["text"].strip()
    )


def _fingerprint(message: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(message, sort_keys=True, default=str).encode()).hexdigest()


def _feed(process: subprocess.Popen[str], prompt: str) -> None:
    try:
        assert process.stdin is not None
        process.stdin.write(prompt)
        process.stdin.close()
    except (BrokenPipeError, OSError):
        pass  # the CLI died early; wait() reports it


def _events(lines: list[str]) -> list[dict[str, Any]]:
    events = []
    for line in lines:
        if line.startswith("{"):
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return events


def _blocks(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return [b for b in content or [] if isinstance(b, dict)]


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(b.get("text", "") for b in content or [] if isinstance(b, dict))
