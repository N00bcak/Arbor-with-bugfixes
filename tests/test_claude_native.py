"""claude-native provider: trampoline, session and conversation routing (no model calls)."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
import time

import pytest

from arbor.core import resolve_backend
from arbor.core.agent import Agent
from arbor.core.config import AgentConfig
from arbor.core.llm.base import LLMResponse, TextBlock, ToolUseBlock, Usage
from arbor.core.llm.claude_native import (
    REBUILD_NOTE, Call, ClaudeNativeProvider, ClaudeSession, Completion, cli_env, transcript,
)
from arbor.core.tools.base import Tool

TOOL = {"name": "TreeView", "description": "View the tree.",
        "input_schema": {"type": "object", "properties": {"format": {"type": "string"}}}}


def _executable(tmp_path, body: str) -> str:
    script = tmp_path / "claude"
    script.write_text("#!/usr/bin/env python3\nimport json, subprocess, sys, time\n" + body)
    script.chmod(0o755)
    return str(script)


# A stand-in for Claude Code toward the trampoline: it launches the MCP server
# from --mcp-config, makes one TreeView call, blocks for the result and echoes
# it; a resumed turn echoes its prompt.
FAKE_CLAUDE = """
args = sys.argv
prompt = sys.stdin.read()
emit = lambda e: (print(json.dumps(e)), sys.stdout.flush())
say = lambda i, block: emit({"type": "assistant", "message": {"id": i, "model": "fake-model", "content": [block]}})
emit({"type": "system", "subtype": "init", "tools": ["mcp__arbor__TreeView"]})
if "--resume" in args:
    say("m3", {"type": "text", "text": "You said: " + prompt})
else:
    cfg = json.load(open(args[args.index("--mcp-config") + 1]))["mcpServers"]["arbor"]
    server = subprocess.Popen([cfg["command"]] + cfg["args"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    def rpc(i, method, params):
        server.stdin.write(json.dumps({"jsonrpc": "2.0", "id": i, "method": method, "params": params}) + "\\n")
        server.stdin.flush()
        return json.loads(server.stdout.readline())
    rpc(1, "initialize", {})
    say("m1", {"type": "text", "text": "Checking the tree."})
    say("m1", {"type": "tool_use", "id": "x", "name": "mcp__arbor__TreeView", "input": {"format": "constraints"}})
    result = rpc(2, "tools/call", {"name": "TreeView", "arguments": {"format": "constraints"}})
    say("m2", {"type": "text", "text": "Got: " + result["result"]["content"][0]["text"]})
    server.kill()
emit({"type": "result", "subtype": "success", "is_error": False, "usage": {"output_tokens": 9}})
"""


# ── trampoline ──────────────────────────────────────────────────────────────

def _serve(tmp_path, owner: int):
    (tmp_path / "tools.json").write_text(json.dumps([{"name": "TreeView", "inputSchema": {"type": "object"}}]))
    return subprocess.Popen(
        [sys.executable, "-m", "arbor.core.llm.claude_cli_trampoline",
         str(tmp_path / "tools.json"), str(tmp_path / "calls.jsonl"), str(owner)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )


def _rpc(server, request_id: int, method: str, params: dict | None = None) -> None:
    server.stdin.write(json.dumps({"jsonrpc": "2.0", "id": request_id, "method": method,
                                   "params": params or {}}) + "\n")
    server.stdin.flush()


def test_trampoline_lists_tools_and_answers_a_call_with_the_supplied_result(tmp_path) -> None:
    server = _serve(tmp_path, os.getpid())
    try:
        _rpc(server, 1, "tools/list")
        assert json.loads(server.stdout.readline())["result"]["tools"][0]["name"] == "TreeView"

        _rpc(server, 2, "tools/call", {"name": "TreeView", "arguments": {"format": "constraints"}})
        # This session reads the ledger from _serve, which exposes TreeView.
        session = ClaudeSession(model="m", effort=None, system="S", tools=[TOOL], timeout=5)
        session.ledger = tmp_path / "calls.jsonl"
        while not session._captured():
            time.sleep(0.02)
        assert session._captured() == [Call(index=0, name="TreeView", arguments={"format": "constraints"})]
        session.publish(0, "ROOT only", False)
        reply = json.loads(server.stdout.readline())
        assert (reply["id"], reply["result"]["content"][0]["text"]) == (2, "ROOT only")
        session.dispose()
    finally:
        server.kill()
        server.wait()


def test_a_blocked_trampoline_exits_when_arbor_dies(tmp_path) -> None:
    owner = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    server = _serve(tmp_path, owner.pid)
    _rpc(server, 1, "tools/call", {"name": "TreeView", "arguments": {}})
    while not (tmp_path / "calls.jsonl").exists():
        time.sleep(0.02)
    owner.kill()
    owner.wait()
    assert server.wait(timeout=10) == 0


def test_call_ids_stay_unique_across_trampoline_processes(tmp_path) -> None:
    from arbor.core.llm.claude_cli_trampoline import reserve

    ledger = str(tmp_path / "calls.jsonl")
    assert reserve(ledger) == 0
    other = subprocess.run(
        [sys.executable, "-c", f"from arbor.core.llm.claude_cli_trampoline import reserve; print(reserve({ledger!r}))"],
        capture_output=True, text=True, check=True)
    assert other.stdout.strip() == "1"


# ── session, against a stand-in CLI ─────────────────────────────────────────

def test_a_session_suspends_on_a_call_continues_with_the_result_and_resumes(tmp_path) -> None:
    session = ClaudeSession(model="m", effort=None, system="SYS", tools=[TOOL], timeout=20,
                            executable=_executable(tmp_path, FAKE_CLAUDE))

    first = session.send("Research.")
    assert (first.text, first.calls) == ("Checking the tree.",
                                         [Call(index=0, name="TreeView", arguments={"format": "constraints"})])
    assert session.process is not None  # still blocked in the trampoline

    session.publish(0, "ROOT only", False)
    second = session.wait()
    assert (second.text, second.calls, second.usage, second.model) == (
        "Got: ROOT only", [], {"output_tokens": 9}, "fake-model")

    third = session.send("Call a tool.")
    assert third.text == "You said: Call a tool." and session.argv()[-2:] == ["--resume", session.session_id]
    session.dispose()


def test_user_text_after_a_tool_result_reaches_the_live_turn(tmp_path) -> None:
    provider = ClaudeNativeProvider(model="m", executable=_executable(tmp_path, FAKE_CLAUDE))
    history = [{"role": "user", "content": "Research."}]
    first = run(provider, "COORD", history)
    history.append(result_for(first, "ROOT only"))
    history.append({"role": "user", "content": "[user note] try float32"})

    second = run(provider, "COORD", history)

    assert second.content == [TextBlock(text="Got: ROOT only\n\n[user note] try float32")]
    provider.close()


def test_argv_strips_claude_code_down_to_arbor_s_tools() -> None:
    session = ClaudeSession(model="opus", effort="low", system="SYS", tools=[TOOL], timeout=5)
    flags = dict(zip(session.argv(), session.argv()[1:]))
    assert (flags["--model"], flags["--effort"], flags["--tools"], flags["--setting-sources"]) == ("opus", "low", "", "")
    assert (flags["--permission-mode"], flags["--allowedTools"]) == ("dontAsk", "mcp__arbor")
    assert flags["--session-id"] == session.session_id
    bare = ClaudeSession(model="m", effort=None, system="S", tools=[], timeout=5)
    assert "--mcp-config" not in bare.argv()
    session.dispose()
    bare.dispose()


@pytest.mark.parametrize("events, message", [
    ([{"type": "result", "is_error": True, "result": "Claude AI usage limit reached"}], "usage limit reached"),
    ([{"type": "result", "subtype": "success", "is_error": False, "result": "I have no tools"}], "Arbor's tools"),
    ([], "no result line"),
])
def test_failed_turns_raise_instead_of_passing_for_a_reply(tmp_path, events, message) -> None:
    init = {"type": "system", "subtype": "init", "tools": [] if "no tools" in str(events) else ["mcp__arbor__TreeView"]}
    body = f"sys.stdin.read()\nprint('no result line')\nfor e in {[init, *events]!r}:\n    print(json.dumps(e))\n"
    session = ClaudeSession(model="m", effort=None, system="S", tools=[TOOL], timeout=10,
                            executable=_executable(tmp_path, body))
    with pytest.raises(RuntimeError, match=message):
        session.send("go")
    session.dispose()


def test_a_silent_cli_times_out_as_a_retryable_error(tmp_path) -> None:
    session = ClaudeSession(model="m", effort=None, system="S", tools=[], timeout=0.3,
                            executable=_executable(tmp_path, "time.sleep(30)\n"))
    with pytest.raises(TimeoutError, match="timed out"):
        session.send("go")
    assert session.process is None
    session.dispose()


def test_a_torn_last_ledger_line_is_read_on_the_next_poll() -> None:
    session = ClaudeSession(model="m", effort=None, system="S", tools=[TOOL], timeout=5)
    session.ledger.write_text('{"index": 0, "name": "TreeView", "arguments": {}}\n{"index": 1, "na')
    assert session._captured() == [Call(index=0, name="TreeView", arguments={})]
    session.dispose()


@pytest.mark.parametrize("name, args", [("Bash", {}), ("TreeView", "bad")])
def test_native_refuses_unregistered_or_malformed_calls(name, args):
    session = ClaudeSession(model="m", effort=None, system="S", tools=[TOOL], timeout=5)
    try:
        session.ledger.write_text(json.dumps({"index": 0, "name": name, "arguments": args}))
        with pytest.raises(RuntimeError, match="Invalid native Arbor tool request"):
            session._captured()
    finally:
        session.dispose()


def test_cli_env_keeps_the_logged_in_account_and_nothing_inherited(monkeypatch) -> None:
    for name, value in {"CLAUDECODE": "1", "CLAUDE_EFFORT": "xhigh", "AI_AGENT": "claude-code",
                        "ANTHROPIC_API_KEY": "sk-metered", "ANTHROPIC_AUTH_TOKEN": "gateway",
                        "CLAUDE_CONFIG_DIR": "/accounts/work", "PATH": "/usr/bin"}.items():
        monkeypatch.setenv(name, value)

    env = cli_env()

    assert not {"CLAUDECODE", "CLAUDE_EFFORT", "AI_AGENT", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"} & env.keys()
    assert (env["CLAUDE_CONFIG_DIR"], env["PATH"], env["ENABLE_TOOL_SEARCH"]) == ("/accounts/work", "/usr/bin", "false")
    assert int(env["MCP_TOOL_TIMEOUT"]) >= 24 * 3600 * 1000


# ── conversation routing, with sessions faked at the process boundary ───────

def calls():
    def step(session):
        session.process = object()  # a live turn, blocked on the tool call
        session.calls_made += 1
        return Completion(calls=[Call(index=session.calls_made - 1, name="TreeView", arguments={})])
    return step


def reply(text: str):
    def step(session):
        session.process = None
        return Completion(text=text, usage={"output_tokens": 7})
    return step


def fail(session):
    raise TimeoutError("claude -p timed out after 600s without a reply")


class FakeSession:
    def __init__(self, system: str, script: list) -> None:
        self.system, self.script = system, script
        self.started, self.process, self.disposed = False, None, False
        self.sent: list[str] = []
        self.published: list[tuple[int, str]] = []
        self.calls_made = 0

    def send(self, prompt: str) -> Completion:
        assert self.process is None, "a turn is already in flight"
        self.sent.append(prompt)
        self.started = True
        return self.script.pop(0)(self)

    def publish(self, index: int, content: str, is_error: bool) -> None:
        self.published.append((index, content))

    def wait(self) -> Completion:
        return self.script.pop(0)(self)

    def dispose(self) -> None:
        self.disposed, self.process = True, None


@pytest.fixture
def provider(monkeypatch):
    """A provider whose sessions are fakes; ``scripts[system]`` feeds each new session."""
    p = ClaudeNativeProvider(model="opus")
    p.sessions, p.scripts = [], {}

    def session(system, tools):
        p.sessions.append(FakeSession(system, p.scripts[system].pop(0)))
        return p.sessions[-1]

    monkeypatch.setattr(p, "_session", session)
    return p


def run(p, system: str, history: list[dict]) -> LLMResponse:
    response = asyncio.run(p.create(system=system, messages=history, tools=[TOOL]))
    if response.raw_content:
        history.append({"role": "assistant", "content": response.raw_content})
    return response


def result_for(response, content: str = "ok") -> dict:
    return {"role": "user", "content": [{"type": "tool_result", "tool_use_id": b.id, "content": content}
                                        for b in response.content if isinstance(b, ToolUseBlock)]}


def test_a_tool_call_suspends_the_turn_and_its_real_result_continues_it(provider) -> None:
    provider.scripts["COORD"] = [[calls(), reply("Tree is empty.")]]
    history = [{"role": "user", "content": "Improve the solver."}]

    first = run(provider, "COORD", history)
    history.append(result_for(first, "ROOT only"))
    second = run(provider, "COORD", history)

    session = provider.sessions[0]
    assert first.stop_reason == "tool_use" and first.content[0].name == "TreeView"
    assert session.sent == ["Improve the solver."] and session.published == [(0, "ROOT only")]
    assert second.content == [TextBlock(text="Tree is empty.")] and second.usage.output_tokens == 7


def test_conversations_sharing_a_system_prompt_keep_their_own_sessions(provider) -> None:
    provider.scripts["SEARCH"] = [[calls(), reply("found A")], [calls(), reply("found B")]]
    a = [{"role": "user", "content": "Search topic A."}]
    b = [{"role": "user", "content": "Search topic B."}]
    first_a, first_b = run(provider, "SEARCH", a), run(provider, "SEARCH", b)
    a.append(result_for(first_a, "papers on A"))
    b.append(result_for(first_b, "papers on B"))

    run(provider, "SEARCH", b)
    run(provider, "SEARCH", a)

    session_a, session_b = provider.sessions
    assert not session_a.disposed and not session_b.disposed
    assert (session_a.published, session_b.published) == ([(0, "papers on A")], [(0, "papers on B")])


def test_a_new_user_turn_resumes_the_session_natively(provider) -> None:
    provider.scripts["COORD"] = [[reply("Nothing to do."), reply("Continuing.")]]
    history = [{"role": "user", "content": "Research."}]
    run(provider, "COORD", history)
    history.append({"role": "user", "_internal": "premature_stop_nudge", "content": "Call a tool."})

    run(provider, "COORD", history)

    assert provider.sessions[0].sent == ["Research.", "Call a tool."]


def test_pruning_earlier_turns_does_not_resend_them(provider) -> None:
    provider.scripts["COORD"] = [[calls(), reply("Next idea.")]]
    history = [{"role": "user", "content": "Research."}, {"role": "user", "content": "[user note] old"}]
    first = run(provider, "COORD", history)
    history[1] = {"role": "user", "content": "[elided]"}  # rewritten in place
    history.append(result_for(first, "added"))

    run(provider, "COORD", history)

    assert provider.sessions[0].published == [(0, "added")]


def test_compaction_rebuilds_from_the_compacted_history_then_continues_natively(provider) -> None:
    provider.scripts["COORD"] = [[calls()], [reply("Resumed."), reply("Continuing.")]]
    history = [{"role": "user", "content": "Research."}]
    first = run(provider, "COORD", history)
    compacted = [{"role": "user", "_internal": "context_summary", "content": "[Summary] Tried GEMM: 6.6x."},
                 {"role": "assistant", "content": "Understood. Continuing."},
                 result_for(first, "score 6.6")]

    run(provider, "COORD", compacted)
    compacted.append({"role": "user", "content": "Call a tool."})
    run(provider, "COORD", compacted)

    old, new = provider.sessions
    assert old.disposed and not old.published
    assert new.sent[0].startswith(REBUILD_NOTE) and "<assistant>\nUnderstood. Continuing.\n</assistant>" in new.sent[0]
    assert new.sent[1] == "Call a tool."


def test_a_result_for_a_turn_that_already_ended_rebuilds_instead_of_dropping_it(provider) -> None:
    provider.scripts["COORD"] = [[calls()], [reply("Recovered.")]]
    history = [{"role": "user", "content": "Research."}]
    first = run(provider, "COORD", history)
    provider.sessions[0].process = None  # the turn died
    history.append(result_for(first, "score 6.6"))

    run(provider, "COORD", history)

    assert provider.sessions[0].disposed
    assert 'name="TreeView">\nscore 6.6\n</tool_result>' in provider.sessions[1].sent[0]


def test_a_call_arbor_discarded_rebuilds_rather_than_leaving_the_turn_blocked(provider) -> None:
    provider.scripts["INTAKE"] = [[calls()], [reply("Here is the plan.")]]
    history = [{"role": "user", "content": "Plan the run."}]
    run(provider, "INTAKE", history)
    history[-1] = {"role": "assistant", "content": [{"type": "text", "text": "Shall I start?"}]}
    history.append({"role": "user", "content": "Yes."})

    run(provider, "INTAKE", history)

    assert provider.sessions[0].disposed and "<user>\nYes.\n</user>" in provider.sessions[1].sent[0]


def test_a_failed_call_rebuilds_on_the_retry(provider) -> None:
    provider.scripts["COORD"] = [[calls(), fail], [reply("Recovered.")]]
    history = [{"role": "user", "content": "Research."}]
    first = run(provider, "COORD", history)
    history.append(result_for(first, "score 6.6"))

    with pytest.raises(TimeoutError, match="timed out"):
        run(provider, "COORD", history)
    run(provider, "COORD", history)

    assert provider.sessions[0].disposed and provider.sessions[1].sent[0].startswith(REBUILD_NOTE)


def test_concurrent_twin_helpers_get_separate_sessions(provider) -> None:
    release = threading.Event()

    def slow(session):
        release.wait(5)
        return reply("first")(session)

    provider.scripts["HELPER"] = [[slow], [reply("second")]]
    question = [{"role": "user", "content": "Parse: score 6.6"}]

    async def both():
        first = asyncio.create_task(provider.create(system="HELPER", messages=list(question), tools=[]))
        await asyncio.sleep(0.1)
        second = await provider.create(system="HELPER", messages=list(question), tools=[])
        release.set()
        return (await first).content, second.content

    assert asyncio.run(both()) == ([TextBlock(text="first")], [TextBlock(text="second")])
    assert len(provider.sessions) == 2 and not provider.sessions[0].disposed


def test_release_ends_a_turn_left_blocked_on_a_call(provider) -> None:
    provider.scripts["EXEC"] = [[calls()]]
    history = [{"role": "user", "content": "Implement node 1."}]
    first = run(provider, "EXEC", history)
    history.append(result_for(first, "edited"))  # max_turns hit before this result is sent

    provider.release("EXEC", history)

    assert provider.sessions[0].disposed and not provider.scopes


def test_the_agent_loop_releases_its_conversation_when_it_ends(tmp_path) -> None:
    released = []

    class Provider:
        model = "scripted"
        base_url = None

        async def create(self, **_):
            use = ToolUseBlock(id="t1", name="Noop", input={})
            return LLMResponse(content=[use], stop_reason="tool_use", usage=Usage(),
                               raw_content=[{"type": "tool_use", "id": "t1", "name": "Noop", "input": {}}])

        def count_tokens(self, text):
            return len(text) // 4

        def release(self, system, messages):
            released.append((system, messages[-1]["content"][0]["type"]))

    class Noop(Tool):
        name, description, input_schema, is_read_only = "Noop", "noop", {"type": "object", "properties": {}}, True

        async def execute(self, **_):
            return "done"

    agent = Agent(provider=Provider(), tools=[Noop(cwd=str(tmp_path))], system_prompt="SYS",
                  config=AgentConfig(cwd=str(tmp_path), max_turns=1, auto_git=False, llm_retry_attempts=1))
    asyncio.run(agent.run("go"))

    assert released == [("SYS", "tool_result")]


def test_transcript_tags_turns_and_names_tool_results() -> None:
    text = transcript([
        {"role": "user", "content": "Improve the solver."},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "private", "signature": "s"},
            {"type": "tool_use", "id": "t1", "name": "TreeView", "input": {"format": "constraints"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "is_error": True,
                                      "content": [{"type": "text", "text": "boom"}]}]},
    ])

    assert text.split("\n\n")[1:] == [
        "<user>\nImprove the solver.\n</user>",
        '<assistant>\n<tool_call name="TreeView">{"format": "constraints"}</tool_call>\n</assistant>',
        '<user>\n<tool_result name="TreeView" error="true">\nboom\n</tool_result>\n</user>',
    ]


@pytest.mark.parametrize("alias", ["claude-cli", "claude-native"])
def test_backend_aliases(alias: str) -> None:
    assert resolve_backend(alias, None, "opus", None) == alias


def test_native_is_explicit_and_preserves_socket_provider():
    from arbor.cli._constants import default_model_for_provider
    from arbor.core import create_provider
    from arbor.core.llm.claude_cli import ClaudeCLIProvider
    cfg = AgentConfig(llm={"provider": "claude-native", "reasoning_effort": "low"})
    native = create_provider(cfg)
    assert isinstance(native, ClaudeNativeProvider)
    assert native.model == "sonnet" and native.reasoning_effort == "low"
    assert default_model_for_provider("claude-native") == native.model
    assert isinstance(create_provider(AgentConfig(llm={"provider": "claude-cli"})), ClaudeCLIProvider)
    assert resolve_backend("auto", None, "claude-sonnet", None) == "anthropic"


@pytest.mark.parametrize("login, expected", [(True, "pass"), (False, "fail")])
def test_native_auth_is_checked_without_inherited_keys(tmp_path, monkeypatch, login, expected):
    from arbor.cli.preflight import PreflightChecker
    monkeypatch.setenv("ANTHROPIC_API_KEY", "never-send")
    monkeypatch.setattr("shutil.which", lambda _: "claude")

    def status(args, **kwargs):
        assert args == ["claude", "auth", "status", "--json"]
        assert "ANTHROPIC_API_KEY" not in kwargs["env"]
        return subprocess.CompletedProcess(args, 0, json.dumps({"loggedIn": login}))

    monkeypatch.setattr(subprocess, "run", status)
    checker = PreflightChecker(tmp_path, "claude-native")
    assert checker.check_llm_credentials(render=False).status == expected


def test_failed_stream_never_echoes_reasoning(tmp_path):
    body = """sys.stdin.read()
print(json.dumps({"type":"assistant","message":{"content":[{"type":"thinking","thinking":"marker-711"}]}}))
"""
    session = ClaudeSession(model="m", effort=None, system="S", tools=[], timeout=10,
                            executable=_executable(tmp_path, body))
    try:
        with pytest.raises(RuntimeError, match="no result line") as error:
            session.send("go")
        assert "marker-711" not in str(error.value)
    finally:
        session.dispose()


def test_native_agent_executes_real_arbor_tool_and_cleans_up(tmp_path):
    class TreeView(Tool):
        name, description, input_schema = "TreeView", TOOL["description"], TOOL["input_schema"]
        is_read_only = True

        async def execute(self, **args):
            assert args == {"format": "constraints"}
            return "observed-tree"

    provider = ClaudeNativeProvider(model="m", executable=_executable(tmp_path, FAKE_CLAUDE))
    agent = Agent(provider=provider, tools=[TreeView(cwd=str(tmp_path))], system_prompt="SYS",
                  config=AgentConfig(cwd=str(tmp_path), max_turns=2, auto_git=False, llm_retry_attempts=1))
    assert asyncio.run(agent.run("inspect")) == "Got: observed-tree"
    assert not provider.scopes
    assert agent.messages[1]["content"][-1]["id"] == agent.messages[2]["content"][0]["tool_use_id"]


def test_native_coordinator_resumes_on_text_and_releases_blocked_finish(tmp_path):
    """Use the real native bridge and completion tool with a scripted CLI."""
    from arbor.coordinator.config import CoordinatorConfig
    from arbor.coordinator.idea_tree import IdeaTree, Node
    from arbor.coordinator.jtr import Campaign
    from arbor.coordinator.tools.jtr import FinishResearch

    tree = IdeaTree(Node("ROOT", None, status="done"))
    tree.add_node(Node("1", "ROOT", depth=1, status="done"))
    campaign = Campaign(tree, CoordinatorConfig(cwd=str(tmp_path), max_cycles=1), "unused")
    campaign.tips["1"] = "fixture"
    cli = _executable(tmp_path, """
args = sys.argv
prompt = sys.stdin.read()
def emit(**data):
    print(json.dumps(data), flush=True)
emit(type="system", subtype="init", tools=["mcp__arbor__FinishResearch"])
if "--resume" not in args:
    emit(type="assistant", message={"content":[{"type":"text","text":"Finished."}]})
    emit(type="result", subtype="success", is_error=False)
else:
    assert "FinishResearch" in prompt
    cfg = json.load(open(args[args.index("--mcp-config")+1]))["mcpServers"]["arbor"]
    server = subprocess.Popen([cfg["command"], *cfg["args"]], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True)
    params = {"name":"FinishResearch","arguments":{"reason":"cycle_limit","summary":"complete"}}
    emit(type="assistant", message={"content":[{"type":"tool_use", **params}]})
    print(json.dumps({"jsonrpc":"2.0","id":1,"method":"tools/call","params":params}),
          file=server.stdin, flush=True)
    server.stdout.readline()
""")
    provider = ClaudeNativeProvider(model="m", executable=cli, timeout=10)
    config = AgentConfig(cwd=str(tmp_path), auto_git=False, max_turns=2,
                         completion_tool="FinishResearch", llm_retry_attempts=1)
    agent = Agent(provider=provider, tools=[FinishResearch(campaign)], system_prompt="SYS", config=config)
    assert asyncio.run(agent.run("research")) == "complete"
    assert agent.stop_reason == "finalized" and campaign.stop_reason == "cycle_limit"
    assert agent.messages[-1]["content"][0]["tool_use_id"] == agent.messages[-2]["content"][0]["id"]
    assert not provider.scopes
