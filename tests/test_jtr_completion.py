"""Guarded coordinator completion, with both native Responses and Claude tool calls."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from arbor.coordinator.config import CoordinatorConfig
from arbor.coordinator.idea_tree import IdeaTree, Node
from arbor.coordinator.jtr import Campaign
from arbor.coordinator.tools.jtr import FinishResearch
from arbor.core.agent import Agent
from arbor.core.config import AgentConfig
from arbor.core.llm.base import LLMResponse, TextBlock, ToolUseBlock
from arbor.core.llm.openai_responses import OpenAIResponsesProvider
from arbor.core.tools.base import Tool

DONE = {"reason": "directions_exhausted", "summary": "No further directions."}


class Script:
    model = "scripted"

    def __init__(self, *replies):
        self.replies = iter(replies)

    def count_tokens(self, text):
        return len(text)

    async def create(self, **kwargs):
        reply = next(self.replies)
        if isinstance(reply, BaseException):
            raise reply
        if isinstance(reply, str):
            return LLMResponse([TextBlock(reply)], "end_turn",
                               raw_content=[{"type": "text", "text": reply}])
        return reply


def calls(*items, native=True):
    blocks = [ToolUseBlock(key, name, args) for key, name, args in items]
    if not native:
        return LLMResponse(blocks, "tool_use", raw_content=[vars(b) for b in blocks])
    raw = SimpleNamespace(status="completed", model="scripted", output=[
        dict(type="function_call", call_id=b.id, name=b.name, arguments=json.dumps(b.input))
        for b in blocks
    ])
    parser = object.__new__(OpenAIResponsesProvider)
    return parser._parse_response(raw)


@pytest.fixture
def run(tmp_path):
    tree = IdeaTree(Node("ROOT", None, status="done"), max_depth=2)
    tree.add_node(Node("2", "ROOT", depth=1))
    tree.add_node(Node("2.5", "2", depth=2, status="done"))
    campaign = Campaign(tree, CoordinatorConfig(cwd=str(tmp_path), max_cycles=20), "unused")
    campaign.tips["2.5"] = "existing"
    return campaign


class Dispatch(Tool):
    name = "RunExecutor"
    input_schema = {"type": "object"}
    description = "Synthetic dispatch"

    def __init__(self, run):
        super().__init__(cwd=str(run.root))
        self.run = run

    async def execute(self, **args):
        self.run.tree.update_node(args["node_id"], status="done")
        return "Dispatched"


def test_no_stop_hint_before_first_experiment(run):
    run.tips.clear()
    hint = FinishResearch(run).continuation_hint()
    assert "dispatch" in hint and "FinishResearch" not in hint


def play(run, *replies, limit=12):
    config = AgentConfig(cwd=str(run.root), auto_git=False, max_turns=limit,
                         agent_label="coordinator", completion_tool="FinishResearch",
                         llm_retry_attempts=1)
    agent = Agent(provider=Script(*replies), tools=[Dispatch(run), FinishResearch(run)],
                  system_prompt="Test", config=config)
    result = asyncio.run(agent.run("Continue"))
    return agent, result


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("text", [
    "Now dispatching 2.6 with tight turn/time caps and a hard instruction to wrap every command in `timeout`.",
    "Finished", "FinishResearch(reason='cycle_limit')", "结束", "",
])
def test_text_cannot_end_research(run, native, text):
    run.tree.add_node(Node("2.6", "2", depth=2))
    agent, result = play(
        run, text,
        calls(("denied", "FinishResearch", dict(DONE, reason="cycle_limit")), native=native),
        calls(("run", "RunExecutor", {"node_id": "2.6"}), native=native),
        calls(("end", "FinishResearch", DONE), native=native),
    )
    assert agent.stop_reason == "finalized" and agent.total_turns == 4
    assert "2.6" in next(m["content"] for m in agent.messages if m.get("_internal") == "completion_nudge")
    assert result == DONE["summary"] and run.stop_reason == DONE["reason"]
    assert run.tree.get_node("2.6").status == "done"
    assert sum(m.get("_internal") == "completion_nudge" for m in agent.messages) == 1
    results = [item for m in agent.messages if m["role"] == "user" and isinstance(m["content"], list)
               for item in m["content"]]
    assert [item["tool_use_id"] for item in results] == ["denied", "run", "end"]
    assert [item.get("is_error", False) for item in results] == [True, False, False]


def test_atomic_batch(run):
    run.tree.add_node(Node("2.6", "2", depth=2))
    mixed = calls(("run", "RunExecutor", {"node_id": "2.6"}), ("end", "FinishResearch", DONE))
    agent, _ = play(run, mixed, limit=1)
    assert agent.stop_reason == "max_turns" and run.stop_reason is None
    assert run.tree.get_node("2.6").status == "pending"
    results = agent.messages[-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["run", "end"]
    assert all(r["is_error"] for r in results)


@pytest.mark.parametrize("bad", [{}, dict(DONE, score=1), dict(DONE, reason="cycle_limit"),
                                 dict(DONE, summary="   "), dict(DONE, reason="ok")])
def test_bad_finish_cannot_close(run, bad):
    agent, _ = play(run, calls(("end", "FinishResearch", bad)), limit=1)
    assert agent.stop_reason == "max_turns"
    assert run.stop_reason is None and agent.messages[-1]["content"][0]["is_error"]


@pytest.mark.parametrize("state", ["never_dispatched", "running", "broken", "live"])
def test_open_or_broken_campaign(run, state):
    if state == "never_dispatched":
        run.tips.clear()
    if state == "running":
        run.tree.update_node("2.5", status="running")
    if state == "broken":
        run.broken = True
    if state == "live":
        run.live["2.5"] = object()
    with pytest.raises(ValueError):
        asyncio.run(FinishResearch(run).execute(**DONE))
    assert run.stop_reason is None


@pytest.mark.parametrize("reason", ["directions_exhausted", "diminishing_returns", "objective_satisfied"])
def test_voluntary_stop_preserves_untried_leaf(run, reason):
    run.tree.add_node(Node("2.6", "2", depth=2))
    agent, _ = play(run, calls(("end", "FinishResearch", dict(DONE, reason=reason))))
    assert agent.stop_reason == "finalized" and run.stop_reason == reason
    assert run.tree.get_node("2.6").status == "pending"
    assert run.tree.get_node("2.6").score is None


def test_cap_allows_pending_leaf(run):
    run.cycle_limit = 1
    run.tree.add_node(Node("2.6", "2", depth=2))
    agent, _ = play(run, calls(("end", "FinishResearch", dict(DONE, reason="cycle_limit"))))
    assert agent.stop_reason == "finalized"
    assert run.stop_reason == "cycle_limit"


def test_error_and_stall(run):
    agent, _ = play(run, RuntimeError("provider failure"))
    assert agent.stop_reason == "provider_error"
    agent, _ = play(run, *(["Finished"] * 4))
    assert agent.stop_reason == "stalled" and agent.total_turns == 4
    agent, _ = play(run, *([LLMResponse([], "max_tokens")] * 4))
    assert agent.stop_reason == "truncated"
    assert run.stop_reason is None


def test_fixed_cycles_bound_stops_across_tools(run):
    run.cycle_limit = 2
    config = AgentConfig(cwd=str(run.root), auto_git=False, max_turns=7,
                         text_continuation=run.cycle_continuation, llm_retry_attempts=1)
    # Repeating work on an already counted node does not advance the budget.
    replies = ["Finished", calls(("retry", "RunExecutor", {"node_id": "2.5"}), native=False),
               "I'm stopping here.", "", "Done"]
    agent = Agent(provider=Script(*replies), tools=[Dispatch(run)], system_prompt="Test", config=config)
    asyncio.run(agent.run("Continue"))
    assert agent.stop_reason == "stalled" and agent.total_turns == 5
    prompts = [m["content"] for m in agent.messages if m.get("_internal") == "completion_nudge"]
    assert len(prompts) == 3 and all("1/2" in p for p in prompts)


def test_fixed_cycles_prune_respects_remaining_budget(run):
    from arbor.coordinator.tools.jtr import Restricted
    from arbor.coordinator.tools.tree_ops import TreePruneTool
    from arbor.core.tools.base import ToolRejection

    run.fixed_cycles, run.cycle_limit = True, 2
    run.tree.add_node(Node("2.6", "2", depth=2))
    prune = Restricted(TreePruneTool(cwd=str(run.root), tree=run.tree), run)
    assert isinstance(asyncio.run(prune.execute(node_id="2", reason="Rejected")), ToolRejection)
    assert run.tree.get_node("2.6").status == "pending"
    assert not isinstance(asyncio.run(prune.execute(node_id="2.6", reason="Rejected")), ToolRejection)
    assert run.cycle_continuation() is None


@pytest.mark.parametrize("changes", [
    {"arguments": "{"}, {"arguments": "[]"}, {"arguments": None},
    {"arguments": ""}, {"arguments": "null"}, {"status": "incomplete"},
    {"call_id": ""}, {"call_id": None}, {"name": None},
])
def test_malformed_native_call_is_not_empty_evaluate(changes):
    parser = object.__new__(OpenAIResponsesProvider)
    valid = dict(type="function_call", call_id="c1", name="Evaluate", arguments="{}")
    raw = SimpleNamespace(status="completed", model="scripted", output=[{**valid, **changes}])
    with pytest.raises(ValueError):
        parser._parse_response(raw, strict=True)
    raw.output = [valid, valid]
    with pytest.raises(ValueError, match="duplicate"):
        parser._parse_response(raw, strict=True)
    raw.output = [valid]
    call, = parser._parse_response(raw, strict=True).get_tool_calls()
    assert (call.name, call.input, call.id) == ("Evaluate", {}, "c1")


@pytest.mark.parametrize("native", [True, False])
def test_partial_calls_are_neither_executed_nor_replayed(run, native):
    run.tree.add_node(Node("2.6", "2", depth=2))
    cut = calls(("truncated", "RunExecutor", {"node_id": "2.6"}), native=native)
    cut.stop_reason = "max_tokens"
    for coordinator in (True, False):
        config = AgentConfig(cwd=str(run.root), auto_git=False,
                             require_complete_response=not coordinator,
                             completion_tool="FinishResearch" if coordinator else None)
        agent = Agent(provider=Script(*([cut] * 4)), tools=[Dispatch(run), FinishResearch(run)],
                      system_prompt="Test", config=config)
        asyncio.run(agent.run("Continue"))
        assert agent.stop_reason == "truncated"
        assert not agent.tool_uses
        assert run.tree.get_node("2.6").status == "pending"
        assert not any(m["role"] == "assistant" for m in agent.messages)
    assert cut.raw_content  # Original provider record was not mutated.


def test_partial_native_json_preserves_recovery_signal():
    parser = object.__new__(OpenAIResponsesProvider)
    raw = SimpleNamespace(
        status="incomplete", model="scripted",
        incomplete_details=SimpleNamespace(reason="max_output_tokens"),
        output=[dict(type="function_call", call_id="cut", arguments="{", name="Evaluate")],
    )
    parsed = parser._parse_response(raw, strict=True)
    assert parsed.stop_reason == "max_tokens"
    assert parsed.raw_content == raw.output and not parsed.get_tool_calls()


def test_skill_replay_keeps_original_messages_and_only_collapses_exact_duplicates(monkeypatch):
    from copy import deepcopy
    from arbor.core.llm.openai_responses import _compact_skill_replays

    body = "# Skill: idea_drafting\n" + "Original skill. " * 100
    alternate = body + "Updated."
    args = '{"skill_name":"idea_drafting"}'
    history = []

    def pair(key, output, *, tool="LoadSkill", arguments=args):
        history.extend([
            {"role": "assistant", "content": [
                {"type": "function_call", "call_id": key, "name": tool, "arguments": arguments}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": key, "content": output}
            ]},
        ])

    pair("first", body)
    pair("other-version", alternate)
    pair("read", body, tool="Read")
    pair("invalid", body, arguments="{")
    pair("unrelated", body, arguments='{"skill_name":"another"}')
    pair("bad-id", body)
    pair("bad-id", body)
    pair("latest", body)
    original = deepcopy(history)
    monkeypatch.setenv("ARBOR_JTR_SOCKET", "test")
    client = OpenAIResponsesProvider(api_key="local-test", model="deepseek-v4.1-flash")
    try:
        def wire():
            return client._build_request_params(
                system="test", messages=history, tools=None, max_tokens=500
            )["input"]

        monkeypatch.delenv("JTR_COMPACT_SKILLS", raising=False)
        normal = wire()
        monkeypatch.setenv("JTR_COMPACT_SKILLS", "1")
        compact = wire()
        assert normal[1]["output"] == body and compact[1]["output"].startswith("[Identical")
        assert compact[2:] == normal[2:] and compact[0] == normal[0]
        assert compact[-1]["output"] == body
        assert history == original
        again = deepcopy(compact)
        _compact_skill_replays(again)
        assert again == compact
        client._jtr = False
        assert wire() == normal
    finally:
        asyncio.run(client._client.close())


def test_guarded_public_only(monkeypatch):
    monkeypatch.setenv("ARBOR_JTR_SOCKET", "test")
    monkeypatch.setenv("JTR_PUBLIC_ONLY", "1")
    client = OpenAIResponsesProvider(api_key="local-test", model="deepseek-v4.1-flash")
    private = {"type": "reasoning", "encrypted_content": "sentinel", "summary": []}
    call = dict(type="function_call", call_id="a", name="TreeView", arguments="{}")
    async def reply(**params):
        assert params["reasoning"] == {"effort": "high"}
        assert "include" not in params and "sentinel" not in str(params)
        return SimpleNamespace(status="completed", model=client.model, output=[private, call])
    monkeypatch.setattr(client._client.responses, "create", reply)
    monkeypatch.setattr(client, "_reasoning_text", lambda *_: pytest.fail("private extraction"))
    try:
        result = asyncio.run(client.create(system="test", messages=[
            {"role": "assistant", "content": [private, {"type": "text", "text": "hello"}]}
        ]))
        assert result.raw_content == [call] and result.content[0].name == "TreeView"
    finally:
        asyncio.run(client._client.close())
