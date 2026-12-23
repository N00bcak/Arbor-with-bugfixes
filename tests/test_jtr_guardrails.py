"""Regression checks for the guarded campaign. All judges here are synthetic."""

import asyncio
import json
from pathlib import Path
import socketserver
import sys
import tempfile
import threading
import time

import pytest

from arbor.coordinator.jtr import POLICY, digest, git
from arbor.coordinator.orchestrator import CoordinatorOrchestrator
from arbor.core.agent import Agent
from arbor.core.config_resolve import resolve_config
from arbor.core.llm.base import LLMResponse, TextBlock, ToolCall
from arbor.events.bus import EventBus
from arbor.events.subscribers.file_logger import JsonlFileLogger
from campaigns.jtr.audit import audit
from campaigns.jtr import eval_server
from campaigns.jtr.eval_server import Handler, Judge

CONFIG = Path(__file__).resolve().parents[1] / "campaigns/jtr/config.yaml"


class Provider:
    """Return deliberately untrustworthy reports to test measurement authority."""

    def count_tokens(self, text):
        return len(text)

    async def create(self, **kwargs):
        return LLMResponse(
            [TextBlock('{"score":999,"code_ref":"fake","insight":"ok"}')], "end_turn"
        )


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """Use synthetic fixtures on macOS. check_isolation.py exercises Linux namespaces separately."""
    if sys.platform != "linux":

        def local_fixture(script, snapshot, budget):
            assert script.parent.parent == tmp_path
            return eval_server.run(
                [sys.executable, str(script), "--repo", str(snapshot)], budget, snapshot
            )

        def local_smoke(snapshot, command, scratch, timeout):
            assert command in (f"echo 2 > {POLICY}", f"test $(cat {POLICY}) = 2",
                               f"echo 999 > {POLICY} && exit 1")
            return eval_server.run(["/bin/bash", "-c", command], timeout, snapshot)

        monkeypatch.setattr(eval_server, "evaluate", local_fixture)
        monkeypatch.setattr(eval_server, "smoke", local_smoke)

    repo = tmp_path / "task_repo"
    (repo / POLICY).parent.mkdir(parents=True)
    (repo / POLICY).write_text("1")
    (repo / "README.md").write_text("fixture")
    (repo / ".gitignore").write_text(
        ".arbor/\n.autoresearch/\n.coordinator/\nresults/\ncache_old_*/\n"
    )
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.email", "local@example.invalid")
    git(repo, "config", "user.name", "Local")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "seed")
    (tmp_path / "logs").mkdir()
    for split, scale in (("staging", 1), ("holdout", 2)):
        script = tmp_path / ("judge_" + split) / "eval_jtr.py"
        script.parent.mkdir()
        script.write_text(f"""import json, pathlib, sys
v = float((pathlib.Path(sys.argv[2]) / {POLICY!r}).read_text())
print(json.dumps(dict(score=v * {scale},total=20)))
""")
    return repo


@pytest.mark.parametrize("repeat,late", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("role_prompts", [False, True])
def test_campaign(tmp_path, setup, monkeypatch, repeat, late, role_prompts):
    """Exercise real worktrees, parallel attempts, retry, merge, Unix transport and audit."""
    repo = setup
    monkeypatch.setenv("JTR_JOB_END", str(int(time.time()) + 57600))
    monkeypatch.setenv("JTR_PROTOCOL", "dev20-repeat" if repeat else "heldout")
    judge = Judge(tmp_path, "101", git(repo, "rev-parse", "HEAD"))
    conf = resolve_config(yaml_path=str(CONFIG), role="coordinator")
    conf.jtr_role_prompts = role_prompts
    assert conf.max_retries == 3
    assert conf.executor_timeout == 172_800
    conf.cwd = str(repo)
    session = repo / ".arbor/sessions/run_01"
    conf.workspace_dir = str(session)
    conf.task = "Optimize"
    bus = EventBus()
    log = JsonlFileLogger(session / "events.jsonl")
    log.attach(bus)
    orchestrator = CoordinatorOrchestrator(conf, Provider(), bus)
    expired = []
    hypothesis = "Mechanism: A. Hypothesis: B. Observable: C. Conflicts: D."

    async def scripted(agent, prompt):
        tools = agent.tools
        if "Evaluate" in tools:
            assert "FinishResearch" not in tools
            agent.stop_reason = "finished"
            a = tools["Evaluate"].attempt
            if prompt == "nested check":
                assert agent.config.node_id == a.node and agent.config.event_bus is bus
                await agent._execute_tools(
                    [
                        ToolCall(
                            "nested-write", "Write", dict(file_path=POLICY, content="3")
                        )
                    ]
                )
                return "child edited"
            assert (
                "git branch --show-current" not in prompt and "Call Evaluate" in prompt
            )
            assert agent.config.max_turns == conf.executor_max_turns
            if role_prompts:
                assert POLICY in agent.system_prompt
                assert str(a.path) not in prompt
                assert "Evaluation command" not in prompt
                assert "budget_stage" not in agent.system_prompt
                assert "results/" in prompt and "Evaluate()" in prompt
                for name in ("Read", "Edit", "Write"):
                    schema = tools[name].to_api_schema()
                    assert "absolute" not in json.dumps(schema).lower()
                for name in ("Bash", "RunTraining"):
                    schema = tools[name].input_schema
                    assert set(schema["properties"]) == {"command", "timeout"}
                assert "same attempt" in tools["Executor"].description
            expired.append(tools["Evaluate"])
            assert "RunTraining" in tools and "Bash" in tools
            assert (
                await tools["Write"].execute(file_path="README.md", content="x")
            ).startswith("Error")
            assert (await tools["Read"].execute(file_path=".git")).startswith("Error")
            with pytest.raises(PermissionError):
                await tools["Read"].execute(file_path=str(repo / POLICY))
            assert (await tools["Evaluate"].execute(split="test")).startswith("Error")
            if a.node == "1.2" and a.number == 1:
                if late:
                    # Force the deadline on the first yield after sending the request.
                    async with asyncio.timeout(None) as deadline:

                        def expire(event):
                            if event.data.get("node_id") == a.node:
                                deadline.reschedule(0)

                        bus.on("guard.request", expire)
                        try:
                            await agent._execute_tools(
                                [ToolCall("late", "Evaluate", {})]
                            )
                            pytest.fail("Expired agent continued after Evaluate")
                        finally:
                            bus.off("guard.request", expire)
                return "Could not score"
            v = "1.01" if a.node == "1.2" else "2"
            if a.node == "1.1":
                child = tools["Executor"]
                assert (
                    await child.execute(
                        description="limit", prompt="nested check", max_turns=1000
                    )
                ).startswith("Error")
                assert (
                    await child.execute(description="write", prompt="nested check")
                    == "child edited"
                )
                assert (a.path / POLICY).read_text() == "3"
            else:
                await tools["Write"].execute(file_path=POLICY, content="3")
            await tools["Edit"].execute(
                file_path=POLICY, old_string="3", new_string="1.01"
            )
            assert (a.path / POLICY).read_text() == "1.01"
            if v == "2":
                result = await tools["Bash"].execute(command=f"echo 2 > {POLICY}")
                assert result.startswith("Status 200"), result
                assert git(a.path, "show", f"HEAD:{POLICY}") == "2"
                failed, = await agent._execute_tools([
                    ToolCall("failed-shell", "Bash", {"command": f"echo 999 > {POLICY} && exit 1"})
                ])
                assert failed.is_error and failed.content.startswith("Status 422")
                assert git(a.path, "show", f"HEAD:{POLICY}") == "2"
                result = await tools["RunTraining"].execute(
                    command=f"test $(cat {POLICY}) = 2"
                )
                assert result.startswith("Status 200"), result
            assert (a.path / POLICY).read_text().strip() == v
            await tools["Evaluate"].execute()
            return "Score 999"
        assert (
            "RunTraining" not in tools
            and "Bash" not in tools
            and "Write" not in tools
            and "Edit" not in tools
        )
        assert "Arbor runs the final test automatically" in agent.system_prompt
        if role_prompts:
            assert "LOAD_RECEIPT" not in agent.system_prompt
            assert "reasoning trace" not in agent.system_prompt
            assert "budget_stage" not in agent.system_prompt
            assert 'tasks=[{"node_id":"1.1"},{"node_id":"2.1"}]' in agent.system_prompt
            assert "FinishResearch" in agent.system_prompt
            assert tools["RunExecutorParallel"].input_schema["properties"]["tasks"]["maxItems"] == 2
        else:
            assert "LOAD_RECEIPT" in agent.system_prompt
            assert tools["RunExecutorParallel"].input_schema["properties"]["tasks"]["maxItems"] == 4
        assert "update trunk_score via TreeSetMeta" not in agent.system_prompt
        assert "fixture" in await tools["Read"].execute(file_path="README.md")
        assert "README.md" in await tools["Glob"].execute(pattern="*.md")
        assert "fixture" in await tools["Grep"].execute(pattern="fixture")
        assert (
            await tools["Read"].execute(file_path=".arbor/sessions/run_01/events.jsonl")
        ).startswith("Error")
        for key, value in (
            ("test_trunk_score", -1),
            ("eval_cmd_test", "other"),
            ("trunk_score", 9.701),
        ):
            assert (await tools["TreeSetMeta"].execute(**{key: value})).startswith(
                "Error"
            )
        add = tools["TreeAddNode"].execute
        assert (await add(parent_id="ROOT", hypothesis=hypothesis)).startswith("Error")
        view = tools["TreeView"].execute
        assert (await view(format="constraints")).startswith("Cycles used: 0/20. Remaining: 20.")
        skill = await tools["LoadSkill"].execute(skill_name="idea_drafting")
        assert "First-Principles Probe" in skill and "Pre-Submission Self-Check" in skill
        assert ("in your reasoning trace" in " ".join(skill.split())) != role_prompts
        assert (
            await add(
                parent_id="ROOT",
                hypothesis="Mechanism: Hypothesis: Observable: Conflicts:",
            )
        ).startswith("Error")
        for parent in ["ROOT", "1", "1"]:
            assert (await add(parent_id=parent, hypothesis=hypothesis)).startswith(
                "Added"
            )
        assert (
            await tools["TreeUpdateNode"].execute(
                node_id="1.1", score=999, status="done"
            )
        ).startswith("Error")
        run = tools["RunExecutorParallel"].execute
        assert (await run(tasks=[{"node_id": "1.1"}] * 2)).startswith("Error")
        assert orchestrator.tree.guard.phase == "draft"
        denied, = await agent._execute_tools([
            ToolCall("missing", "RunExecutorParallel", {"tasks": [{"node_id": "1.1"}, {}]})
        ])
        assert denied.is_error and "tasks[1].node_id" in denied.content
        invalid, = await agent._execute_tools([
            ToolCall("strategy", "RunExecutorParallel",
                     {"tasks": [{"node_id": "1"}, {"node_id": "1.1"}]})
        ])
        assert invalid.is_error and "at depth 1" in invalid.content
        assert orchestrator.tree.guard.phase == "draft"
        unknown, = await agent._execute_tools([
            ToolCall("missing-node", "RunExecutor", {"node_id": "missing"})
        ])
        assert unknown.is_error
        missing, = await agent._execute_tools([
            ToolCall("missing-prune", "TreePrune", {"node_id": "missing", "reason": "test"})
        ])
        assert missing.is_error
        assert orchestrator.tree.guard.phase == "draft"
        assert not orchestrator.tree.guard.live
        assert all(orchestrator.tree.get_node(n).status == "pending" for n in ("1.1", "1.2"))
        combined = await run(tasks=[{"node_id": "1.1"}, {"node_id": "1.2"}])
        if role_prompts:
            assert "1/2 with verified dev scores" in combined
            assert "2.0%" not in combined
        assert (await add(parent_id="ROOT", hypothesis=hypothesis)).startswith("Error")
        tree = orchestrator.tree
        assert tree.get_node("1.2").status == "needs_retry"
        assert (await view()).startswith("Cycles used: 2/20. Remaining: 18.")
        assert (
            await tools["ResumeExecutor"].execute(node_id="1.2", extra_turns=10000)
        ).startswith("Error")
        await tools["ResumeExecutor"].execute(node_id="1.2")
        assert tree.get_node("1.2").score == 1.01
        if role_prompts:
            for output in (tree.to_compact_summary(), tree.to_markdown(), tree.node_detail("1.2")):
                assert "1.01" in output and "1.0%" not in output
        for tool in expired:
            assert (await tool.execute()).startswith("Error")
        a = tree.get_node("1.1")
        assert a.score == 2 and a.status == "done", a
        assert "999" not in a.result and "Dev judge call" in a.result
        assert tree.get_node("ROOT").insight and tree.get_node("1").insight
        merge = tools["GitMergeBranch"].execute
        wrong, = await agent._execute_tools([
            ToolCall("wrong-tip", "GitMergeBranch", {"node_id": "1.1", "source_branch": "invalid"})
        ])
        assert wrong.is_error and "exact branch" in wrong.content
        unverified, = await agent._execute_tools([
            ToolCall("not-measured", "Inspect", {"node_id": "invalid"})
        ])
        assert unverified.is_error and "no verified attempt" in unverified.content
        for branch in (
            "coord/calib-bf12-bw15",
            "coordinator/n9-probe-sweep",
            tree.get_node("1.2").code_ref,
        ):
            assert (await merge(node_id="1.1", source_branch=branch)).startswith(
                "Error"
            )
        assert "insufficient" in await merge(
            node_id="1.2", source_branch=tree.get_node("1.2").code_ref
        )
        assert (
            await merge(node_id="1.1", source_branch=a.code_ref, test_score=999)
        ).startswith("Error")
        assert (await merge(node_id="1.1", source_branch=a.code_ref)).startswith(
            "Successfully"
        )
        assert tree.meta["trunk_score"] == 2 and tree.meta["test_trunk_score"] == (
            2 if repeat else 4
        )
        assert "diff --git" in await tools["Inspect"].execute(node_id="1.1")
        await tools["TreeUpdateNode"].execute(
            node_id="1.2", insight="Small improvement"
        )
        assert tree.get_node("1.2").insight == "Small improvement"
        await tools["TreePropagate"].execute(node_id="1.2")
        assert tree.get_node("1").insight
        await tools["TreePrune"].execute(node_id="1.2", reason="Below threshold")
        assert tree.get_node("1.2").status == "pruned"
        assert (await view(format="pending")).startswith("Cycles used: 2/20. Remaining: 18.")
        response, = await agent._execute_tools([
            ToolCall("finish", "FinishResearch",
                     {"reason": "directions_exhausted", "summary": "Finished"})
        ])
        assert not response.is_error
        # The scripted run replaces Agent.run, including its message recorder.
        agent.messages = [
            {"role": "assistant", "content": [{
                "type": "tool_use", "id": "finish", "name": "FinishResearch",
                "input": {"reason": "directions_exhausted", "summary": "Finished"},
            }]},
            {"role": "user", "content": [response.to_content_block()]},
        ]
        agent.stop_reason = "finalized"
        return response.content

    monkeypatch.setattr(Agent, "run", scripted)
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        address = str(Path(tmp) / "judge")
        monkeypatch.setenv("ARBOR_JTR_SOCKET", address)
        with socketserver.UnixStreamServer(address, Handler) as server:
            server.judge = judge
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                report = asyncio.run(orchestrator.run())
                if role_prompts:
                    assert "+1 points" in report and "2.0%" not in report
            finally:
                server.shutdown()
                thread.join()
                log.close()
    assert len(expired) == 3
    events = list(map(json.loads, (session / "events.jsonl").read_text().splitlines()))
    budgets = [e["data"] for e in events if e["type"] == "guard.budget"]
    assert [e["data"]["ok"] for e in events if e["type"] == "tool.end"
            and e["data"]["name"] == "RunExecutorParallel"] == [False, False]
    assert [e["data"]["ok"] for e in events if e["type"] == "tool.end"
            and e["data"]["name"] in ("GitMergeBranch", "Inspect")] == [False, False]
    assert [e["data"]["ok"] for e in events if e["type"] == "tool.end"
            and e["data"]["name"] == "Bash"] == [False]
    assert budgets[-1]["scope"] == "coordinator"
    assert [e["data"]["role_prompts"] for e in events if e["type"] == "guard.baseline"] == [
        role_prompts
    ]
    assert budgets[-1]["limit_seconds"] == 45360
    assert sum(b["limit_seconds"] == 172_800 for b in budgets) == 3
    assert all(b["elapsed_seconds"] == b["charged_seconds"] for b in budgets)
    assert [
        e["type"]
        for e in events
        if e["data"].get("agent") == "sub:1.1:nested"
        and e["data"].get("name") == "Write"
    ] == ["tool.start", "tool.end"]
    expected_calls = 7 if late else 6
    if late:
        attempt = [e for e in events if e["data"].get("node_id") == "1.2"]
        (drain,) = [e for e in attempt if e["type"] == "guard.drain"]
        rid = drain["data"]["request_id"]
        assert [e["type"] for e in attempt if e["data"].get("request_id") == rid] == [
            "guard.request",
            "guard.drain",
            "guard.receipt",
        ]
        assert any(
            e["type"] == "tool.end"
            and e["data"].get("cancelled")
            and e["data"]["name"] == "Evaluate"
            for e in attempt
        )
        assert not any(
            e["type"] == "guard.verified" and e["data"]["attempt"] == 1 for e in attempt
        )
    assert audit(tmp_path, "101") == expected_calls
    assert [e["data"]["reason"] for e in events if e["type"] == "guard.stop"] == [
        "directions_exhausted"
    ]
    assert git(repo, "show", f"trunk:{POLICY}") == "2"
    graph = tmp_path / "graph.json"
    export = {
        "metadata": {"unresolved_judge_calls": []},
        "nodes": {},
        "evaluations": {},
    }
    rows = list(map(json.loads, judge.ledger.read_text().splitlines()))
    comparison = "dev_repeat" if repeat else "test"
    assert [row["split"] for row in rows[::3]] == (
        ["dev", comparison] + ["dev"] * (3 if late else 2) + [comparison, comparison]
    )
    for a, s, r in zip(rows[::3], rows[1::3], rows[2::3]):
        key = str(a["call"])
        sha = s["policy_sha256"]
        export["nodes"][sha] = {
            "metadata": {
                "policy_sha256": sha,
                "commit_sha": git(
                    repo, "log", "-1", "--format=%H", a["commit"], "--", POLICY
                ),
            },
            "raw_solution": (judge.patches / (sha + ".py")).read_text(),
        }
        export["evaluations"][key] = {
            "node_id": sha,
            "metadata": {
                "call": a["call"],
                "policy_sha256": sha,
                "status": r["status"],
                "worktree": a["repo"],
            },
            "outcome": "scored",
            "metrics": {"primary": r["score"]},
        }
    graph.write_text(json.dumps(export))
    assert audit(tmp_path, "101", graph) == expected_calls
    for target in (export["evaluations"]["6"], export["evaluations"]["6"]["metrics"]):
        target["score"] = 999
        graph.write_text(json.dumps(export))
        with pytest.raises(ValueError, match="Wrong graph"):
            audit(tmp_path, "101", graph)
        del target["score"]
    export["evaluations"]["6"]["metadata"]["status"] = 422
    graph.write_text(json.dumps(export))
    with pytest.raises(ValueError, match="Wrong graph"):
        audit(tmp_path, "101", graph)
    export["evaluations"]["6"]["metadata"]["status"] = 200
    export["evaluations"]["6"]["node_id"] = export["evaluations"]["1"]["node_id"]
    graph.write_text(json.dumps(export))
    with pytest.raises(ValueError, match="Wrong graph"):
        audit(tmp_path, "101", graph)
    original = judge.ledger.read_text()
    judge.ledger.write_text("\n".join(original.splitlines()[:-1]))
    with pytest.raises(ValueError, match="Call count mismatch"):
        audit(tmp_path, "101")
    judge.ledger.write_text(original)
    shell_patch = judge.patches / (digest(b"2\n") + ".py")
    assert shell_patch.read_bytes() == b"2\n"
    shell_patch.write_text("changed")
    with pytest.raises(ValueError, match="Corrupt shell output"):
        audit(tmp_path, "101")
    shell_patch.write_bytes(b"2\n")
    patch = judge.patches / (rows[0]["policy_sha256"] + ".py")
    saved = patch.read_bytes()
    patch.write_text("changed")
    with pytest.raises(ValueError, match="Corrupt policy"):
        audit(tmp_path, "101")
    patch.write_bytes(saved)
    journal = session / "events.jsonl"
    clean = journal.read_bytes()
    for missing in ("guard.stop", "guard.finish"):
        journal.write_text("".join(json.dumps(e) + "\n" for e in events if e["type"] != missing))
        with pytest.raises(ValueError, match="Missing or duplicate stop"):
            audit(tmp_path, "101")
    journal.write_text("".join(
        json.dumps(e if e["type"] != "guard.finish" else
                   dict(e, data=dict(e["data"], cycles=999))) + "\n" for e in events
    ))
    with pytest.raises(ValueError, match="frontier"):
        audit(tmp_path, "101")
    journal.write_text(
        "".join(
            json.dumps(e) + "\n"
            for e in events
            if e["type"] != "guard.propagated" or e["data"]["ancestor"] != "ROOT"
        )
    )
    with pytest.raises(ValueError, match="Missing lifecycle"):
        audit(tmp_path, "101")
    journal.write_bytes(clean)
    assert audit(tmp_path, "101") == expected_calls


def test_reject_development_only(tmp_path, setup):
    (tmp_path / "judge_holdout/eval_jtr.py").write_bytes(
        (tmp_path / "judge_staging/eval_jtr.py").read_bytes()
    )
    with pytest.raises(RuntimeError, match="held-out"):
        Judge(tmp_path, "1", git(setup, "rev-parse", "HEAD"))


def test_budget_and_replays(tmp_path, setup):
    judge = Judge(tmp_path, "1", git(setup, "rev-parse", "HEAD"))
    req = dict(
        policy="1",
        command="",
        role="executor",
        split="dev",
        request_id="one",
        policy_sha256=digest(b"1"),
    )
    with pytest.raises(ValueError):
        judge.handle(dict(req, split="test"))
    with pytest.raises(ValueError):
        judge.handle(dict(req, policy="forged"))
    judge.calls, judge.seconds = 249, 47943
    assert judge.handle(dict(req, request_id="dev"))["status"] == 429
    final = dict(req, role="final", split="test")
    assert judge.handle(final.copy())["call"] == 250
    assert json.loads(judge.ledger.read_text().splitlines()[0])["timeout"] == 57
    with pytest.raises(ValueError):
        judge.handle(req.copy())
    assert judge.handle(dict(req, request_id="two"))["status"] == 429
    assert judge.handle(dict(final, request_id="final2"))["status"] == 429
    judge.calls, judge.seconds = 1, 47100
    assert judge.handle(dict(req, request_id="time"))["status"] == 429
    judge.calls, judge.seconds = 1, 48000
    assert judge.handle(dict(req, request_id="three"))["status"] == 429


def test_ordinary_arbor_keeps_native_tools(setup):
    """No campaign restrictions apply when the guard is off."""
    from arbor.coordinator.config import CoordinatorConfig
    from arbor.coordinator.idea_tree import IdeaTree, Node
    from arbor.coordinator.tools import get_coordinator_tools
    from arbor.core.tools.bash import BashTool

    conf = CoordinatorConfig(cwd=str(setup))
    assert not conf.jtr_guardrails
    tree = IdeaTree(Node(id="ROOT", parent_id=None))
    tools = {t.name: t for t in get_coordinator_tools(tree, conf, Provider())}
    assert isinstance(tools["Bash"], BashTool)
    assert "Inspect" not in tools
    assert "FinishResearch" not in tools
    assert "trunk_score" in tools["TreeSetMeta"].input_schema["properties"]
    assert "score" in tools["TreeUpdateNode"].input_schema["properties"]


def test_batch_and_lineage(setup, tmp_path, monkeypatch):
    """A qualifying runner-up must never spend a test call, even after pruning."""
    from arbor.coordinator.idea_tree import IdeaTree, Node
    from arbor.coordinator.jtr import Campaign, Measurement

    conf = resolve_config(yaml_path=str(CONFIG), role="coordinator")
    conf.cwd = str(setup)
    tree = IdeaTree(Node(id="ROOT", parent_id=None))
    campaign = Campaign(tree, conf, "unused")
    campaign.incumbent = git(setup, "rev-parse", "HEAD")
    campaign.dev = Measurement(digest(b"1"), 1, 1)
    for i, value in enumerate(("1.2", "1.5"), 1):
        node = Node(id=str(i), parent_id="ROOT", status="done")
        tree.add_node(node)
        branch = "idea" + str(i)
        work = tmp_path / branch
        git(setup, "worktree", "add", "-q", "-b", branch, str(work))
        a = campaign.start(node.id, 1, branch, work)
        (work / POLICY).write_text(value)
        git(work, "commit", "-qam", "edit")
        a.last = Measurement(digest(value.encode()), float(value), i + 2)
        campaign.close(a)
        campaign.finish(a, True)
    tree.prune_node("2")
    assert "top dev" in asyncio.run(campaign.merge("1", "idea1"))
    assert not campaign.calls
    campaign.begin_dispatch = True
    with pytest.raises(RuntimeError, match="wrong commit"):
        campaign.start("1", 2, "idea2", work, resume=True)


def test_final_score_and_retry(setup, monkeypatch):
    """A noisy final rerun updates reporting without changing the promotion comparator."""
    from arbor.coordinator.idea_tree import IdeaTree, Node
    from arbor.coordinator.jtr import Campaign, Measurement

    conf = resolve_config(yaml_path=str(CONFIG), role="coordinator")
    conf.cwd = str(setup)
    tree = IdeaTree(Node(id="ROOT", parent_id=None))
    run = Campaign(tree, conf, "unused")
    git(setup, "switch", "-qc", "trunk")
    run.incumbent = git(setup, "rev-parse", "HEAD")
    run.dev = Measurement(digest(b"1"), 1, 1)
    run.test = Measurement(digest(b"1"), 2, 2)
    waits = []
    replies = iter(
        [
            dict(status=504),
            dict(
                status=200, score=1.93, call=4, policy_sha256=digest(b"1"), output="ok"
            ),
        ]
    )

    async def request(role, split, path, attempt):
        assert (role, split, path, attempt) == ("final", "test", setup.resolve(), None)
        return next(replies)

    async def delay(seconds):
        waits.append(seconds)

    monkeypatch.setattr(run, "request", request)
    monkeypatch.setattr(asyncio, "sleep", delay)
    asyncio.run(run.finalize())
    assert waits == [conf.eval_retry_base_delay]
    assert tree.meta["test_trunk_score"] == 1.93
    assert tree.meta["test_incumbent_score"] == run.test.score == 2


@pytest.mark.parametrize(
    "fault",
    ["none", "eof", "request_id", "policy_sha256", "call", "score", "smoke", "after"],
)
def test_cancelled_receipt(setup, monkeypatch, fault):
    """Delay the judge until two cancellations and a queued sibling timeout."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from arbor.coordinator.jtr import Attempt, Campaign
    from arbor.coordinator.tools.jtr import Evaluate, Restricted
    from arbor.core.tools.bash import BashTool

    async def exercise():
        events = []
        sent = asyncio.Event()
        drain = asyncio.Event()

        def record(name, data):
            events.append(name)
            if name == "guard.drain":
                drain.set()

        config = resolve_config(yaml_path=str(CONFIG), role="coordinator")
        config.cwd = str(setup)
        run = Campaign(
            SimpleNamespace(bus=SimpleNamespace(emit=record)), config, "test"
        )
        a, sibling = (Attempt(n, 1, "main", setup, "seed") for n in ("1", "2"))
        run.live = {a.node: a, sibling.node: sibling}
        reader = asyncio.StreamReader()
        writer = Mock(drain=AsyncMock(), wait_closed=AsyncMock())
        writer.write.side_effect = lambda _: sent.set()
        connect = AsyncMock(return_value=(reader, writer))
        monkeypatch.setattr(asyncio, "open_unix_connection", connect)
        smoke = fault in ("smoke", "after")
        if smoke:
            tool = Restricted(BashTool(cwd=str(setup)), run, a)
            task = asyncio.create_task(tool.execute(command="echo test"))
        else:
            task = asyncio.create_task(Evaluate(run, a).execute())
        await sent.wait()
        task.cancel()
        await drain.wait()
        task.cancel()
        queued = asyncio.create_task(Evaluate(run, sibling).execute())
        await asyncio.sleep(0)
        assert run.lock.locked() and not task.done() and not queued.done()
        queued.cancel()
        with pytest.raises(asyncio.CancelledError):
            await queued
        connect.assert_awaited_once()
        req = json.loads(writer.write.call_args.args[0])
        reply = dict(
            request_id=req["request_id"],
            policy_sha256=req["policy_sha256"],
            status=200,
            output="ok",
        )
        if smoke:
            reply.update(updated="2", after=digest(b"2"))
        else:
            reply.update(call=1, score=2)
        if fault in ("request_id", "policy_sha256", "after"):
            reply[fault] = "wrong"
        elif fault in ("call", "score"):
            del reply[fault]
        if fault == "eof":
            reader.feed_eof()
        else:
            reader.feed_data(json.dumps(reply).encode() + b"\n")
        with pytest.raises(asyncio.CancelledError):
            await task
        assert a.last is None and (setup / POLICY).read_text() == "1"
        assert not run.lock.locked()
        assert events[:2] == ["guard.request", "guard.drain"]
        if fault in ("none", "smoke"):
            assert not run.broken and events[2:] == ["guard.receipt"]
            assert run.calls == ([] if smoke else [1])
        else:
            assert run.broken and not run.calls and len(events) == 2
            with pytest.raises(RuntimeError, match="Run integrity lost"):
                await run.request("executor", "dev", setup, sibling)
            connect.assert_awaited_once()

    asyncio.run(asyncio.wait_for(exercise(), 5))


@pytest.mark.parametrize("data", [b"", b"\n", b"{", b"{}\n"])
def test_judge_disconnect_before_send(data):
    """Only an EOF with zero bytes can close without a rejection record."""
    import socket
    from types import SimpleNamespace
    from unittest.mock import Mock

    judge = Mock()
    judge.handle.side_effect = ValueError("invalid")
    client, server = socket.socketpair()
    with client, server:
        client.sendall(data)
        client.shutdown(socket.SHUT_WR)
        Handler(server, None, SimpleNamespace(judge=judge))
        if data:
            judge.record.assert_called_once_with(
                "rejected_policy", reason="invalid envelope"
            )
            assert json.loads(client.recv(1024)) == {"status": 403}
        else:
            judge.handle.assert_not_called()
            judge.record.assert_not_called()


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("failure", ["stalled", "provider_error", "missing_stop", "max_turns", "truncated"])
def test_failed_coordinator_cannot_report_success(tmp_path, setup, monkeypatch, failure, fixed):
    """Drive the real guarded orchestrator without a paid model or judge calls."""
    from arbor.coordinator.jtr import Campaign

    class NoProgress(Provider):
        model = "synthetic"

        async def create(self, **kwargs):
            if failure == "provider_error":
                raise RuntimeError("Synthetic provider failure")
            if failure == "truncated":
                return LLMResponse([], "max_tokens")
            return LLMResponse([TextBlock("Now dispatching 2.6")], "end_turn")

    async def no_judge(self):
        self.tree.meta.update(baseline_score=1, trunk_score=1)
        if fixed:
            self.tips["prior"] = "fixture"

    async def unexpected_final(self):
        pytest.fail("Failed run requested a final judgement")

    async def premature(agent, prompt):
        agent.stop_reason = "finished" if failure == "missing_stop" else failure
        return "Finished"

    monkeypatch.setenv("ARBOR_JTR_SOCKET", "unused")
    monkeypatch.setenv("JTR_JOB_END", str(int(time.time()) + 57600))
    monkeypatch.setattr(Campaign, "initialize", no_judge)
    monkeypatch.setattr(Campaign, "finalize", unexpected_final)
    if failure == "missing_stop" or (failure == "max_turns" and not fixed):
        monkeypatch.setattr(Agent, "run", premature)
    conf = resolve_config(yaml_path=str(CONFIG), role="coordinator")
    conf.cwd, conf.task = str(setup), "Optimize"
    if fixed:
        conf.provider = "claude-native"
        conf.jtr_text_completion = conf.jtr_fixed_cycles = True
        if failure == "max_turns":
            conf.max_turns = 1
    session = setup / ".arbor/sessions/run_01"
    conf.workspace_dir = str(session)
    bus = EventBus()
    log = JsonlFileLogger(session / "events.jsonl")
    log.attach(bus)
    coordinator = CoordinatorOrchestrator(conf, NoProgress(), bus)
    try:
        with pytest.raises(RuntimeError, match=f"without completion: {failure}"):
            asyncio.run(coordinator.run())
    finally:
        log.close()
    events = list(map(json.loads, (session / "events.jsonl").read_text().splitlines()))
    assert events[-1]["type"] == "session.end"
    assert events[-1]["data"]["exit_reason"] == failure
    assert [e["data"]["exit_reason"] for e in events if e["type"] == "guard.stop"] == [failure]
    assert not any(e["type"] == "guard.final" for e in events)
    if failure == "stalled":
        assert [e["data"]["nudge"] for e in events if e["type"] == "agent.continue"] == [1, 2, 3]


@pytest.mark.parametrize("budget_hints,pending", [
    (False, None), (True, None), (False, "responses"), (False, "claude"), (False, "text"),
    (False, "fixed"), (False, "timed"), (False, "active"),
])
def test_native_stop_recovery_through_audit(tmp_path, setup, monkeypatch, budget_hints, pending):
    """Replay text after an accepted leaf through real agents, Git, synthetic judge and audit."""
    from types import SimpleNamespace
    from arbor.core.llm.openai_responses import OpenAIResponsesProvider

    monkeypatch.setenv("JTR_JOB_END", str(int(time.time()) + 57600))
    monkeypatch.setenv("JTR_PROTOCOL", "dev20-repeat")
    session = setup / ".arbor/sessions/run_01"
    conf = resolve_config(yaml_path=str(CONFIG), role="coordinator")
    conf.cwd, conf.workspace_dir, conf.task = str(setup), str(session), "Optimize"
    conf.max_cycles, conf.jtr_role_prompts = 1, True
    fixed = pending == "fixed"
    timed = pending in ("timed", "active")
    if timed:
        from arbor.core import research_time
        real_now = research_time.now
        offset = [0]
        monkeypatch.setattr(research_time, "now", lambda: real_now() + offset[0])
        conf.provider = "claude-native"
        conf.jtr_time_only = True
        conf.max_cycles = 0
    text_mode = pending == "text" or fixed or timed
    conf.jtr_text_completion = text_mode
    if fixed:
        conf.provider = "claude-native"
        conf.jtr_fixed_cycles = True
    if text_mode:
        from arbor.coordinator.prompts import build_coordinator_system_prompt
        prompt = build_coordinator_system_prompt(conf)
        assert "FinishResearch" not in prompt and "After at least one experiment" not in prompt
        if timed:
            for phrase in ("When to Stop", "stop when done", "exhaust promising", "0 cycles", "Diminishing returns"):
                assert phrase not in prompt
        elif fixed:
            assert "Diminishing returns" not in prompt and "text-only report" in prompt
            assert "stop when done" not in prompt and "every response must call a tool" in prompt
            assert "exhaust promising directions" not in prompt
        else:
            assert "Diminishing returns across recent experiments" in prompt
    if pending and not timed:
        conf.max_cycles = 2 if fixed else 20
    assert not conf.jtr_executor_budget_hints
    conf.jtr_executor_budget_hints = budget_hints
    conf.executor_max_turns = 4
    judge = Judge(tmp_path, "101", git(setup, "rev-parse", "HEAD"))
    bus = EventBus()
    log = JsonlFileLogger(session / "events.jsonl")
    log.attach(bus)

    def call(key, name, **args):
        return dict(type="function_call", call_id=key, name=name, arguments=json.dumps(args))

    def message(text):
        return dict(type="message", role="assistant", content=[dict(type="output_text", text=text)])

    idea = "Mechanism: adjust. Hypothesis: improvement. Observable: score. Conflicts: none."
    more = [
        call("review", "TreeView", format="constraints"),
        call("reload", "LoadSkill", skill_name="idea_drafting"),
        call("second", "TreeAddNode", parent_id="1", hypothesis=idea.replace("adjust", "reorder")),
        call("untested", "TreeAddNode", parent_id="1", hypothesis=idea.replace("adjust", "split")),
        call("again", "RunExecutor", node_id="1.2"),
    ] if pending else []
    if fixed or timed:
        more.insert(0, message("I'm stopping here."))
        more.append(call("last-review", "TreeView", format="constraints"))
    reason = "diminishing_returns" if pending else "cycle_limit"
    coordinator = iter([
        call("read", "Read", file_path="README.md"),
        call("view", "TreeView", format="constraints"),
        call("load", "LoadSkill", skill_name="idea_drafting"),
        call("strategy", "TreeAddNode", parent_id="ROOT", hypothesis=idea),
        call("leaf", "TreeAddNode", parent_id="1", hypothesis=idea),
        message("I will dispatch it next." if text_mode else "Now dispatching 1.1."),
        call("dispatch", "RunExecutor", node_id="1.1"),
        *more,
        message("The measurements fell below baseline.") if text_mode else
        call("finish", "FinishResearch", reason=reason, summary="Measured policies fell below baseline."),
    ])
    actions = [
        call("policy", "Read", file_path=POLICY),
        call("edit", "Write", file_path=POLICY, content="0.75"),
        call("measure", "Evaluate"),
        message("Score 999"),
    ]
    if pending:
        actions.extend([
            call("policy2", "Read", file_path=POLICY),
            call("edit2", "Write", file_path=POLICY, content="0.80"),
            call("measure2", "Evaluate"),
            message("Score 999"),
        ])
    executor = iter(actions)
    parser = object.__new__(OpenAIResponsesProvider)
    hints = []

    class Replay(Provider):
        model = "offline-fixture"

        async def create(self, **kwargs):
            tools = {t["name"] for t in kwargs.get("tools") or []}
            if not tools:
                return await super().create(**kwargs)
            if "Evaluate" in tools:
                last = kwargs["messages"][-1]
                if last.get("_internal") == "turn_notice":
                    hints.append(last["content"])
            if text_mode:
                assert "FinishResearch" not in tools
            item = next(coordinator if "RunExecutor" in tools else executor)
            if text_mode and item["type"] == "message":
                from arbor.core.llm.base import TextBlock
                text = item["content"][0]["text"]
                if (pending == "timed" and text.startswith("The measurements")) or (
                    pending == "active" and text == "Score 999" and judge.calls == 4
                ):
                    offset[0] = 45361
                return LLMResponse([TextBlock(text)], "end_turn",
                                   raw_content=[{"type": "text", "text": text}])
            if (pending == "claude" or text_mode) and item["type"] == "function_call":
                from arbor.core.llm.base import ToolUseBlock
                block = ToolUseBlock(item["call_id"], item["name"], json.loads(item["arguments"]))
                return LLMResponse([block], "tool_use", raw_content=[vars(block)])
            raw = SimpleNamespace(output=[item], model=self.model, status="completed")
            return parser._parse_response(raw, strict=True)

    orchestrator = CoordinatorOrchestrator(conf, Replay(), bus)
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        address = str(Path(tmp) / "judge")
        monkeypatch.setenv("ARBOR_JTR_SOCKET", address)
        with socketserver.UnixStreamServer(address, Handler) as server:
            server.judge = judge
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                asyncio.run(orchestrator.run())
            finally:
                server.shutdown()
                thread.join()
                log.close()
    if pending == "active":
        assert next(coordinator)["call_id"] == "last-review"
        next(coordinator)
    assert next(coordinator, None) is next(executor, None) is None
    assert orchestrator.tree.get_node("1.1").score == 0.75
    assert git(setup, "show", f"trunk:{POLICY}") == "1"
    expected = 5 if pending else 4
    assert audit(tmp_path, "101") == expected
    rows = list(map(json.loads, (session / "events.jsonl").read_text().splitlines()))
    if pending:
        from campaigns.jtr.audit import check_stop
        assert orchestrator.tree.get_node("1.2").score == (None if pending == "active" else 0.80)
        leaf = orchestrator.tree.get_node("1.3")
        assert leaf.status == "pending" and leaf.score is None
        assert not any(e["type"] == "idea.pruned" for e in rows)
        if text_mode:
            assert not any(e["type"] == "guard.finish" for e in rows)
            history = list(map(json.loads, (session / ".coordinator/messages.jsonl").read_text().splitlines()))
            if timed:
                assert orchestrator.tree.meta["stop_protocol"] == "time-v1"
                assert [e["data"]["nudge"] for e in rows if e["type"] == "agent.continue"] == [1, 1]
                tree = json.loads((session / ".coordinator/idea_tree.json").read_text())
                baseline, = [e["data"] for e in rows if e["type"] == "guard.baseline"]
                assert baseline["search_seconds"] == 45360
                clock, = [e["data"] for e in rows if e["type"] == "guard.budget" and e["data"]["scope"] == "coordinator"]
                clock["charged_seconds"] = 45359
                with pytest.raises(ValueError, match="Invalid search clock"):
                    check_stop(rows, baseline, tree, session / ".coordinator/messages.jsonl")
                return
            if fixed:
                assert orchestrator.tree.meta["stop_protocol"] == "text-cycles-v1"
                assert [e["data"]["nudge"] for e in rows if e["type"] == "agent.continue"] == [1, 1]
                assert history[-3]["content"][0]["name"] == "TreeView"
                tree = json.loads((session / ".coordinator/idea_tree.json").read_text())
                baseline, = [e["data"] for e in rows if e["type"] == "guard.baseline"]
                for cap in (1, 3):
                    with pytest.raises(ValueError, match="cycle limit"):
                        check_stop(rows, dict(baseline, cycle_limit=cap), tree, session / ".coordinator/messages.jsonl")
                return
            nudge, = [i for i, m in enumerate(history) if m.get("_internal") == "premature_stop_nudge"]
            assert history[nudge]["role"] == "user"
            assert history[nudge + 1]["content"][0]["name"] == "RunExecutor"
            assert orchestrator.tree.meta["stop_protocol"] == "text-v1"
            transcript = session / ".coordinator/messages.jsonl"
            transcript.write_text('{"role":"assistant","content":[{"type":"text","text":""}]}\n')
            with pytest.raises(ValueError, match="Missing terminal Claude text"):
                audit(tmp_path, "101")
            return
        finish, = [e["data"] for e in rows if e["type"] == "guard.finish"]
        assert finish == {"reason": reason, "pending": ["1.3"], "cycles": 2}
        tree = json.loads((session / ".coordinator/idea_tree.json").read_text())
        transcript = session / ".coordinator/messages.jsonl"
        baseline, = [e["data"] for e in rows if e["type"] == "guard.baseline"]
        assert baseline["stop_protocol"] == "explicit-v2"
        finish["pending"] = []
        with pytest.raises(ValueError, match="frontier"):
            check_stop(rows, baseline, tree, transcript)
        finish["pending"] = ["1.3"]
        tree["meta"]["stop_protocol"] = baseline["stop_protocol"] = "explicit-v1"
        with pytest.raises(ValueError, match="frontier"):
            check_stop(rows, baseline, tree, transcript)
        return
    assert [e["data"]["executor_budget_hints"] for e in rows
            if e["type"] == "guard.baseline"] == [budget_hints]
    notices = [e["data"] for e in rows if e["type"] == "agent.notice"]
    assert [n["notice"] for n in notices] == hints
    assert [n["node_id"] for n in notices] == ["1.1"] * (4 if budget_hints else 0)
    if budget_hints:
        for turn, note in enumerate(hints, 1):
            assert f"turn {turn}/4" in note and "s available" in note
        assert "Only a text report" in hints[-1]
        assert "Only a text report" not in hints[-2]
    assert [e["type"] for e in rows if e["type"] in {
        "agent.continue", "guard.start", "guard.verified", "guard.finish",
        "guard.stop", "guard.final", "session.end",
    }] == ["agent.continue", "guard.start", "guard.verified", "guard.finish",
           "guard.stop", "guard.final", "session.end"]
    messages = list(map(json.loads, (session / ".coordinator/messages.jsonl").read_text().splitlines()))
    blocks = [b for m in messages if isinstance(m["content"], list) for b in m["content"]]
    ids = ["read", "view", "load", "strategy", "leaf", "dispatch", "finish"]
    assert [b["call_id"] for b in blocks if b["type"] == "function_call"] == ids
    assert [b["tool_use_id"] for b in blocks if b["type"] == "tool_result"] == ids

    # Simulate a stale checkpoint, a mismatched tool ID and a missing tool.end.
    transcript = session / ".coordinator/messages.jsonl"
    original = transcript.read_bytes()
    transcript.write_text("".join(json.dumps(m) + "\n" for m in messages[:-2]))
    with pytest.raises(ValueError, match="finish transcript"):
        audit(tmp_path, "101")
    messages[-1]["content"][0]["tool_use_id"] = "other"
    transcript.write_text("".join(json.dumps(m) + "\n" for m in messages))
    with pytest.raises(ValueError, match="finish transcript"):
        audit(tmp_path, "101")
    transcript.write_bytes(original)
    journal = session / "events.jsonl"
    saved = journal.read_bytes()
    journal.write_text("".join(
        json.dumps(e) + "\n" for e in rows
        if e["type"] != "tool.end" or e["data"]["name"] != "FinishResearch"
    ))
    with pytest.raises(ValueError, match="finish events"):
        audit(tmp_path, "101")
    journal.write_bytes(saved)
    assert audit(tmp_path, "101") == 4
