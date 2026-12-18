"""Regression checks for the guarded campaign. All judges here are synthetic."""

import asyncio
import json
from pathlib import Path
import socketserver
import sys
import tempfile
import threading

import pytest

from arbor.coordinator.jtr import POLICY, digest, git
from arbor.coordinator.orchestrator import CoordinatorOrchestrator
from arbor.core.agent import Agent
from arbor.core.config_resolve import resolve_config
from arbor.core.llm.base import LLMResponse, TextBlock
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
            assert command in (f"echo 2 > {POLICY}", f"test $(cat {POLICY}) = 2")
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
print(json.dumps(dict(score=v * {scale})))
""")
    return repo


def test_campaign(tmp_path, setup, monkeypatch):
    """Exercise real worktrees, parallel attempts, retry, merge, Unix transport and audit."""
    repo = setup
    judge = Judge(tmp_path, "101", git(repo, "rev-parse", "HEAD"))
    conf = resolve_config(yaml_path=str(CONFIG), role="coordinator")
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
            a = tools["Evaluate"].attempt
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
                return "Could not score"
            v = "1.01" if a.node == "1.2" else "2"
            await tools["Write"].execute(file_path=POLICY, content="3")
            await tools["Edit"].execute(
                file_path=POLICY, old_string="3", new_string="1.01"
            )
            assert (a.path / POLICY).read_text() == "1.01"
            if v == "2":
                result = await tools["Bash"].execute(command=f"echo 2 > {POLICY}")
                assert result.startswith("Status 200"), result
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
        await tools["TreeView"].execute(format="constraints")
        await tools["LoadSkill"].execute(skill_name="idea_drafting")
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
        await run(tasks=[{"node_id": "1.1"}, {"node_id": "1.2"}])
        tree = orchestrator.tree
        assert tree.get_node("1.2").status == "needs_retry"
        await tools["ResumeExecutor"].execute(node_id="1.2")
        assert tree.get_node("1.2").score == 1.01
        for tool in expired:
            assert (await tool.execute()).startswith("Error")
        a = tree.get_node("1.1")
        assert a.score == 2 and a.status == "done", a
        merge = tools["GitMergeBranch"].execute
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
        assert tree.meta["trunk_score"] == 2 and tree.meta["test_trunk_score"] == 4
        assert "diff --git" in await tools["Inspect"].execute(node_id="1.1")
        await tools["TreeUpdateNode"].execute(
            node_id="1.2", insight="Small improvement"
        )
        assert tree.get_node("1.2").insight == "Small improvement"
        await tools["TreePropagate"].execute(node_id="1.2")
        assert tree.get_node("1").insight
        await tools["TreePrune"].execute(node_id="1.2", reason="Below threshold")
        assert tree.get_node("1.2").status == "pruned"
        return "Finished"

    monkeypatch.setattr(Agent, "run", scripted)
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
    assert len(expired) == 3
    assert audit(tmp_path, "101") == 6
    assert git(repo, "show", f"trunk:{POLICY}") == "2"
    graph = tmp_path / "graph.json"
    export = {
        "metadata": {"unresolved_judge_calls": []},
        "nodes": {},
        "evaluations": {},
    }
    rows = list(map(json.loads, judge.ledger.read_text().splitlines()))
    for a, s, r in zip(rows[::3], rows[1::3], rows[2::3]):
        key = str(a["call"])
        sha = s["policy_sha256"]
        export["nodes"][sha] = {
            "metadata": {"policy_sha256": sha},
            "raw_solution": (judge.patches / (sha + ".py")).read_text(),
        }
        export["evaluations"][key] = {
            "node_id": sha,
            "metadata": {"call": a["call"], "policy_sha256": sha},
            "metrics": {"primary": r["score"]},
        }
    graph.write_text(json.dumps(export))
    assert audit(tmp_path, "101", graph) == 6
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
    patch.write_text("changed")
    with pytest.raises(ValueError, match="Corrupt policy"):
        audit(tmp_path, "101")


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
    assert judge.handle(req.copy())["call"] == 250
    assert json.loads(judge.ledger.read_text().splitlines()[0])["timeout"] == 57
    with pytest.raises(ValueError):
        judge.handle(req.copy())
    assert judge.handle(dict(req, request_id="two"))["status"] == 429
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
    assert "trunk_score" in tools["TreeSetMeta"].input_schema["properties"]
    assert "score" in tools["TreeUpdateNode"].input_schema["properties"]
