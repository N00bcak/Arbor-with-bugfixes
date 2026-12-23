"""Tool boundary for the join-tree campaign. Models never choose a judge or a Git ref to execute."""

from __future__ import annotations

import fnmatch
import re
import statistics
from pathlib import Path
from typing import Any

from ...core.tools.base import Tool, ToolRejection
from ..jtr import POLICY, Attempt, Campaign, git


class Restricted(Tool):
    """Expose only capabilities explicitly assigned to the current role."""

    def __init__(self, tool: Tool, campaign: Campaign, attempt: Attempt | None = None):
        super().__init__(cwd=tool.cwd, persist_results=False)
        self.inner = tool
        self.run = campaign
        self.attempt = attempt
        self.name = tool.name
        self.is_read_only = self.name in ("Read", "Glob", "Grep")
        self.description = tool.description
        self.input_schema = tool.input_schema
        self.root = Path(tool.cwd).resolve()
        self.files = (
            set(git(self.root, "ls-files").splitlines())
            if self.name in ("Glob", "Grep", "Read")
            else set()
        )
        if self.name in ("Bash", "RunTraining"):
            self.description = (
                "Run a local smoke test in a disposable offline snapshot. "
                "Writable policy in current directory, persistent scratch in results/. No Git. Successful commands save policy edits. "
                "Use Edit/Write for changes and Evaluate for dev scores."
            )
            self.input_schema = {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "integer"},
                },
                "required": ["command"],
            }
        if self.name == "ResumeExecutor":
            self.input_schema = dict(
                self.input_schema,
                properties={
                    k: v
                    for k, v in self.input_schema["properties"].items()
                    if k != "extra_turns"
                },
            )
            self.description = (
                "Continue a needs_retry branch with the configured executor turn limit."
            )
        if self.name == "Grep":
            self.description = "Find literal text across tracked files. Optional path limits the search."
            self.input_schema = {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["pattern"],
            }
        if self.name in ("TreeUpdateNode", "TreeSetMeta", "GitMergeBranch"):
            permitted = {
                "TreeUpdateNode": {"node_id", "insight", "related_work"},
                "TreeSetMeta": {"dataset_info"},
                "GitMergeBranch": {"node_id", "source_branch"},
            }[self.name]
            self.input_schema = dict(
                self.input_schema,
                properties={
                    k: v
                    for k, v in self.input_schema["properties"].items()
                    if k in permitted
                },
            )
            self.description = {
                "TreeUpdateNode": "Record interpretation. Scores, results and status are automatic.",
                "TreeSetMeta": "Record dataset information. Evaluation metadata is locked.",
                "GitMergeBranch": "Verify an eligible executor on the configured comparison split and promote if better.",
            }[self.name]

        if campaign.role_prompts:
            from ..jtr_prompts import describe
            describe(self, campaign.parallel)

    def deny(self, reason: str) -> str:
        """Record denied operations without executing them."""
        return self.run.reject(self.name, reason)

    def relative(self, path: str) -> str:
        """Reject absolute escapes and all symlinks before handing paths to tools."""
        target = (self.root / path).absolute()
        if target.resolve() != target or not target.is_relative_to(self.root):
            raise PermissionError("Outside allowed workspace")
        return str(target.relative_to(self.root))

    async def execute(self, **args: Any) -> str:
        """Apply role, location and lifecycle checks before dispatch."""
        run, a, name = self.run, self.attempt, self.name
        if run.broken:
            return self.deny("Run integrity lost")
        if a and run.live.get(a.node) is not a:
            return self.deny("Expired executor")
        if name in ("Read", "Write", "Edit"):
            path = self.relative(args["file_path"])
            if name == "Read":
                if path not in self.files:
                    return self.deny("Only tracked files are readable")
            elif not a or path != POLICY:
                return self.deny("Only the assigned policy is editable")
            args["file_path"] = str(self.root / path)
        if name in ("Glob", "Grep"):
            directory = self.relative(args.get("path") or ".")
            files = [
                p
                for p in sorted(self.files)
                if directory == "." or p == directory or p.startswith(directory + "/")
            ]
            if name == "Glob":
                return "\n".join(
                    p for p in files if fnmatch.fnmatchcase(p, args["pattern"])
                )
            return "\n".join(
                f"{p}:{i}: {line}"
                for p in files
                for i, line in enumerate(
                    (self.root / self.relative(p)).read_text().splitlines(), 1
                )
                if args["pattern"] in line
            )
        if name in ("Bash", "RunTraining"):
            if not a or args.keys() - {"command", "timeout"} or not args.get("command"):
                return self.deny("Use a foreground executor command")
            if args["command"].strip() in ("bash eval.sh", "bash ./eval.sh"):
                return await Evaluate(run, a).execute()
            result = await run.request(
                "smoke",
                "local",
                a.path,
                a,
                args["command"],
                int(args.get("timeout", 600)),
            )
            if result["status"] == 200:
                updated = result["updated"].encode()
                if result["after"] != result["policy_sha256"]:
                    (a.path / POLICY).write_bytes(updated)
                    git(a.path, "add", "--", POLICY)
                    git(
                        a.path,
                        "commit",
                        "-q",
                        "-m",
                        f"Executor shell edit {a.node}",
                        "--",
                        POLICY,
                    )
            output = f"Status {result['status']}\n{result['output']}"
            return output if result["status"] == 200 else ToolRejection(output)
        if name in ("TreeSetMeta", "TreeUpdateNode", "GitMergeBranch"):
            if args.keys() - self.input_schema["properties"].keys():
                return self.deny(
                    "Evaluation, hypothesis and lifecycle fields are runtime-owned"
                )
            if name == "GitMergeBranch":
                run.phase = "observe"
                return await run.merge(**args)
        if name == "ResumeExecutor" and "extra_turns" in args:
            return self.deny("Executor turn limit is fixed")
        if name == "TreeAddNode":
            if run.phase != "draft":
                return self.deny("First view constraints and load idea_drafting")
            fields = re.split(
                r"\b(Mechanism|Hypothesis|Observable|Conflicts)\s*:",
                args["hypothesis"],
                flags=re.I,
            )
            if [f.lower() for f in fields[1::2]] != [
                "mechanism",
                "hypothesis",
                "observable",
                "conflicts",
            ] or any(not f.strip() for f in fields[2::2]):
                return self.deny(
                    "Provide four nonempty fields in order: Mechanism, Hypothesis, Observable, Conflicts"
                )
        if name == "TreePrune" and (
            not isinstance(args.get("reason"), str) or not args["reason"].strip()
        ):
            return self.deny("TreePrune requires a nonempty reason")
        if name == "RunExecutorParallel":
            tasks = args.get("tasks")
            if not isinstance(tasks, list) or not 2 <= len(tasks) <= 4:
                return self.deny("Provide 2 to 4 tasks or use RunExecutor for one leaf")
            for i, task in enumerate(tasks):
                if (not isinstance(task, dict) or not isinstance(task.get("node_id"), str)
                        or not task["node_id"].strip()):
                    return self.deny(
                        f"tasks[{i}].node_id must be a nonempty string. "
                        'Use assigned IDs, e.g. tasks=[{"node_id":"1.1"},{"node_id":"1.2"}]'
                    )
            if len({t["node_id"] for t in tasks}) != len(tasks):
                return self.deny("Use a distinct node_id for each task")
        if name == "TreePrune" and run.tree.get_node(args.get("node_id")) is None:
            return self.deny("Unknown node_id. Check TreeView before pruning.")
        if name == "TreePrune" and run.fixed_cycles:
            # A single recursive prune can spend several cycles at once.
            from .executor_run import _completed_cycles, _CYCLE_STATUSES

            extra = sum(
                n.id != run.tree.root_id and n.status not in _CYCLE_STATUSES
                and any(p.id == args["node_id"] for p in run.tree.get_path_to_root(n.id))
                for n in run.tree.get_all_nodes()
            )
            if _completed_cycles(run.tree) + extra > run.cycle_limit:
                return self.deny("Pruning this subtree would exceed the cycle cap.")
        dispatch = name in ("RunExecutor", "ResumeExecutor", "RunExecutorParallel")
        if dispatch:
            run.begin_dispatch = True
        result = await self.inner.execute(**args)
        if dispatch and run.begin_dispatch:
            # Campaign.start clears the flag only after accepting a real worktree.
            run.event("denied", tool=name, reason="No executor started")
            return ToolRejection(result)
        if name == "TreePrune":
            run.phase = "observe"
        if run.role_prompts and name == "LoadSkill":
            from ..jtr_prompts import skill_instructions
            result = skill_instructions(result)
        if name == "TreeView":
            from .executor_run import _completed_cycles

            if args.get("format") == "constraints":
                run.phase = "constraints"
            if not result.startswith("Error:"):
                used = _completed_cycles(run.tree)
                remaining = max(0, run.cycle_limit - used)
                result = (
                    (f"Cycles used: {used}. No cycle cap. " if run.time_only else
                     f"Cycles used: {used}/{run.cycle_limit}. Remaining: {remaining}. ")
                    +
                    "Total nodes include ROOT and pending nodes, which consume no cycles.\n"
                    + result
                )
        if (
            name == "LoadSkill"
            and args.get("skill_name") == "idea_drafting"
            and result.startswith("# Skill: idea_drafting")
            and run.phase == "constraints"
        ):
            run.phase = "draft"
        return result


class FinishResearch(Tool):
    """Record a deliberate stop without changing the proposal tree."""

    name = "FinishResearch"
    description = (
        "Call alone to finish. Untried leaves stay pending. "
        "Give a reason and a brief evidence summary. Arbor computes all scores."
    )
    reasons = ("cycle_limit", "directions_exhausted", "diminishing_returns", "objective_satisfied")
    input_schema = {
        "type": "object",
        "properties": {
            "reason": {"type": "string", "enum": list(reasons)},
            "summary": {"type": "string", "minLength": 1},
        },
        "required": ["reason", "summary"],
        "additionalProperties": False,
    }

    def __init__(self, run: Campaign):
        super().__init__(cwd=str(run.root), persist_results=False)
        self.run = run

    def continuation_hint(self) -> str:
        from .executor_run import _completed_cycles

        run = self.run
        if not run.tips:
            return "No experiment has completed. Use a research tool to prepare or dispatch a leaf."
        if _completed_cycles(run.tree) >= run.cycle_limit:
            return "Cycle cap reached. Complete any final review and call FinishResearch alone with cycle_limit."
        pending = [n.id for n in run.tree.get_pending_leaves()]
        if pending:
            return (f"Pending leaves: {pending}. No dispatch occurred on this turn. "
                    "Use a tool to continue or call FinishResearch alone to stop deliberately.")
        return "Use the next research tool or call FinishResearch alone for a deliberate stop."

    async def execute(self, **args: Any) -> str:
        from .executor_run import _completed_cycles

        run = self.run
        reason, summary = args.get("reason"), args.get("summary")
        cycles = _completed_cycles(run.tree)
        pending = [n.id for n in run.tree.get_pending_leaves()]
        if (args.keys() != {"reason", "summary"} or reason not in self.reasons
                or not isinstance(summary, str) or not summary.strip()):
            error = "Provide only a valid reason and a nonempty summary"
        elif run.broken or run.live or run.stop_reason or run.tree.get_nodes_by_status("running"):
            error = "Run is inconsistent, still active or already closed"
        elif not run.tips:
            error = "No experiment has completed. Dispatch a leaf first"
        elif (reason == "cycle_limit") != (cycles >= run.cycle_limit):
            error = f"Use cycle_limit only at the cap. Consumed {cycles}/{run.cycle_limit}"
        else:
            run.event("finish", reason=reason, cycles=cycles, pending=pending)
            run.stop_reason = reason
            return summary.strip()
        run.event("denied", tool=self.name, reason=error)
        raise ValueError(error)


class Evaluate(Tool):
    """Measure the live attempt's committed policy via the private judge."""

    name = "Evaluate"
    description = "Evaluate your current rewrite_policy.py on dev. No arguments. The runtime records the score."
    input_schema = {"type": "object", "properties": {}, "additionalProperties": False}

    def __init__(self, run: Campaign, attempt: Attempt):
        super().__init__(cwd=str(attempt.path), persist_results=False)
        self.run, self.attempt = run, attempt

    async def execute(self, **args: Any) -> str:
        """Never accept user-selected identity, worktree, command, or split."""
        a = self.attempt
        if args or self.run.live.get(a.node) is not a:
            return self.run.reject(self.name, "invalid or expired attempt")
        if git(a.path, "status", "--porcelain", "--", POLICY):
            git(a.path, "add", "--", POLICY)
            git(a.path, "commit", "-q", "-m", f"Measure {a.node}", "--", POLICY)
        a.last = None
        a.last, output = await self.run.measure("executor", "dev", a.path, a)
        return output


class Inspect(Tool):
    """Read trusted history and statistics without giving the coordinator a shell."""

    name = "Inspect"
    is_read_only = True
    description = "Inspect trunk history, an executor's verified policy diff by node_id, or summarize numbers."
    input_schema = {
        "type": "object",
        "properties": {
            "node_id": {"type": "string"},
            "values": {"type": "array", "items": {"type": "number"}, "minItems": 1},
        },
    }

    def __init__(self, run: Campaign):
        super().__init__(cwd=str(run.root), persist_results=False)
        self.run = run

    async def execute(self, **args: Any) -> str:
        """Only runtime-recorded commit hashes reach Git."""
        if "values" in args:
            v = args["values"]
            return f"n={len(v)} mean={statistics.mean(v)} median={statistics.median(v)}"
        if "node_id" in args:
            a = self.run.finished.get(args["node_id"])
            if not a or not a.tip:
                return self.run.reject(self.name, "no verified attempt")
            return git(
                self.run.root, "diff", "--no-ext-diff", a.base, a.tip, "--", POLICY
            )
        return git(self.run.root, "log", "--first-parent", "--oneline", "-30")


def restrict(
    tools: list[Tool], run: Campaign, attempt: Attempt | None = None
) -> list[Tool]:
    """Build a closed registry. Newly introduced upstream tools require explicit review."""
    allowed = {"Read", "Glob", "Grep"}
    if attempt:
        allowed.update({"Edit", "Write", "Bash", "RunTraining"})
    else:
        allowed.update(
            {
                "TreeView",
                "TreeAddNode",
                "TreeUpdateNode",
                "TreeSetMeta",
                "TreePrune",
                "TreePropagate",
                "LoadSkill",
                "RecordFinding",
                "RunExecutor",
                "RunExecutorParallel",
                "ResumeExecutor",
                "GitMergeBranch",
            }
        )
    result: list[Tool] = [
        Restricted(t, run, attempt) for t in tools if t.name in allowed
    ]
    result.append(Evaluate(run, attempt) if attempt else Inspect(run))
    if not attempt and not run.text_completion:
        result.append(FinishResearch(run))
    return result
