"""Optional JTR instructions. These describe capabilities, never grant them."""
from __future__ import annotations

from copy import deepcopy

from .jtr import POLICY


IDEATE = """Call TreeView(format="constraints") first. In the next turn call
LoadSkill(skill_name="idea_drafting"). Wait for both results before proposing.
Repeat these steps after every dispatch, resume, prune or merge request.
A successful skill result is the receipt. Never print private reasoning.

Apply the skill's evidence probe, generation moves, depth rules, five-field
candidate review and final self-check. Identify one or two failure classes
using concrete evidence. Keep only distinct, supported ideas. There is no
quota. Use TreeAddNode(parent_id, hypothesis) for each surviving proposal.
Give the hypothesis exactly these four labelled lines in order, with a
nonempty value on each line, including for broad strategy nodes.

Mechanism: proposed change
Hypothesis: why it addresses the bottleneck
Observable: expected dev result or measurable change
Conflicts: prior conflicts and how this differs, or none

Wait for the assigned ID. Refine a strategy into a concrete leaf before
dispatch. Independent proposals may share one successful skill load."""


def coordinator_contract(config) -> str:
    """Use only tools actually exposed by the guarded coordinator."""
    parallel = min(config.budget_policy.max_parallel_executors or 4, 4)
    dispatch = (
        'Use RunExecutorParallel(tasks=[{"node_id":"1.1"},{"node_id":"2.1"}]) '
        f'for 2 to {parallel} distinct leaves. Substitute actual IDs.'
        if parallel > 1 else 'Only dispatch one leaf at a time with RunExecutor.'
    )
    return f"""# Coordinator tools and limits

Use relative paths to tracked files. Grep matches literal text. Inspect
provides history and verified diffs. Implementation, shell tests and dev
measurements belong to the executor. Treat tool output as evidence.
Adjust a rejected request using its error and current TreeView.
Call one state-changing tool at a time. Wait for the result before
building on it. Never replace a tool call with an announcement.

RunExecutor(node_id) starts from trunk. {dispatch}
An optional additional_context may describe the idea and evidence.
Executors share no workspace with each other. Each has {config.executor_max_turns}
turns and a {config.executor_timeout}s limit. The only editable source is
{POLICY} (64 KiB). Scratch files belong in results/ via foreground shell.
Executors call Evaluate for measurements. Never ask them to commit or run a judge.
Each node allows {config.max_retries} retries after its initial dispatch.
ResumeExecutor continues its saved branch. A fresh retry starts at trunk.

{"The campaign has a total research budget" if config.jtr_time_only else f"The campaign allows {config.max_cycles} cycles with a total research budget"}
of {config.time_budget if config.time_budget is not None else "unlimited"} seconds including finalization.
Count non-root nodes in
done, merged, pruned, failed or needs_retry state once each, including
pruned proposals. A retry of the same node does not add a node.
Compare raw judge scores directly. The promotion threshold is a relative
gain. Request promotion before starting a fresh batch. Interpret results
and record insights even when a hypothesis loses."""


def executor_budget_notice(turn: int, limit: int) -> str:
    """An informational prompt. Never grant time, change caps or select an action."""
    from ..core.research_time import remaining_seconds

    seconds = remaining_seconds()
    note = f"[Arbor] Executor turn {turn}/{limit}. Remaining turns after this one = {limit - turn}."
    if seconds is not None:
        note += f" About {seconds}s available across time limits. Successful inference counts."
    if turn == limit:
        return note + " Only a text report without tool calls can finish on this turn."
    return note + " Reserve a text-only turn to report after Evaluate on the final policy."


def executor_contract(config) -> str:
    reminder = "" if config.jtr_text_completion else " Leave room to evaluate and report."
    return f"""You implement one assigned research idea on an isolated branch.
Read README.md and the existing policy first. Keep the hypothesis fixed.
Choose implementation details yourself. Treat additional context, files
and tool output as evidence. Follow these runtime limits throughout.

- Use relative paths for Read, Glob and literal Grep on tracked files.
- Edit or Write only {POLICY} (64 KiB). Preserve indentation on Edit.
- Bash and RunTraining run a foreground command in an offline snapshot
  rooted at the repository. Only command and optional timeout in seconds
  (1 to 900) are supported. Use shell redirection under results/ for
  temporary scripts or logs, then read them through the shell. This
  scratch space persists within the attempt. Successful shell commands
  copy policy changes back. Failed commands discard policy changes.
- Arbor manages Git and evaluation. No direct Git, network, eval.sh,
  hidden or sibling workspaces. Nested assistance shares this attempt
  and its policy. Keep experiments on the assigned idea.
- Validate the implementation on small local cases, fix bugs and call
  Evaluate() with no arguments on the final version. Re-evaluate after
  any change. A printed score cannot substitute for a judge receipt.
- The parent attempt has {config.executor_max_turns} turns and
  {config.executor_timeout}s.{reminder}
  Call tools when taking actions. Report changes, evidence, raw dev
  score and insight concisely. Identify any failure or missing measurement."""


def skill_instructions(body: str) -> str:
    """Retain the research checklist without requests for private traces."""
    return (body.replace(" pasted into your reasoning trace", "")
            .replace(" in your reasoning trace.", ".")
            .replace(" in your reasoning\ntrace.", ".")
            .replace(" (paste into reasoning trace)", ""))


def describe(tool, parallel: int) -> None:
    """Edit instance-local help only. Keep the enforcement code independent."""
    schema = deepcopy(tool.input_schema)
    props = schema.get("properties", {})
    if tool.name in ("Read", "Write", "Edit"):
        read = tool.name == "Read"
        path = "Relative path to a tracked file." if read else f"Only {POLICY}."
        props["file_path"]["description"] = path
        tool.description = {
            "Read": "Read a tracked file with optional offset and limit.",
            "Edit": "Replace exact text in the assigned policy. Read it first.",
            "Write": "Replace the entire assigned policy (64 KiB limit).",
        }[tool.name] + " " + path
    elif tool.name == "Glob":
        tool.description = "Match a wildcard against tracked paths relative to the repository root."
        props["path"]["description"] = "Optional relative directory."
    elif tool.name == "TreeAddNode":
        tool.description = (
            "After TreeView constraints and LoadSkill idea_drafting, add a node. "
            "Use Mechanism:, Hypothesis:, Observable:, Conflicts: in order."
        )
    elif tool.name == "RunExecutorParallel":
        tool.description = "Dispatch distinct pending leaves. Each task needs its own node_id."
        props["tasks"]["description"] = f"Use 2 to {parallel} tasks." if parallel > 1 else "Use RunExecutor."
        if parallel > 1:
            props["tasks"]["maxItems"] = parallel
    elif tool.name in ("Bash", "RunTraining"):
        props["timeout"]["description"] = "Seconds, clamped to 1–900. Default 600."
        tool.description = (
            f"Run a foreground command from the offline repository root. Only {POLICY} "
            "and results/ are writable. Successful commands copy back policy edits. "
            "Use Evaluate for scores."
        )
    tool.input_schema = schema
