"""Strict join-tree campaign. Only trusted Arbor code can request a score."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..core.tools.base import ToolRejection

POLICY = "2phase_nsa/binary_plan/rewrite_policy.py"
TRUNK = "trunk"


def git(root: Path, *args: str) -> str:
    """Run a fixed Git operation without interpreting shell text."""
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def digest(data: bytes) -> str:
    """Return the judge's policy identity."""
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Measurement:
    """Score bound to the evaluated bytes and original ledger call."""

    sha: str
    score: float
    call: int


@dataclass
class Attempt:
    """An executor capability, never serialized into an agent prompt."""

    node: str
    number: int
    branch: str
    path: Path
    base: str
    last: Measurement | None = None
    tip: str | None = None


class Campaign:
    """Own judge access, experiment lifetimes and incumbent scores for one run."""

    def __init__(self, tree: Any, config: Any, socket: str):
        self.tree = tree
        self.root = Path(config.cwd).resolve()
        self.socket = socket
        self.comparison = (
            "dev_repeat" if os.getenv("JTR_PROTOCOL") == "dev20-repeat" else "test"
        )
        self.retries = config.eval_retries
        self.retry_delay = config.eval_retry_base_delay
        self.max_delay = config.eval_retry_max_delay
        self.tips: dict[str, str] = {}
        self.batch: set[str] = set()
        self.begin_dispatch = True
        self.propagation_lock = asyncio.Lock()
        self.threshold = float(config.merge_threshold)
        if not math.isfinite(self.threshold) or self.threshold < 0:
            raise ValueError("Invalid development threshold")
        self.live: dict[str, Attempt] = {}
        self.finished: dict[str, Attempt] = {}
        self.tested: set[str] = set()
        self.lock = asyncio.Lock()
        self.phase = "observe"
        self.incumbent = ""
        self.calls: list[int] = []
        self.broken = False
        self.stop_reason: str | None = None
        self.text_completion = config.jtr_text_completion
        self.fixed_cycles = config.jtr_fixed_cycles
        self.stop_protocol = "text-v1" if self.text_completion else "explicit-v2"
        if self.fixed_cycles:
            self.stop_protocol = "text-cycles-v1"
        self.time_only = config.jtr_time_only
        if self.time_only:
            self.stop_protocol = "time-v1"
            self.search_seconds = int(config.time_budget * (1 - config.budget_policy.normalized_finalization_fraction()))
        self.cycle_limit = config.max_cycles
        self.role_prompts = config.jtr_role_prompts
        self.executor_budget_hints = config.jtr_executor_budget_hints
        self.parallel = min(config.budget_policy.max_parallel_executors or 4, 4)

    def cycle_continuation(self) -> tuple[int, str] | None:
        """Only the live tree determines whether to continue a text-only turn."""
        from .tools.executor_run import _completed_cycles

        used = _completed_cycles(self.tree)
        if self.time_only:
            return used, "Arbor's clock is still active. Continue the research loop with a tool call."
        if (used >= self.cycle_limit or self.broken or self.live
                or self.tree.get_nodes_by_status("running")):
            return None  # The orchestrator independently checks terminal validity.
        return used, (
            f"Arbor has counted {used}/{self.cycle_limit} cycles. "
            "Continue the research loop with a tool call. "
            "Use TreeView to review the frontier if needed."
        )

    def event(self, name: str, **data: Any) -> None:
        """Persist the authority decision separately from model-supplied text."""
        self.tree.bus.emit("guard." + name, data)

    def reject(self, tool: str, reason: str) -> ToolRejection:
        """Keep the model-facing result and the audit event in agreement."""
        self.event("denied", tool=tool, reason=reason)
        return ToolRejection("Error: " + reason)

    async def request(
        self,
        role: str,
        split: str,
        path: Path,
        attempt: Attempt | None = None,
        command: str = "",
        timeout: int = 60,
    ) -> dict:
        """Send bytes, never a caller-selected command or path for the judge to execute."""
        async with self.lock:
            if self.broken:
                raise RuntimeError("Run integrity lost")
            if role in ("executor", "smoke") and (
                not attempt
                or self.live.get(attempt.node) is not attempt
                or path != attempt.path
            ):
                raise PermissionError("Attempt is not active")
            policy = (path / POLICY).read_bytes()
            if len(policy) > 65536:
                raise ValueError("Policy exceeds 64 KiB")
            token = uuid.uuid4().hex
            info = dict(
                request_id=token,
                role=role,
                split=split,
                repo=str(path),
                node_id=attempt.node if attempt else "ROOT",
                attempt=attempt.number if attempt else 0,
                branch=attempt.branch if attempt else TRUNK,
                policy_sha256=digest(policy),
                commit=git(path, "rev-parse", "HEAD"),
            )
            payload = dict(
                info, policy=policy.decode(), command=command, timeout_seconds=timeout
            )
            # Cancellation while queued or connecting must never submit a request.
            try:
                reader, writer = await asyncio.open_unix_connection(
                    self.socket, limit=1_000_000
                )
            except Exception:
                self.broken = True
                raise
            cancelled = None
            try:
                self.event("request", **info)
                writer.write(json.dumps(payload).encode() + b"\n")
                if role not in ("executor", "smoke"):
                    return await self.receive(reader, writer, info)

                # Once sent, the judge owns this ledger entry. Keep the lock
                # until its receipt is validated, even across repeated cancels.
                # asyncio.wait does not cancel the independent reader task.
                receipt = asyncio.create_task(self.receive(reader, writer, info))
                while not receipt.done():
                    try:
                        await asyncio.wait({receipt})
                    except asyncio.CancelledError as exc:
                        if cancelled is None:
                            cancelled = exc
                            self.event("drain", **info)
                response = receipt.result()
            except BaseException as error:
                self.broken = True
                if cancelled is not None:
                    raise cancelled from error
                raise
            finally:
                if not writer.is_closing():
                    writer.close()
            # Never return a late score or shell edit to the expired agent.
            if cancelled is not None:
                raise cancelled
            return response

    async def receive(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, info: dict
    ) -> dict:
        """Validate and journal one response within the original transport limit."""
        token = info["request_id"]
        role = info["role"]

        async def read_reply():
            await writer.drain()
            response = json.loads(await reader.readline())
            writer.close()
            await writer.wait_closed()
            return response

        response = await asyncio.wait_for(read_reply(), 930)
        if (
            response["request_id"] != token
            or response["policy_sha256"] != info["policy_sha256"]
        ):
            raise RuntimeError("Mismatched judge receipt")
        # Validate even if the caller has expired and will discard the output.
        if response["status"] == 200:
            if role == "smoke":
                updated = response["updated"].encode()
                if len(updated) > 65536 or digest(updated) != response["after"]:
                    raise RuntimeError("Invalid shell edit receipt")
            else:
                score = response.get("score")
                if type(score) not in (float, int) or not math.isfinite(score):
                    raise RuntimeError("Invalid judge score")
        if role != "smoke" and response["status"] != 429:
            if (
                type(response.get("call")) is not int
                or response["call"] != len(self.calls) + 1
            ):
                raise RuntimeError("Missing or duplicate judge call")
            self.calls.append(response["call"])
        elif response.get("call") is not None:
            raise RuntimeError("Unexpected judge call")
        self.event(
            "receipt",
            **info,
            call=response.get("call"),
            status=response["status"],
            score=response.get("score"),
            after=response.get("after"),
        )
        return response

    async def measure(
        self, role: str, split: str, path: Path, attempt: Attempt | None = None
    ) -> tuple[Measurement, str]:
        """Reject malformed and failed results, including printed zero scores on errors."""
        reply = await self.request(role, split, path, attempt)
        if split == self.comparison:
            for retry in range(self.retries):
                if reply["status"] not in (502, 503, 504):
                    break
                await asyncio.sleep(min(self.max_delay, self.retry_delay * 2**retry))
                reply = await self.request(role, split, path, attempt)
        score = reply.get("score")
        if (
            reply["status"] != 200
            or type(score) not in (float, int)
            or not math.isfinite(score)
            or not reply.get("call")
        ):
            raise ValueError(f"Judge rejected measurement: {reply['output'][:1000]}")
        return Measurement(reply["policy_sha256"], score, reply["call"]), reply[
            "output"
        ]

    async def initialize(self) -> None:
        """Measure the fixed seed independently on both splits, ignoring model caches."""
        if git(self.root, "branch", "--show-current") != TRUNK or git(
            self.root, "status", "--porcelain"
        ):
            raise RuntimeError("Strict mode requires a clean trunk")
        self.incumbent = git(self.root, "rev-parse", "HEAD")
        self.dev, _ = await self.measure("baseline", "dev", self.root)
        self.test, _ = await self.measure("baseline", self.comparison, self.root)
        if self.dev.sha != self.test.sha:
            raise RuntimeError("Baseline changed between splits")
        if self.role_prompts:
            self.tree.meta["score_unit"] = "points"
        self.tree.meta.update(
            stop_protocol=self.stop_protocol,
            comparison_split=self.comparison,
            baseline_score=self.dev.score,
            trunk_score=self.dev.score,
            test_baseline_score=self.test.score,
            test_trunk_score=self.test.score,
            eval_cmd="Evaluate (bound to {cwd}, node {node_id})",
            eval_cmd_test="GitMergeBranch only",
            metric_direction="maximize",
        )
        self.tree.save()
        self.event(
            "baseline",
            stop_protocol=self.stop_protocol,
            cycle_limit=self.cycle_limit,
            **({'search_seconds': self.search_seconds} if self.time_only else {}),
            role_prompts=self.role_prompts,
            executor_budget_hints=self.executor_budget_hints,
            compact_skills=os.getenv("JTR_COMPACT_SKILLS") == "1",
            response_read_seconds=os.getenv("JTR_RESPONSE_READ_SECONDS"),
            commit=self.incumbent,
            dev=self.dev.call,
            test=self.test.call,
            comparison_split=self.comparison,
            threshold=self.threshold,
        )

    def start(
        self, node: str, number: int, branch: str, path: Path, *, resume: bool = False
    ) -> Attempt:
        """Bind a freshly dispatched workspace to one node and one attempt."""
        base = git(path, "rev-parse", "HEAD")
        if node in self.live or git(path, "branch", "--show-current") != branch:
            raise RuntimeError("Duplicate or mismatched executor")
        expected = self.tips.get(node) if resume else self.incumbent
        if base != expected:
            self.broken = True
            raise RuntimeError("Executor started from the wrong commit")
        # Repairing an incomplete member keeps the original parallel comparison.
        if self.begin_dispatch:
            self.phase = "observe"
            if number == 1 or node not in self.batch:
                self.batch.clear()
                self.event("batch", incumbent=self.incumbent)
            self.begin_dispatch = False
        self.batch.add(node)
        a = Attempt(node, number, branch, path, base)
        self.live[node] = a
        self.finished.pop(node, None)
        self.event(
            "start",
            node_id=node,
            attempt=number,
            branch=branch,
            base=base,
            resume=resume,
            repo=str(path),
        )
        return a

    def close(self, a: Attempt) -> None:
        """Revoke evaluation before worktree cleanup, including on cancellation."""
        del self.live[a.node]
        self.event("close", node_id=a.node, attempt=a.number)

    def finish(self, a: Attempt, successful: bool) -> float | None:
        """Only score an attempt ending on the exact bytes last evaluated."""
        tip = git(self.root, "rev-parse", "refs/heads/" + a.branch)
        self.tips[a.node] = tip
        self.event("tip", node_id=a.node, attempt=a.number, commit=tip)
        data = subprocess.check_output(
            ["git", "-C", str(self.root), "show", f"{tip}:{POLICY}"]
        )
        if not successful or not a.last or digest(data) != a.last.sha:
            return None
        a.tip = tip
        self.finished[a.node] = a
        self.event(
            "verified", node_id=a.node, attempt=a.number, commit=tip, call=a.last.call
        )
        return a.last.score

    async def merge(
        self,
        node_id: str,
        source_branch: str,
        target_branch: str = TRUNK,
        **kwargs: Any,
    ) -> str:
        """Test an immutable executor commit once and promote only a strict improvement."""
        a = self.finished.get(node_id)
        node = self.tree.get_node(node_id)
        if (
            not a
            or not a.tip
            or not a.last
            or node.status != "done"
            or self.live
            or source_branch != a.branch
            or target_branch != TRUNK
            or "test_score" in kwargs
            or git(self.root, "rev-parse", "refs/heads/" + a.branch) != a.tip
        ):
            return self.reject(
                "GitMergeBranch", "merge requires a verified completed executor and exact branch"
            )
        if (
            a.last.score <= self.dev.score
            or a.last.score - self.dev.score
            < abs(self.dev.score) * self.threshold / 100
        ):
            return self.reject("GitMergeBranch", "insufficient development improvement")
        if node_id not in self.batch or any(
            other.last and other.last.score > a.last.score
            for key, other in self.finished.items()
            if key in self.batch
        ):
            return self.reject("GitMergeBranch", "only a top dev score in the current batch qualifies")
        if a.last.sha in self.tested or a.last.sha == self.dev.sha:
            return self.reject("GitMergeBranch", "policy already tested")
        if git(self.root, "diff", "--name-only", self.incumbent, a.tip) != POLICY:
            return self.reject("GitMergeBranch", "candidate must change only the policy")
        if not self.clean():
            raise RuntimeError("Unexpected trunk change")
        with tempfile.TemporaryDirectory(prefix="merge-eval-") as tmp:
            checkout = Path(tmp) / "candidate"
            git(self.root, "worktree", "add", "-q", "--detach", str(checkout), a.tip)
            try:
                if digest((checkout / POLICY).read_bytes()) != a.last.sha:
                    raise RuntimeError("Candidate digest mismatch")
                self.tested.add(a.last.sha)
                self.batch.clear()
                test, _ = await self.measure("merge", self.comparison, checkout, a)
            finally:
                git(self.root, "worktree", "remove", "--force", str(checkout))
        if test.sha != a.last.sha or test.score <= self.test.score:
            return self.reject("GitMergeBranch", "verification score did not improve")
        if not self.clean():
            raise RuntimeError("Trunk changed during evaluation")
        # Require the proposed merge tree to equal the evaluated commit, even on stale forks.
        merged = git(self.root, "merge-tree", "--write-tree", self.incumbent, a.tip)
        if merged != git(self.root, "rev-parse", a.tip + "^{tree}"):
            raise RuntimeError("Merge would change evaluated bytes")
        self.broken = True
        git(self.root, "merge", "--no-ff", "-m", f"Merge {node_id}", a.tip)
        self.incumbent = git(self.root, "rev-parse", "HEAD")
        self.dev, self.test = a.last, test
        if not self.clean():
            raise RuntimeError("Unexpected merged policy")
        self.tree.update_node(node_id, status="merged", test_score=test.score)
        self.tree.meta.update(trunk_score=self.dev.score, test_trunk_score=test.score)
        self.tree.save()
        self.event(
            "promotion",
            node_id=node_id,
            commit=self.incumbent,
            candidate=a.tip,
            dev=a.last.call,
            test=test.call,
        )
        self.broken = False
        return f"Successfully merged {source_branch} into trunk. Merge commit: {self.incumbent}. Verified score {test.score}."

    def clean(self) -> bool:
        """Check the actual current branch, commit and candidate against trusted state."""
        return (
            git(self.root, "branch", "--show-current") == TRUNK
            and git(self.root, "rev-parse", "HEAD") == self.incumbent
            and not git(self.root, "status", "--porcelain")
            and digest((self.root / POLICY).read_bytes()) == self.dev.sha
        )

    async def finalize(self) -> None:
        """Record final test separately so noise cannot retroactively change admission."""
        if self.live or self.broken or not self.clean():
            raise RuntimeError("Incomplete or inconsistent run")
        final, _ = await self.measure("final", self.comparison, self.root)
        self.tree.meta.update(
            test_incumbent_score=self.test.score, test_trunk_score=final.score
        )
        self.tree.save()
        self.event(
            "final", commit=self.incumbent, call=final.call, calls=len(self.calls)
        )
