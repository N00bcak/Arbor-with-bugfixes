"""Reconcile raw events, all judge calls, Git policy bytes and optional translated graph."""

from __future__ import annotations

from collections import deque
import hashlib
import json
from pathlib import Path
import subprocess
import sys

POLICY = "2phase_nsa/binary_plan/rewrite_policy.py"


def require(ok: bool, reason: str) -> None:
    """Never silently skip evidence, including when Python optimization is enabled."""
    if not ok:
        raise ValueError(reason)


def check_finish_transcript(path: Path, reason: str) -> None:
    """The shutdown checkpoint must include the actual terminal exchange."""
    error = "Missing or inconsistent finish transcript"
    require(path.is_file(), error)
    with path.open(encoding="utf-8") as stream:
        tail = deque(map(json.loads, stream), maxlen=2)
    require(len(tail) == 2, error)
    request, response = tail
    require(request["role"] == "assistant" and response["role"] == "user"
            and isinstance(request["content"], list)
            and isinstance(response["content"], list) and len(response["content"]) == 1, error)
    calls = [b for b in request["content"] if b["type"] in ("function_call", "tool_use")]
    require(len(calls) == 1 and calls[0]["name"] == "FinishResearch", error)
    call, result = calls[0], response["content"][0]
    if call["type"] == "function_call":
        key, args = call["call_id"], call["arguments"]
        if isinstance(args, str):
            args = json.loads(args)
    else:
        key, args = call["id"], call["input"]
    require(isinstance(key, str) and key.strip() and isinstance(args, dict)
            and set(args) == {"reason", "summary"} and args["reason"] == reason
            and isinstance(args["summary"], str) and args["summary"].strip()
            and result["type"] == "tool_result" and result["tool_use_id"] == key
            and not result.get("is_error") and result["content"], error)


def check_stop(events: list[dict], baseline: dict, tree: dict, transcript: Path) -> None:
    """Reconcile the host's stop decision with the persisted frontier."""
    protocol = baseline.get("stop_protocol")
    require(protocol == tree["meta"].get("stop_protocol"), "Stop protocol mismatch")
    finish = [i for i, event in enumerate(events) if event["type"] == "guard.finish"]
    stop = [i for i, event in enumerate(events) if event["type"] == "guard.stop"]
    if protocol is None:
        require(not finish and not stop, "Unversioned stop")
        return  # Pre-protocol sessions have no evidence of explicit completion.
    if protocol in ("text-v1", "text-cycles-v1", "time-v1"):
        if protocol == "text-cycles-v1":
            require(_completed_cycles(tree) == baseline["cycle_limit"] > 0,
                    "Text stop disagrees with cycle limit")
        require(not finish and len(stop) == 1, "Invalid text stop events")
        s = stop[0]
        outcome = events[s]["data"]
        require(outcome["exit_reason"] == "ok" and outcome["reason"] == ("research_limit" if protocol == "time-v1" else "text_end")
                and outcome["turns"] == events[-1]["data"]["turns"]
                and any(e["type"] == "guard.tip" for e in events[:s])
                and not any(e["type"] in ("executor.start", "guard.start", "guard.promotion",
                                          "guard.tip", "tool.start") for e in events[s:])
                and not any(e["type"] == "guard.final" for e in events[:s])
                and any(e["type"] == "guard.final" for e in events[s:])
                and all(n["status"] != "running" for n in tree["nodes"].values()),
                "Inconsistent text stop")
        if protocol == "time-v1":
            clocks = [(i, e["data"]) for i, e in enumerate(events)
                      if e["type"] == "guard.budget" and e["data"]["scope"] == "coordinator"]
            require(len(clocks) == 1 and clocks[0][0] < s, "Missing or duplicate search clock")
            clock = clocks[0][1]
            require(baseline["cycle_limit"] == 0 and clock["cutoff"] == "research_limit"
                    and clock["charged_seconds"] >= clock["limit_seconds"] == baseline["search_seconds"] > 0
                    and 0 <= clock["excluded_seconds"] <= clock["elapsed_seconds"]
                    and abs(clock["elapsed_seconds"] - clock["excluded_seconds"] - clock["charged_seconds"]) < 1e-6,
                    "Invalid search clock")
            return
        with transcript.open(encoding="utf-8") as stream:
            tail = deque(map(json.loads, stream), maxlen=1)
        require(bool(tail) and tail[0]["role"] == "assistant"
                and isinstance(tail[0]["content"], list) and bool(tail[0]["content"])
                and all(b["type"] == "text" and b["text"].strip() for b in tail[0]["content"]),
                "Missing terminal Claude text")
        return
    require(protocol in ("explicit-v1", "explicit-v2") and len(finish) == len(stop) == 1,
            "Missing or duplicate stop decision")
    f, s = finish[0], stop[0]
    decision, outcome = events[f]["data"], events[s]["data"]
    reason = decision["reason"]
    actions = [(i, e) for i, e in enumerate(events)
               if e["type"] in ("tool.start", "tool.end") and e["data"]["agent"] == "coordinator"]
    require(len(actions) >= 2, "Missing finish events")
    (start, begin), (end, done) = actions[-2:]
    require(start < f < end < s and begin["type"] == "tool.start" and done["type"] == "tool.end"
            and begin["data"]["name"] == done["data"]["name"] == "FinishResearch"
            and done["data"]["ok"] is True, "Inconsistent finish events")
    check_finish_transcript(transcript, reason)
    require(
        f < s < next(i for i, event in enumerate(events) if event["type"] == "guard.final")
        and any(e["type"] == "guard.tip" for e in events[:f])
        and not any(e["type"] in ("executor.start", "guard.start", "guard.promotion")
                    for e in events[f:])
        and outcome["exit_reason"] == "ok" and outcome["reason"] == reason
        and outcome["turns"] == events[-1]["data"]["turns"],
        "Inconsistent stop decision",
    )
    nodes = [v for k, v in tree["nodes"].items() if k != tree["root_id"]]
    pending = [n["id"] for n in nodes if n["status"] == "pending" and not n["children_ids"]]
    voluntary = {"directions_exhausted", "diminishing_returns"}
    if protocol == "explicit-v2":
        voluntary.add("objective_satisfied")
    cycles = _completed_cycles(tree)
    require(
        not any(n["status"] == "running" for n in nodes)
        and sorted(pending) == sorted(decision["pending"]) and decision["cycles"] == cycles
        and (reason == "cycle_limit" if cycles >= baseline["cycle_limit"] else
             reason in voluntary and (protocol == "explicit-v2" or not pending)),
        "Stop disagrees with final frontier",
    )


def _completed_cycles(tree: dict) -> int:
    """Recompute the host's cycle count from the persisted frontier."""
    return sum(n["status"] in ("done", "merged", "pruned", "failed", "needs_retry")
               for k, n in tree["nodes"].items() if k != tree["root_id"])


def audit(root: Path, job: str, graph: Path | None = None) -> int:
    """Check one fresh session. Any unexplained or partial record blocks acceptance."""
    repo = root / "task_repo"
    (session,) = repo.glob(".arbor/sessions/run_*")
    ledger = root / "logs" / f"judge_{job}.jsonl"
    tree = json.loads((session / ".coordinator/idea_tree.json").read_text())
    events = list(map(json.loads, (session / "events.jsonl").read_text().splitlines()))
    rows = list(map(json.loads, ledger.read_text().splitlines()))
    require(
        events[-1]["type"] == "session.end"
        and events[-1]["data"]["exit_reason"] == "ok",
        "Unfinished session",
    )
    requests, receipts, active, native, verified, merged = {}, {}, {}, {}, {}, set()
    baseline = final = None
    promotions = []
    pending = {}
    tips = {}
    batch = set()
    selected = None
    trunk = None
    measured = {}
    for event in events:
        name, data = event["type"], event["data"]
        node = data.get("node_id")
        if name == "executor.start":
            require(node not in native, "Duplicate dispatch")
            native[node] = data["branch"]
        elif name == "guard.batch":
            require(data["incumbent"] == trunk and not active, "Wrong batch incumbent")
            batch.clear()
            selected = None
        elif name == "guard.start":
            expected = tips.get(node) if data["resume"] else trunk
            require(expected and data["base"] == expected, "Unexpected attempt base")
            batch.add(node)
            require(
                node not in active and native[node] == data["branch"], "Invalid attempt"
            )
            active[node] = data
        elif name == "guard.close":
            require(active.pop(node)["attempt"] == data["attempt"], "Expired attempt")
        elif name == "guard.tip":
            require(node in native and node not in active, "Unbound attempt tip")
            tips[node] = data["commit"]
        elif name == "guard.propagated":
            if node in pending:
                pending[node].discard(data["ancestor"])
        elif name == "executor.end":
            parent = tree["nodes"][node]["parent_id"]
            pending[node] = set()
            while parent is not None:
                require(parent not in pending[node], "Cyclic tree")
                pending[node].add(parent)
                parent = tree["nodes"][parent]["parent_id"]
            require(
                node not in active and native.pop(node) == data["branch"],
                "Executor mismatch",
            )
        elif name == "guard.request":
            rid = data["request_id"]
            require(rid not in requests, "Duplicate request")
            if data["role"] in ("executor", "smoke"):
                require(
                    all(
                        data[k] == active[node][k]
                        for k in ("branch", "attempt", "repo")
                    ),
                    "Unbound request",
                )
            if data["role"] == "merge":
                require(
                    node in batch and selected in (None, node) and node in verified,
                    "Outside current batch",
                )
                best = max(
                    measured[verified[k]["call"]] for k in batch if k in verified
                )
                require(
                    measured[verified[node]["call"]] == best,
                    "Lower-ranked held-out request",
                )
                selected = node
                require(
                    not native
                    and node in verified
                    and data["commit"] == verified[node]["commit"]
                    and data["attempt"] == verified[node]["attempt"],
                    "Unverified held-out request",
                )
            requests[rid] = data
        elif name == "guard.receipt":
            rid = data["request_id"]
            require(
                rid not in receipts and requests[rid].items() <= data.items(),
                "Receipt mismatch",
            )
            receipts[rid] = data
            if data["call"] is not None and data["status"] == 200:
                measured[data["call"]] = data["score"]
        elif name == "guard.verified":
            require(tips[node] == data["commit"], "Wrong verified tip")
            verified[node] = data
        elif name == "guard.baseline":
            require(not baseline, "Duplicate baseline")
            baseline = data
            trunk = data["commit"]
        elif name == "idea.merged":
            merged.add(node)
        elif name == "guard.promotion":
            promotions.append(data)
            trunk = data["commit"]
            batch.clear()
        elif name == "guard.final":
            require(not final, "Duplicate final")
            final = data
    require(
        not native
        and not active
        and not any(pending.values())
        and baseline
        and final
        and requests.keys() == receipts.keys(),
        "Missing lifecycle evidence",
    )
    check_stop(events, baseline, tree, session / ".coordinator/messages.jsonl")
    require(
        len(rows) == 3 * final["calls"] and 3 <= final["calls"] <= 250,
        "Call count mismatch",
    )
    comparison = baseline.get("comparison_split", "test")
    require(
        comparison in ("test", "dev_repeat")
        and tree["meta"].get("comparison_split", "test") == comparison,
        "Protocol mismatch",
    )
    scores, admissions, evaluators = {}, {}, {}
    remaining = dict(receipts)
    actions = ledger.with_suffix(".actions.jsonl")
    if actions.exists():
        for row in map(json.loads, actions.read_text().splitlines()):
            rid = row["request_id"]
            receipt = remaining.pop(rid)
            require(requests[rid].items() <= row.items(), "Wrong action attribution")
            if row["event"] == "rejected_budget":
                require(
                    receipt["status"] == 429
                    and receipt["call"] is None
                    and receipt["score"] is None
                    and receipt["role"] in ("executor", "merge"),
                    "Unverified budget denial",
                )
                continue
            require(row["event"] == "smoke", "Rejected or unaccounted request")
            require(
                receipt["role"] == "smoke"
                and receipt["policy_sha256"] == row["policy_sha256"]
                and receipt["status"] == row["status"]
                and receipt["after"] == row.get("after"),
                "Smoke test mismatch",
            )
            if row.get("after"):
                patch = ledger.with_suffix(".patches") / (row["after"] + ".py")
                require(
                    hashlib.sha256(patch.read_bytes()).hexdigest() == row["after"],
                    "Corrupt shell output",
                )

    def policy(ref: str) -> str:
        """Hash the actual committed policy independently."""
        buf = subprocess.check_output(["git", "-C", repo, "show", f"{ref}:{POLICY}"])
        return hashlib.sha256(buf).hexdigest()

    for i in range(1, final["calls"] + 1):
        group = rows[3 * i - 3 : 3 * i]
        admit, snap, result = group
        require(
            [r["event"] for r in group] == ["admit", "snapshot", "result"]
            and all(r["call"] == i for r in group),
            f"Broken call {i}",
        )
        receipt = remaining.pop(admit["request_id"])
        require(
            all(admit[k] == receipt[k] for k in requests[admit["request_id"]])
            and receipt["call"] == i
            and receipt["status"] == result["status"]
            and receipt["score"] == result["score"],
            f"Mismatch for call {i}",
        )
        sha = snap["policy_sha256"]
        require(
            sha == admit["policy_sha256"] == policy(admit["commit"]),
            f"Untracked policy {i}",
        )
        saved = (ledger.with_suffix(".patches") / (sha + ".py")).read_bytes()
        require(hashlib.sha256(saved).hexdigest() == sha, f"Corrupt policy {i}")
        role, split = admit["role"], admit["split"]
        require(
            role in ("baseline", "executor", "merge", "final")
            and (
                role == "baseline"
                or split == ("dev" if role == "executor" else comparison)
            ),
            f"Unauthorized split {i}",
        )
        require(
            evaluators.setdefault(split, admit["evaluator"]) == admit["evaluator"],
            "Changed evaluator",
        )
        if result["status"] == 200:
            require(
                json.loads(result["output"].strip().splitlines()[-1])["score"]
                == result["score"],
                "Score disagrees with judge output",
            )
            if comparison == "dev_repeat":
                require(
                    json.loads(result["output"].strip().splitlines()[-1])["total"]
                    == 20,
                    "Wrong workload size",
                )
            scores[i] = result["score"]
        admissions[i] = admit
    require(
        not remaining
        and set(evaluators) == {"dev", comparison}
        and (evaluators["dev"] == evaluators[comparison])
        == (comparison == "dev_repeat"),
        "Missing split or ledger row",
    )
    dev, test = baseline["dev"], baseline["test"]
    require(
        admissions[dev]["role"] == admissions[test]["role"] == "baseline"
        and admissions[dev]["split"] == "dev"
        and admissions[test]["split"] == comparison
        and policy(baseline["commit"])
        == admissions[test]["policy_sha256"]
        == admissions[dev]["policy_sha256"],
        "Baseline mismatch",
    )
    for node, item in verified.items():
        call = item["call"]
        record = tree["nodes"][node]
        require(
            admissions[call]["node_id"] == node
            and admissions[call]["role"] == "executor"
            and admissions[call]["attempt"]
            == item["attempt"]
            == record.get("attempt", 1)
            and admissions[call]["branch"] == record["code_ref"]
            and scores[call] == record["score"]
            and record["result"] == f"Dev judge call {call}, score {scores[call]}"
            and policy(item["commit"]) == admissions[call]["policy_sha256"],
            "Unverified node score",
        )
    for node, record in tree["nodes"].items():
        if node != tree["root_id"] and (
            record.get("score") is not None or record["status"] in ("done", "merged")
        ):
            require(node in verified, "Unattributed node result")
    require(merged == {p["node_id"] for p in promotions}, "Unexplained promotion")
    incumbent = baseline["commit"]
    for p in promotions:
        d, t = p["dev"], p["test"]
        require(
            verified[p["node_id"]]["call"] == d
            and admissions[t]["role"] == "merge"
            and admissions[t]["node_id"] == p["node_id"]
            and admissions[t]["commit"]
            == p["candidate"]
            == verified[p["node_id"]]["commit"]
            and tree["nodes"][p["node_id"]]["test_score"] == scores[t]
            and policy(p["commit"])
            == admissions[t]["policy_sha256"]
            == admissions[d]["policy_sha256"]
            and scores[d] > scores[dev]
            and scores[d] - scores[dev]
            >= abs(scores[dev]) * baseline["threshold"] / 100
            and scores[t] > scores[test],
            "Invalid promotion",
        )
        parents = subprocess.check_output(
            ["git", "-C", repo, "show", "-s", "--format=%P", p["commit"]], text=True
        )
        require(
            parents.split() == [incumbent, p["candidate"]], "Unexpected merge parents"
        )
        dev, test, incumbent = d, t, p["commit"]
    last = final["call"]
    require(
        last == len(admissions)
        and last in scores
        and admissions[last]["role"] == "final"
        and final["commit"] == incumbent == admissions[last]["commit"]
        and policy("trunk") == admissions[last]["policy_sha256"]
        and tree["meta"]["trunk_score"] == scores[dev]
        and tree["meta"]["test_incumbent_score"] == scores[test]
        and tree["meta"]["test_trunk_score"] == scores[last]
        and tree["meta"]["test_baseline_score"] == scores[baseline["test"]]
        and tree["meta"]["baseline_score"] == scores[baseline["dev"]],
        "Final state disagrees with judge",
    )
    if graph:
        export = json.loads(graph.read_text())
        require(
            not export["metadata"]["unresolved_judge_calls"], "Unresolved graph calls"
        )
        evaluations = export["evaluations"]
        seen = set()
        for record in (
            evaluations.values() if isinstance(evaluations, dict) else evaluations
        ):
            meta = record["metadata"]
            i = meta["call"]
            solution = export["nodes"][record["node_id"]]
            admission = admissions[i]
            last_edit = subprocess.check_output(
                [
                    "git",
                    "-C",
                    repo,
                    "log",
                    "-1",
                    "--format=%H",
                    admission["commit"],
                    "--",
                    POLICY,
                ],
                text=True,
            ).strip()
            require(
                i not in seen
                and meta["status"] == rows[3 * i - 1]["status"]
                and meta["worktree"] == admission["repo"]
                and record["outcome"] == ("scored" if i in scores else "eval_failure")
                and solution["metadata"]["commit_sha"]
                in (admission["commit"], last_edit)
                and solution["metadata"]["policy_sha256"]
                == meta["policy_sha256"]
                == admissions[i]["policy_sha256"]
                == hashlib.sha256(solution["raw_solution"].encode()).hexdigest()
                and record["metrics"].get("primary") == scores.get(i)
                and record["metrics"].get("score", scores.get(i)) == scores.get(i)
                and record.get("score", scores.get(i)) == scores.get(i),
                "Wrong graph measurement",
            )
            seen.add(i)
        require(seen == set(admissions), "Missing graph measurements")
    return len(admissions)


if __name__ == "__main__":
    count = audit(
        Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]) if len(sys.argv) > 3 else None
    )
    print(f"Reconciled {count} calls. Graph checked: {len(sys.argv) > 3}")
