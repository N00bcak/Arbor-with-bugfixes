"""Reconcile raw events, all judge calls, Git policy bytes and optional translated graph."""

from __future__ import annotations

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
    for event in events:
        name, data = event["type"], event["data"]
        node = data.get("node_id")
        if name == "executor.start":
            require(node not in native, "Duplicate dispatch")
            native[node] = data["branch"]
        elif name == "guard.start":
            require(
                node not in active and native[node] == data["branch"], "Invalid attempt"
            )
            active[node] = data
        elif name == "guard.close":
            require(active.pop(node)["attempt"] == data["attempt"], "Expired attempt")
        elif name == "executor.end":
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
        elif name == "guard.verified":
            verified[node] = data
        elif name == "guard.baseline":
            require(not baseline, "Duplicate baseline")
            baseline = data
        elif name == "idea.merged":
            merged.add(node)
        elif name == "guard.promotion":
            promotions.append(data)
        elif name == "guard.final":
            require(not final, "Duplicate final")
            final = data
    require(
        not native
        and not active
        and baseline
        and final
        and requests.keys() == receipts.keys(),
        "Missing lifecycle evidence",
    )
    require(
        len(rows) == 3 * final["calls"] and 3 <= final["calls"] <= 250,
        "Call count mismatch",
    )
    scores, admissions, evaluators = {}, {}, {}
    remaining = dict(receipts)
    actions = ledger.with_suffix(".actions.jsonl")
    if actions.exists():
        for row in map(json.loads, actions.read_text().splitlines()):
            require(row["event"] == "smoke", "Rejected or unaccounted request")
            receipt = remaining.pop(row["request_id"])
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
                role == "baseline" or split == ("dev" if role == "executor" else "test")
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
            scores[i] = result["score"]
        admissions[i] = admit
    require(
        not remaining and evaluators["dev"] != evaluators["test"],
        "Missing split or ledger row",
    )
    dev, test = baseline["dev"], baseline["test"]
    require(
        admissions[dev]["role"] == admissions[test]["role"] == "baseline"
        and admissions[dev]["split"] == "dev"
        and admissions[test]["split"] == "test"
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
        and tree["meta"]["test_trunk_score"] == scores[test],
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
            require(
                i not in seen
                and solution["metadata"]["policy_sha256"]
                == meta["policy_sha256"]
                == admissions[i]["policy_sha256"]
                == hashlib.sha256(solution["raw_solution"].encode()).hexdigest()
                and record["metrics"].get("primary") == scores.get(i),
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
