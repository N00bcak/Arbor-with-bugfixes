"""Private single-run judge. No HTTP, user-selected paths or fallback split."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socketserver
import subprocess
import sys
import tempfile
import time

POLICY = "2phase_nsa/binary_plan/rewrite_policy.py"
# Only the verified dev20 wrapper has this run_engine contract.
TIMED_DEV = "4fc610fbe32a30fdb5f1e1f7cc35a1f586044f39404e47ab9b8187e1a4c21b6c"
BASE = "03dc2f05b0f511d02e4a426e33af56e269a96f1d"
ROLES = {
    ("baseline", "dev"),
    ("baseline", "test"),
    ("executor", "dev"),
    ("merge", "test"),
    ("final", "test"),
    ("smoke", "local"),
}


def run(argv: list[str], timeout: float, directory: Path, *, pass_fds=()) -> tuple[int, str]:
    """Run without credentials and kill the process group on timeout."""
    with tempfile.TemporaryFile() as stdout:
        proc = subprocess.Popen(
            argv,
            cwd=directory,
            env={"PATH": "/usr/bin:/bin"},
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            pass_fds=pass_fds,
        )
        try:
            rc = proc.wait(timeout=timeout)
            # A successful shell can still leave background processes.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            return 504, "Timed out"
        stdout.seek(0)
        data = stdout.read(65537)
        if len(data) > 65536:
            return 422, "Output exceeds 64 KiB"
        return (200 if rc == 0 else 422), data.decode(errors="replace")


def sandbox() -> list[str]:
    """Build a clean Linux namespace without credentials, host Git or network access."""
    argv = [
        "bwrap",
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--cap-drop",
        "ALL",
        "--clearenv",
        "--setenv",
        "PATH",
        "/usr/bin:/bin",
        "--setenv",
        "HOME",
        "/tmp",
        "--tmpfs",
        "/tmp",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
    ]
    for root in ("/usr", "/bin", "/lib", "/lib64"):
        if Path(root).exists():
            argv.extend(["--ro-bind", root, root])
    return argv


def smoke(snapshot: Path, command: str, scratch: Path, timeout: int) -> tuple[int, str]:
    """Keep only the assigned policy and private scratch writable during executor commands."""
    shell = ["/bin/bash", "--noprofile", "--norc", "-c", command]
    if os.getenv("JTR_ISOLATION") == "landlock":
        link = snapshot / "results"
        link.symlink_to(scratch.resolve(), target_is_directory=True)
        try:
            return confined(
                "shell", snapshot, scratch, shell, timeout
            )
        finally:
            link.unlink()
    argv = sandbox() + ["--bind", str(snapshot), "/work"]
    for f in snapshot.rglob("*"):
        if f.is_file() and str(f.relative_to(snapshot)) != POLICY:
            argv.extend(["--ro-bind", str(f), "/work/" + str(f.relative_to(snapshot))])
    argv += [
        "--bind",
        str(scratch),
        "/work/results",
        "--chdir",
        "/work",
        "--",
        *shell,
    ]
    return run(argv, timeout, snapshot)


def read_policy(snapshot: Path) -> bytes:
    """Only copy back a bounded regular file after all sandbox processes have exited."""
    target = snapshot / POLICY
    if (
        target.resolve() != target
        or not target.is_file()
        or target.stat().st_size > 65536
    ):
        raise ValueError("Invalid policy output")
    return target.read_bytes()


def confined(role, snapshot, extra, command, timeout, *, pass_fds=()):
    """Launch the trusted NUS wrapper with private temporary storage."""
    with tempfile.TemporaryDirectory() as private:
        return run(
            [
                "/usr/bin/python3",
                "-B",
                str(Path(__file__).with_name("confine.py").resolve()),
                role,
                str(snapshot.resolve()),
                private,
                str(extra.resolve()),
                *command,
            ],
            timeout,
            snapshot,
            pass_fds=pass_fds,
        )


def evaluate(script: Path, snapshot: Path, budget: float, *, timing_fd=None) -> tuple[int, str]:
    """Hide the service, other split, task Git state and ledger from judge subprocesses."""
    if os.getenv("JTR_ISOLATION") == "landlock":
        capture = []
        if timing_fd is not None:
            wrapper = Path(__file__).with_name("capture_timings.py").read_text()
            capture = ["-c", wrapper, str(timing_fd)]
        return confined(
            "judge",
            snapshot,
            script.parent,
            [
                "/usr/bin/python3",
                *capture,
                str(script.resolve()),
                "--repo",
                str(snapshot.resolve()),
            ],
            budget,
            pass_fds=() if timing_fd is None else (timing_fd,),
        )
    argv = sandbox() + [
        "--ro-bind",
        str(script.parent),
        "/judge",
        "--ro-bind",
        str(snapshot),
        "/candidate",
        "--chdir",
        "/tmp",
        "--",
        "/usr/bin/python3",
        "/judge/eval_jtr.py",
        "--repo",
        "/candidate",
    ]
    return run(argv, budget, snapshot)


class Judge:
    """Keep admission, budget accounting, immutable snapshots and scores together."""

    def __init__(self, root: Path, job: str, seed: str = BASE):
        self.repeat = os.getenv("JTR_PROTOCOL") == "dev20-repeat"
        self.roles = {
            (role, "dev_repeat" if self.repeat and split == "test" else split)
            for role, split in ROLES
        }
        self.scripts = {
            "dev": root / "judge_staging/eval_jtr.py",
            "test": root / "judge_holdout/eval_jtr.py",
        }
        if self.repeat:
            self.scripts = {
                "dev": self.scripts["dev"],
                "dev_repeat": self.scripts["dev"],
            }
        elif (
            not all(p.is_file() for p in self.scripts.values())
            or self.scripts["dev"].read_bytes() == self.scripts["test"].read_bytes()
        ):
            raise RuntimeError("Separate development and held-out judges required")
        self.sums = {
            k: hashlib.sha256(p.read_bytes()).hexdigest()
            for k, p in self.scripts.items()
        }
        repo = root / "task_repo"
        files = subprocess.check_output(
            ["git", "-C", repo, "ls-tree", "-r", "--name-only", seed], text=True
        ).splitlines()
        self.base = {
            name: subprocess.check_output(["git", "-C", repo, "show", f"{seed}:{name}"])
            for name in files
        }
        self.seed = self.base[POLICY]
        self.scratch = root / "logs" / f"scratch_{job}"
        self.scratch.mkdir(mode=0o700)
        self.calls = 0
        self.seconds = 0.0
        self.seen: set[str] = set()
        self.ledger = root / "logs" / f"judge_{job}.jsonl"
        self.ledger.touch(exist_ok=False)
        self.patches = self.ledger.with_suffix(".patches")
        self.patches.mkdir()

        self.capture = (self.repeat and self.sums["dev"] == TIMED_DEV
                        and os.getenv("JTR_ISOLATION") == "landlock")
        if self.capture:
            self.timings = self.ledger.with_suffix(".timings")
            self.timings.mkdir(mode=0o700)

    def measure(self, script, snapshot, budget, split, sha):
        if not self.capture:
            return evaluate(script, snapshot, budget)
        # Anonymous FD, never a writable path into logs. No retries on telemetry errors.
        with tempfile.TemporaryFile() as stream:
            status, output = evaluate(script, snapshot, budget, timing_fd=stream.fileno())
            if status == 200:
                try:
                    stream.seek(0)
                    phases = json.loads(stream.read(1024 * 1024))
                    result = json.loads(output.strip().splitlines()[-1])
                    if len(phases.get("timing", {})) != result["measured"]:
                        raise ValueError("Incomplete timing capture")
                    row = dict(call=self.calls, policy_sha256=sha, evaluator=self.sums[split],
                               split=split, score=result["score"], phases=phases)
                    with (self.timings / f"{self.calls}.json").open("x") as out:
                        json.dump(row, out, allow_nan=False)
                except (OSError, ValueError, KeyError, AttributeError, IndexError, TypeError) as exc:
                    print(f"Timing capture failed for call {self.calls}: {type(exc).__name__}",
                          file=sys.stderr, flush=True)
            return status, output

    def record(self, event: str, **values: object) -> None:
        """Persist events before replying."""
        target = (
            self.ledger
            if "call" in values
            else self.ledger.with_suffix(".actions.jsonl")
        )
        with target.open("a") as out:
            print(json.dumps(dict(event=event, at=time.time(), **values)), file=out)

    def handle(self, req: dict) -> dict:
        """Accept one request from the trusted runtime over its private socket."""
        policy = req.pop("policy").encode()
        command = req.pop("command")
        role, split, rid = req["role"], req["split"], req["request_id"]
        sha = hashlib.sha256(policy).hexdigest()
        if (
            rid in self.seen
            or (role, split) not in self.roles
            or len(policy) > 65536
            or sha != req["policy_sha256"]
            or (role == "baseline" and policy != self.seed)
            or (role == "smoke") != bool(command)
        ):
            raise ValueError("Invalid request binding")
        self.seen.add(rid)
        response = dict(request_id=rid, policy_sha256=sha)
        # Leave one complete evaluation for Algorithm 2's final incumbent test.
        final = role == "final"
        remaining = 48000 - self.seconds - (0 if final else 900)
        if role != "smoke" and (
            self.calls >= (250 if final else 249) or remaining <= 0
        ):
            self.record("rejected_budget", **req)
            return dict(response, status=429, output="Judge budget exhausted")
        budget = min(900, remaining)
        if role != "smoke":
            self.calls += 1
            response["call"] = self.calls
            self.record(
                "admit",
                **req,
                call=self.calls,
                timeout=budget,
                evaluator=self.sums[split],
            )
        start = time.monotonic()
        try:
            with tempfile.TemporaryDirectory(prefix="immutable-") as tmp:
                snapshot = Path(tmp).resolve()
                for name, data in self.base.items():
                    dest = snapshot / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(policy if name == POLICY else data)
                if role == "smoke":
                    key = hashlib.sha256(
                        json.dumps(
                            [req["node_id"], req["attempt"], req["branch"]]
                        ).encode()
                    ).hexdigest()
                    scratch = self.scratch / key
                    scratch.mkdir(mode=0o700, exist_ok=True)
                    status, output = smoke(
                        snapshot,
                        command,
                        scratch,
                        min(900, max(1, req["timeout_seconds"])),
                    )
                    updated = read_policy(snapshot) if status == 200 else policy
                    text = updated.decode()
                    after = hashlib.sha256(updated).hexdigest()
                    (self.patches / f"{after}.py").write_bytes(updated)
                    self.record(
                        "smoke",
                        **req,
                        status=status,
                        command=command,
                        output=output,
                        after=after,
                    )
                    return dict(
                        response,
                        status=status,
                        output=output,
                        updated=text,
                        after=after,
                    )
                (self.patches / f"{sha}.py").write_bytes(policy)
                self.record("snapshot", call=self.calls, policy_sha256=sha)
                script = self.scripts[split]
                if hashlib.sha256(script.read_bytes()).hexdigest() != self.sums[split]:
                    raise RuntimeError("Judge changed")
                status, output = self.measure(script, snapshot, budget, split, sha)
                if status == 200:
                    payload = json.loads(output.strip().splitlines()[-1])
                    if self.repeat and payload.get("total") != 20:
                        raise ValueError("Expected 20 development queries")
                    score = payload["score"]
                    if type(score) not in (float, int) or not math.isfinite(score):
                        raise ValueError("Missing finite judge score")
                    response["score"] = score
        except (
            OSError,
            RuntimeError,
            ValueError,
            KeyError,
            IndexError,
            TypeError,
        ) as exc:
            status, output = 500, f"Judge failure: {exc}"
            if role == "smoke":
                self.record(
                    "smoke", **req, status=status, command=command, output=output
                )
                return dict(response, status=status, output=output)
        seconds = time.monotonic() - start
        self.seconds += seconds
        self.record(
            "result",
            call=self.calls,
            status=status,
            output=output,
            score=response.get("score"),
            seconds=seconds,
            cumulative_seconds=self.seconds,
        )
        return dict(response, status=status, output=output)


class Handler(socketserver.StreamRequestHandler):
    """The socket directory is private to the trusted launcher and never mounted in tools."""

    def handle(self) -> None:
        """Refuse oversized, malformed or duplicate envelopes."""
        self.request.settimeout(10)
        try:
            envelope = self.rfile.readline(600000)
            if not envelope:
                # An executor can expire during connect, before sending any bytes.
                print("Judge connection closed before request", flush=True)
                return
            data = json.loads(envelope)
            result = self.server.judge.handle(data)
        except (TypeError, ValueError, KeyError, AttributeError):
            self.server.judge.record("rejected_policy", reason="invalid envelope")
            result = {"status": 403}
        self.wfile.write(json.dumps(result).encode() + b"\n")


if __name__ == "__main__":
    if os.getenv("JTR_PIN_JUDGE", "0") != "0":
        from cpu_placement import pin_process
        pin_process(judge=True)
    os.umask(0o077)
    address = Path(os.environ["ARBOR_JTR_SOCKET"])
    if (
        address.parent.stat().st_mode & 0o077
        or address.parent.stat().st_uid != os.getuid()
    ):
        raise RuntimeError("Private run directory required")
    judge = Judge(Path(os.environ["JTR_ROOT"]), os.environ["SLURM_JOB_ID"])
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / POLICY).parent.mkdir(parents=True)
        (Path(tmp) / POLICY).write_bytes(judge.seed)
        if smoke(Path(tmp).resolve(), "true", judge.scratch, 10)[0] != 200:
            raise RuntimeError("Executor sandbox unavailable")
    with socketserver.UnixStreamServer(str(address), Handler) as server:
        server.judge = judge
        server.serve_forever()
