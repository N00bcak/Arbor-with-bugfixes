"""Run before model access on a Linux compute node. Uses no benchmark data."""

from pathlib import Path
import tempfile

from eval_server import POLICY, evaluate, read_policy, smoke


def check() -> None:
    """Prove an executor can edit and test while host resources remain out of scope."""
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        work, scratch = root / "work", root / "scratch"
        scratch.mkdir()
        (work / POLICY).parent.mkdir(parents=True)
        (work / POLICY).write_text("value = 1\n")
        (work / "README.md").write_text("protected")
        command = f"""set -eu
test ! -e .git
test ! -e '{root}/scratch'
test ! -e /judge
test -z "${{ARBOR_JTR_SOCKET:-}}"
if echo changed >README.md 2>/dev/null; then exit 21; fi
echo "value = 2" > {POLICY}
python3 -c 'import runpy; assert runpy.run_path("{POLICY}")["value"] == 2'
echo sentinel >results/test
"""
        status, out = smoke(work, command, scratch, 15)
        if status != 200 or read_policy(work) != b"value = 2\n":
            raise RuntimeError(
                f"Executor write or confinement check failed: {status} {out}"
            )
        status, out = smoke(work, "test -f results/test", scratch, 15)
        if status != 200:
            raise RuntimeError(f"Attempt scratch did not persist: {out}")
        other = root / "other"
        other.mkdir()
        status, out = smoke(work, "test ! -e results/test", other, 15)
        if status != 200 or (work / "README.md").read_text() != "protected":
            raise RuntimeError(f"Isolation failure: {out}")
        judge = root / "test"
        judge.mkdir()
        script = judge / "eval_jtr.py"
        script.write_text(
            "import pathlib,sys\nassert not pathlib.Path('/work').exists()\n"
            f"assert (pathlib.Path(sys.argv[2]) / {POLICY!r}).read_text() == 'value = 2\\n'\n"
            "print('verified')\n"
        )
        status, out = evaluate(script, work, 15)
        if status != 200 or out.strip() != "verified":
            raise RuntimeError(f"Judge snapshot failed: {out}")


if __name__ == "__main__":
    check()
    print("Isolation check passed")
