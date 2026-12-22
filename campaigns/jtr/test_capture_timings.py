"""Timing telemetry must never enter the public judge reply."""
import json
import os

import pytest

import eval_server as server


def fixture(tmp_path):
    judge = object.__new__(server.Judge)
    judge.calls = 7
    judge.capture = True
    judge.sums = {"dev": "fixture"}
    judge.timings = tmp_path / "private"
    judge.timings.mkdir(mode=0o700)
    return judge


def test_missing_capture_preserves_result(tmp_path, monkeypatch, capsys):
    reply = (200, '{"score":2,"measured":1}')
    monkeypatch.setattr(server, "evaluate", lambda *a, **kw: reply)
    judge = fixture(tmp_path)
    assert judge.measure(None, None, 5, "dev", "abc") == reply
    assert "Timing capture failed for call 7" in capsys.readouterr().err
    assert not list(judge.timings.iterdir())


@pytest.mark.skipif(os.getenv("JTR_ISOLATION") != "landlock", reason="Linux Landlock only")
def test_private_timings(tmp_path):
    snapshot = tmp_path / "repo"
    snapshot.mkdir()
    stage = tmp_path / "stage"
    stage.mkdir()
    script = stage / "eval_jtr.py"
    script.write_text("""
import json, sys
from pathlib import Path
def run_engine(*args):
    return {"queries":{"dev/secret":{"durations_us":{"BinaryA":[123]}}}}
def main():
    assert sys.argv[1] == "--repo" and Path(sys.argv[2]).is_dir()
    for name in ("correctness","timing"):
        run_engine(Path(name), None, 1, set(), ())
    print(json.dumps({"score":2,"measured":1}))
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
""")
    judge = fixture(tmp_path)
    plain = server.evaluate(script, snapshot, 10)
    assert plain[0] == 200
    assert judge.measure(script, snapshot, 10, "dev", "abc") == plain
    assert "secret" not in plain[1]
    row = json.loads((judge.timings / "7.json").read_text())
    assert row["call"] == 7 and row["policy_sha256"] == "abc"
    assert row["phases"]["timing"]["dev/secret"]["durations_us"]["BinaryA"] == [123]
