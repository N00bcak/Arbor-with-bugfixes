import os

import pytest

from cpu_placement import pin_process, split_cpus


def test_cpu_split_excludes_siblings_and_respects_packages():
    assert split_cpus({4: (0, 4), 5: (0, 5), 17: (0, 5), 11: (1, 5)}) == (5, {4, 11})
    with pytest.raises(RuntimeError, match="two physical cores"):
        split_cpus({5: (0, 5), 17: (0, 5)})


def test_cpu_mode(monkeypatch):
    monkeypatch.delenv("JTR_PIN_JUDGE", raising=False)
    pin_process(judge=True)
    monkeypatch.setenv("JTR_PIN_JUDGE", "yes")
    with pytest.raises(ValueError):
        pin_process(judge=False)


def test_cpu_mask_failure(monkeypatch):
    monkeypatch.setenv("JTR_PIN_JUDGE", "1")
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {1, 2}, raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", lambda pid, mask: None, raising=False)
    monkeypatch.setattr("cpu_placement.Path.read_text", lambda path: path.parts[-3][-1])
    with pytest.raises(RuntimeError, match="affinity"):
        pin_process(judge=True)
