"""Optional Linux CPU placement for a single-node guarded JTR allocation."""

import os
import socket
import sys
from pathlib import Path


def split_cpus(topology: dict[int, tuple[int, int]]) -> tuple[int, set[int]]:
    """Pick one hardware thread and keep its entire physical core free of model work."""
    judge = max(topology, key=lambda cpu: (topology[cpu][1], -cpu))
    others = {cpu for cpu, core in topology.items() if core != topology[judge]}
    if not others:
        raise RuntimeError("Pinned scoring requires at least two physical cores")
    return judge, others


def pin_process(*, judge: bool) -> None:
    """Split the inherited Slurm CPU mask before launching any child processes."""
    mode = os.environ.get("JTR_PIN_JUDGE", "0")
    if mode == "0":
        return
    if mode != "1":
        raise ValueError("Expected JTR_PIN_JUDGE=0 or 1")
    topology = {}
    for cpu in os.sched_getaffinity(0):
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        socket_id = int((path / "physical_package_id").read_text())
        core_id = int((path / "core_id").read_text())
        if min(socket_id, core_id) < 0:
            raise RuntimeError("Unknown CPU topology")
        topology[cpu] = (socket_id, core_id)
    selected, others = split_cpus(topology)
    mask = {selected} if judge else others
    os.sched_setaffinity(0, mask)
    if os.sched_getaffinity(0) != mask:
        raise RuntimeError("Failed to apply JTR CPU affinity")
    print(f"JTR host={socket.gethostname()} judge_cpu={selected} "
          f"allocated={sorted(topology)} active={sorted(mask)}", file=sys.stderr, flush=True)
