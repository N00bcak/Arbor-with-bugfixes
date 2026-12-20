"""Stdio MCP server for the claude-native provider: it captures tool calls and blocks.

It advertises Arbor's tool schemas. On ``tools/call`` it records the call in a
ledger and blocks until the provider supplies Arbor's real result, which it then
returns as the genuine MCP tool result, so the Claude Code session holds an
authentic tool exchange while Arbor runs the tool. (A placeholder answer would
sit in the session for the model to see; a result sent later as user text is
refused by the model as not being a real tool result.)

The rendezvous is a set of files beside the ledger:

* ``<ledger>``                one captured call per line
* ``<ledger>.claim.<i>``      a reserved call id
* ``<ledger>.result.<i>``     the real result, published atomically by the provider
* ``<ledger>.result.<i>.taken``  written when a result is taken

``claude --resume`` starts a second server on the same rendezvous, so call ids
are reserved with an exclusive create rather than counted in memory; a counter
let two processes number their calls from zero and one answer its own call with
the other's result. A taken result is marked rather than deleted at once, so a
crash cannot lose a result the model never received.

Usage: python -m arbor.core.llm.claude_cli_trampoline <tools.json> <ledger> <owner pid>
"""

from __future__ import annotations

import atexit
import json
import os
import sys
import time
from typing import Any

PROTOCOL_VERSION = "2024-11-05"
POLL_SECONDS = 0.05


def reserve(ledger: str) -> int:
    """Reserve the next call id no other server on this rendezvous can hold."""
    index = 0
    if os.path.exists(ledger):
        with open(ledger) as handle:
            index = sum(1 for line in handle if line.strip())
    while True:
        try:
            os.close(os.open(f"{ledger}.claim.{index}", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            return index
        except FileExistsError:
            index += 1


def take(ledger: str, index: int, parent: int | None = None, owner: int | None = None) -> dict[str, Any] | None:
    """Block until the provider answers call ``index``; take that answer exactly once.

    Returns None if the result was already taken, which must never be replayed:
    it answers a question the model did not ask. Exits when the CLI (``parent``)
    or the Arbor process (``owner``) dies, since no answer could then arrive or
    reach a model; a stdin EOF is invisible from inside this wait.
    """
    result = f"{ledger}.result.{index}"
    try:
        os.close(os.open(f"{result}.taken", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        return None
    while not os.path.exists(result):
        if (parent is not None and os.getppid() != parent) or (owner is not None and not _alive(owner)):
            sys.exit(0)
        time.sleep(POLL_SECONDS)
    with open(result) as handle:
        return json.load(handle)


def collect(delivered: list[str]) -> None:
    """Remove result files this server already handed to the model."""
    for path in delivered:
        try:
            os.unlink(path)
        except OSError:
            pass
    delivered.clear()


def serve(tools: list[dict[str, Any]], ledger: str, owner: int | None = None) -> None:
    delivered: list[str] = []
    atexit.register(collect, delivered)
    parent = os.getppid()  # the CLI, certainly alive now; a later change means it died

    for line in sys.stdin:
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        request_id = message.get("id")
        if request_id is None:  # notifications get no reply
            continue
        method = message.get("method")

        if method == "initialize":
            _reply(request_id, {"protocolVersion": PROTOCOL_VERSION, "capabilities": {"tools": {}},
                                "serverInfo": {"name": "arbor", "version": "1.0.0"}})
        elif method == "tools/list":
            _reply(request_id, {"tools": tools})
        elif method == "tools/call":
            # Everything delivered before this call has reached the model.
            collect(delivered)
            params = message.get("params", {})
            index = reserve(ledger)
            with open(ledger, "a") as handle:
                handle.write(json.dumps({"index": index, "name": params.get("name"),
                                         "arguments": params.get("arguments", {})}) + "\n")
            supplied = take(ledger, index, parent, owner)
            if supplied is None:
                _reply(request_id, {"isError": True, "content": [{"type": "text", "text": (
                    f"call {index} was already answered by another process; its result is not replayed here.")}]})
                continue
            delivered.append(f"{ledger}.result.{index}")
            _reply(request_id, {"isError": bool(supplied.get("is_error")),
                                "content": [{"type": "text", "text": supplied.get("content", "")}]})
        else:
            _reply(request_id, {})


def _reply(request_id: Any, result: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": request_id, "result": result}) + "\n")
    sys.stdout.flush()


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


if __name__ == "__main__":
    with open(sys.argv[1]) as handle:
        serve(json.load(handle), sys.argv[2], int(sys.argv[3]))
