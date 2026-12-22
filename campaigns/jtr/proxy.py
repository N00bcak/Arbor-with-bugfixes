#!/usr/bin/env python3
"""Arbor campaign loopback proxy with bounded retries for HTTP 429 and 503."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import math
import os
import signal
import random
import ssl
import sys
import time
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Awaitable, Callable
from urllib.parse import urlsplit


HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}
MAX_HEADER_BYTES = 64 * 1024
INITIAL_BACKOFF_SECONDS = 1.0
MAX_BACKOFF_SECONDS = 30.0


class ClientGone(Exception):
    """The local client closed its connection."""


class ProtocolError(Exception):
    """An HTTP peer sent malformed data."""


@dataclass
class Request:
    method: str
    target: str
    version: str
    headers: list[tuple[str, str]]
    body: bytes

    def header(self, name: str) -> str | None:
        wanted = name.lower()
        for key, value in self.headers:
            if key.lower() == wanted:
                return value
        return None


@dataclass
class ResponseHead:
    version: str
    status: int
    reason: str
    headers: list[tuple[str, str]]
    body_length: int | None
    chunked: bool

    def header(self, name: str) -> str | None:
        wanted = name.lower()
        for key, value in self.headers:
            if key.lower() == wanted:
                return value
        return None


TERMINAL_SSE_MARKERS = (
    b"response.completed",
    b"response.failed",
    b"response.incomplete",
    b"data: [DONE]",
)


@dataclass
class RequestState:
    request_id: str
    client_request_id: str | None
    path: str
    started: float = field(default_factory=time.monotonic)
    retry_count: int = 0
    held_seconds: float = 0.0
    retry_seconds: float = 0.0
    connect_seconds: float | None = None
    header_seconds: float | None = None
    upstream_statuses: list[int] = field(default_factory=list)
    outcome: str = "in_progress"
    client_cancelled: bool = False
    response_committed: bool = False
    # True once a terminal SSE event (response.completed/failed/incomplete or [DONE])
    # has been relayed; a client closing after that is a completed exchange.
    terminal_event_seen: bool = False
    scan_tail: bytes = field(default=b"", repr=False, compare=False)
    hold_started: float | None = field(default=None, repr=False, compare=False)

    def note_relayed(self, chunk: bytes) -> None:
        window = self.scan_tail + chunk
        if any(marker in window for marker in TERMINAL_SSE_MARKERS):
            self.terminal_event_seen = True
        self.scan_tail = window[-64:]

    def begin_hold(self) -> None:
        if self.hold_started is None:
            self.hold_started = time.monotonic()

    def end_hold(self) -> None:
        if self.hold_started is not None:
            self.held_seconds += max(0.0, time.monotonic() - self.hold_started)
            self.hold_started = None

    def as_json(self, finished: float | None = None) -> dict[str, object]:
        self.end_hold()
        end = time.monotonic() if finished is None else finished
        return {
            "event": "finished",
            "request_id": self.request_id,
            "client_request_id": self.client_request_id,
            "path": self.path,
            "elapsed_seconds": end - self.started,
            "retry_seconds": self.retry_seconds,
            "connect_seconds": self.connect_seconds,
            "header_seconds": self.header_seconds,
            "held_seconds": round(self.held_seconds, 6),
            "retry_count": self.retry_count,
            "upstream_statuses": self.upstream_statuses,
            "final_outcome": self.outcome,
            "client_cancelled": self.client_cancelled,
            "terminal_event_seen": self.terminal_event_seen,
        }


class JsonlLogger:
    def __init__(self, path: str | None) -> None:
        self.path = Path(path) if path else None

    def log(self, event: dict[str, object]) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            serialized = json.dumps(event, separators=(",", ":"), sort_keys=True) + "\n"
            with self.path.open("a", encoding="utf-8") as output:
                output.write(serialized)
                output.flush()
        except OSError as exc:
            # Request service must survive an audit-path failure. The message
            # deliberately excludes the path and all request content.
            print(f"proxy log write failed: {type(exc).__name__}", file=sys.stderr, flush=True)


class GlobalBackoffGate:
    """A process-wide pause which makes no request send while a 429 backoff runs."""

    def __init__(
        self,
        *,
        initial_seconds: float = INITIAL_BACKOFF_SECONDS,
        max_seconds: float = MAX_BACKOFF_SECONDS,
        random_value: Callable[[], float] = random.random,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.initial_seconds = initial_seconds
        self.max_seconds = max_seconds
        self.random_value = random_value
        self.clock = clock
        self.blocked_until = 0.0
        self.failure_streak = 0
        self._changed = asyncio.Event()

    def duration(self, retry_after_seconds: float | None) -> float:
        exponent = min(self.failure_streak, 30)
        exponential = min(self.max_seconds, self.initial_seconds * (2 ** exponent))
        jitter = exponential * (0.5 + 0.5 * self.random_value())
        if retry_after_seconds is not None:
            return max(jitter, retry_after_seconds)
        return min(self.max_seconds, jitter)

    def block(self, retry_after_seconds: float | None = None) -> float:
        duration = self.duration(retry_after_seconds)
        proposed_until = self.clock() + duration
        if proposed_until > self.blocked_until:
            self.blocked_until = proposed_until
            self._changed.set()
            self._changed = asyncio.Event()
        self.failure_streak += 1
        return max(0.0, self.blocked_until - self.clock())

    async def wait(self) -> None:
        while True:
            changed = self._changed
            remaining = self.blocked_until - self.clock()
            if remaining <= 0:
                return
            try:
                await asyncio.wait_for(changed.wait(), timeout=remaining)
            except TimeoutError:
                pass

    def note_success(self) -> None:
        if self.clock() >= self.blocked_until:
            self.failure_streak = 0


async def read_line(reader: asyncio.StreamReader, limit: int = MAX_HEADER_BYTES) -> bytes:
    try:
        line = await reader.readline()
    except (ConnectionError, asyncio.IncompleteReadError, ValueError) as exc:
        raise ProtocolError("connection closed while reading a line") from exc
    if not line:
        raise ProtocolError("connection closed while reading a line")
    if len(line) > limit:
        raise ProtocolError("HTTP line is too long")
    if not line.endswith(b"\n"):
        raise ProtocolError("unterminated HTTP line")
    return line.rstrip(b"\r\n")


async def read_headers(reader: asyncio.StreamReader) -> list[tuple[str, str]]:
    headers: list[tuple[str, str]] = []
    total = 0
    while True:
        line = await read_line(reader)
        total += len(line) + 2
        if total > MAX_HEADER_BYTES:
            raise ProtocolError("HTTP headers are too large")
        if not line:
            return headers
        try:
            decoded = line.decode("latin-1")
            name, value = decoded.split(":", 1)
        except (UnicodeDecodeError, ValueError) as exc:
            raise ProtocolError("malformed HTTP header") from exc
        if not name or any(character.isspace() for character in name):
            raise ProtocolError("malformed HTTP header name")
        headers.append((name, value.strip(" \t")))


def parse_request_head(line: bytes, headers: list[tuple[str, str]]) -> Request:
    try:
        method, target, version = line.decode("ascii").split(" ", 2)
    except (UnicodeDecodeError, ValueError) as exc:
        raise ProtocolError("malformed request line") from exc
    if not method or not target or version not in ("HTTP/1.0", "HTTP/1.1"):
        raise ProtocolError("unsupported request line")
    parsed = urlsplit(target)
    if parsed.scheme or parsed.netloc or not parsed.path.startswith("/"):
        raise ProtocolError("request target must be an origin-form path")
    return Request(method, target, version, headers, b"")


def parse_response_head(line: bytes, headers: list[tuple[str, str]]) -> ResponseHead:
    try:
        version, status_text, reason = line.decode("latin-1").split(" ", 2)
        status = int(status_text)
    except (UnicodeDecodeError, ValueError) as exc:
        raise ProtocolError("malformed status line") from exc
    if version not in ("HTTP/1.0", "HTTP/1.1") or not 100 <= status <= 999:
        raise ProtocolError("unsupported status line")

    def joined(name: str) -> str | None:
        values = [value for key, value in headers if key.lower() == name]
        return ", ".join(values) if values else None

    transfer_encoding = joined("transfer-encoding")
    content_lengths = [value for key, value in headers if key.lower() == "content-length"]
    if len(set(content_lengths)) > 1:
        raise ProtocolError("conflicting content lengths")
    body_length: int | None = None
    if content_lengths:
        try:
            body_length = int(content_lengths[0])
        except ValueError as exc:
            raise ProtocolError("invalid content length") from exc
        if body_length < 0:
            raise ProtocolError("invalid content length")
    chunked = transfer_encoding is not None and transfer_encoding.lower().endswith("chunked")
    if status in (204, 304) or 100 <= status < 200:
        body_length = 0
        chunked = False
    return ResponseHead(version, status, reason, headers, body_length, chunked)


def request_has_body(request: Request) -> bool:
    transfer = request.header("transfer-encoding")
    return request.header("content-length") not in (None, "0") or bool(transfer)


async def read_request_body(reader: asyncio.StreamReader, request: Request) -> bytes:
    transfer = request.header("transfer-encoding")
    length_header = request.header("content-length")
    if transfer:
        if any(value.strip().lower() != "chunked" for value in transfer.split(",")):
            raise ProtocolError("unsupported transfer encoding")
        pieces: list[bytes] = []
        while True:
            size_line = await read_line(reader)
            try:
                size = int(size_line.split(b";", 1)[0], 16)
            except ValueError as exc:
                raise ProtocolError("invalid chunk size") from exc
            if size < 0:
                raise ProtocolError("invalid chunk size")
            if size == 0:
                while await read_line(reader):
                    pass
                return b"".join(pieces)
            try:
                chunk = await reader.readexactly(size)
                terminator = await reader.readexactly(2)
            except asyncio.IncompleteReadError as exc:
                raise ProtocolError("request chunk ended early") from exc
            if terminator != b"\r\n":
                raise ProtocolError("malformed request chunk")
            pieces.append(chunk)
    if length_header is None:
        return b""
    try:
        length = int(length_header)
    except ValueError as exc:
        raise ProtocolError("invalid content length") from exc
    if length < 0:
        raise ProtocolError("invalid content length")
    try:
        return await reader.readexactly(length)
    except asyncio.IncompleteReadError as exc:
        raise ProtocolError("request body ended early") from exc


def upstream_headers(request: Request, host: str) -> list[tuple[str, str]]:
    headers = [
        (key, value)
        for key, value in request.headers
        if key.lower() not in HOP_BY_HOP_HEADERS
        and key.lower() not in {"host", "content-length"}
    ]
    headers.append(("Host", host))
    if request_has_body(request):
        headers.append(("Content-Length", str(len(request.body))))
    headers.append(("Connection", "close"))
    return headers


def serialize_request(request: Request, upstream: UpstreamTarget) -> bytes:
    headers = upstream_headers(request, upstream.host_header)
    if any("\r" in key or "\n" in key or "\r" in value or "\n" in value for key, value in headers):
        raise ProtocolError("header value contains a line break")
    lines = [f"{request.method} {upstream.request_path(request.target)} {request.version}"]
    lines.extend(f"{key}: {value}" for key, value in headers)
    return ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + request.body


@dataclass(frozen=True)
class UpstreamTarget:
    """Configured SoCLaaS origin and connection properties."""

    host: str
    port: int
    base_path: str
    host_header: str
    tls_context: ssl.SSLContext | None

    @classmethod
    def from_url(cls, url: str) -> "UpstreamTarget":
        parsed = urlsplit(url)
        loopback = parsed.hostname in {"127.0.0.1", "localhost", "::1"}
        # Plain http is allowed only to a loopback upstream (the rehearsal fault injector).
        if not parsed.hostname or not (
            parsed.scheme == "https" or (parsed.scheme == "http" and loopback)
        ):
            raise ValueError("DMT_UPSTREAM_BASE_URL must be an https URL (or http on loopback)")
        if parsed.query or parsed.fragment:
            raise ValueError("DMT_UPSTREAM_BASE_URL may not have a query or fragment")
        base_path = parsed.path.rstrip("/")
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        context = ssl.create_default_context() if parsed.scheme == "https" else None
        host_header = parsed.hostname
        if ":" in host_header and not host_header.startswith("["):
            host_header = f"[{host_header}]"
        if parsed.port is not None:
            host_header = f"{host_header}:{port}"
        return cls(
            host=parsed.hostname,
            port=port,
            base_path=base_path,
            host_header=host_header,
            tls_context=context,
        )

    def request_path(self, target: str) -> str:
        parsed = urlsplit(target)
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        if self.base_path and (path == self.base_path or path.startswith(self.base_path + "/")):
            return path
        return self.base_path + path


class PerRequestBackoff:
    """Local jittered backoff for a held 503."""

    def __init__(
        self,
        *,
        initial_seconds: float = INITIAL_BACKOFF_SECONDS,
        max_seconds: float = MAX_BACKOFF_SECONDS,
        random_value: Callable[[], float] = random.random,
    ) -> None:
        self.initial_seconds = initial_seconds
        self.max_seconds = max_seconds
        self.random_value = random_value

    def duration(self, attempt: int) -> float:
        exponent = min(max(0, attempt - 1), 30)
        exponential = min(self.max_seconds, self.initial_seconds * (2 ** exponent))
        return min(self.max_seconds, exponential * (0.5 + 0.5 * self.random_value()))



class EndpointProxy:
    def __init__(
        self,
        *,
        upstream: str,
        model: str = "x-test-2",
        effort: str | None = None,
        max_concurrent: int = 8,
        log_path: str | None = None,
        gate: GlobalBackoffGate | None = None,
        connection_factory: Callable[..., Awaitable[tuple[asyncio.StreamReader, asyncio.StreamWriter]]]
        | None = None,
    ) -> None:
        if max_concurrent < 1:
            raise ValueError("DMT_PROXY_MAX_CONCURRENT must be at least 1")
        if model not in ("x-test-2", "deepseek-v4.1-flash"):
            raise ValueError("Unsupported JTR model")
        self.model, self.effort = model, effort
        self.upstream = UpstreamTarget.from_url(upstream)
        self.slots = asyncio.Semaphore(max_concurrent)
        try:
            local_initial = float(os.environ.get("DMT_PROXY_RETRY_INITIAL_SECONDS", "1"))
            local_max = float(os.environ.get("DMT_PROXY_RETRY_MAX_SECONDS", "30"))
            self.retry_budget = float(os.environ.get("DMT_PROXY_RETRY_BUDGET_SECONDS", "600"))
        except ValueError as exc:
            raise ValueError("proxy retry delays and budget must be numbers") from exc
        if not math.isfinite(self.retry_budget) or self.retry_budget <= 0:
            raise ValueError("DMT_PROXY_RETRY_BUDGET_SECONDS must be positive and finite")
        if not all(map(math.isfinite, (local_initial, local_max))) or not 0 < local_initial <= local_max:
            raise ValueError("proxy retry delays must satisfy 0 < initial <= max")
        self.gate = gate or GlobalBackoffGate(initial_seconds=local_initial, max_seconds=local_max)
        self.local_backoff = PerRequestBackoff(
            initial_seconds=local_initial,
            max_seconds=local_max,
        )
        self.logger = JsonlLogger(log_path)
        self.connection_factory = connection_factory or asyncio.open_connection
        self.active_tasks: set[asyncio.Task[None]] = set()
        self.server: asyncio.Server | None = None

    async def start(self, host: str, port: int) -> None:
        self.server = await asyncio.start_server(self.handle_client, host, port, limit=MAX_HEADER_BYTES)

    async def serve_forever(self) -> None:
        assert self.server is not None
        async with self.server:
            await self.server.serve_forever()

    async def close(self, drain_seconds: float = 0.0) -> None:
        """Stop accepting, let in-flight requests finish for drain_seconds, then cancel them.

        Cancelled requests log a final row with outcome proxy_interrupted.
        """
        if self.server is not None:
            self.server.close()
        tasks = list(self.active_tasks)
        if tasks and drain_seconds > 0:
            await asyncio.wait(tasks, timeout=drain_seconds)
        tasks = [task for task in self.active_tasks if not task.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if self.server is not None:
            await self.server.wait_closed()

    async def handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        task = asyncio.current_task()
        assert task is not None
        self.active_tasks.add(task)
        disconnected = asyncio.Event()
        watchdog: asyncio.Task[None] | None = None
        state: RequestState | None = None
        try:
            try:
                line = await read_line(reader)
                headers = await read_headers(reader)
                request = parse_request_head(line, headers)
                request.body = await read_request_body(reader, request)
            except ProtocolError:
                await self.send_error(writer, 400, "Bad Request")
                return
            watchdog = asyncio.create_task(self.watch_disconnect(reader, disconnected, task))
            await asyncio.sleep(0)
            request_id = "proxy-" + os.urandom(16).hex()
            client_request_id = (
                request.header("x-client-request-id")
                or request.header("x-request-id")
                or request.header("request-id")
            )
            path = urlsplit(request.target).path
            if path == "/__proxy/health" and request.method == "GET":
                await self.write_health(writer)
                return
            if path != "/v1" and not path.startswith("/v1/"):
                await self.send_error(writer, 404, "Not Found")
                return
            if (request.method != "POST" or request.target != "/v1/responses"
                    or request.header("Authorization") != "Bearer " + os.environ["OPENAI_API_KEY"]):
                await self.send_error(writer, 403, "Forbidden")
                return
            payload = json.loads(request.body)
            if not isinstance(payload, dict) or payload.get("model") != self.model:
                await self.send_error(writer, 400, "Unexpected model")
                return
            reasoning = payload.get("reasoning")
            if self.effort is not None and (
                not isinstance(reasoning, dict) or reasoning.get("effort") != self.effort
            ):
                await self.send_error(writer, 400, "Unexpected reasoning effort")
                return
            items = payload.get("input")
            audit = {key: payload.get(key) for key in ("model", "instructions", "tools", "reasoning")}
            audit["input"] = [item for item in items if item.get("type") != "reasoning"] if isinstance(items, list) else items
            with open(os.path.join(os.environ["ARBOR_PROVIDER_RECEIPTS"], request_id + ".json"), "x") as receipt:
                json.dump(audit, receipt)
            request.headers = [(k, v) for k, v in request.headers if k.lower() != "authorization"]
            request.headers.append(("Authorization", "Bearer " + os.environ["SOCLAAS_TKAI_API_KEY"]))
            state = RequestState(request_id, client_request_id, path)
            # A start row makes in-flight requests visible even if the proxy is killed.
            self.logger.log({
                "event": "started",
                "request_id": request_id,
                "client_request_id": client_request_id,
                "path": path,
            })
            try:
                async with asyncio.timeout(None) as outage:
                    await self.forward(request, writer, state, disconnected, outage)
            except TimeoutError:
                if outage.expired():
                    state.outcome = "retry_deadline_exhausted"
                    status, reason = 504, "Provider retry deadline exceeded"
                else:
                    state.outcome = "upstream_timeout"
                    status, reason = 502, "Bad Gateway"
                self.logger.log({**state.as_json(), "error": None})
                if not state.response_committed:
                    with contextlib.suppress(OSError, ClientGone):
                        await self.send_error(writer, status, reason)
                return
            except ClientGone:
                if state.terminal_event_seen:
                    state.client_cancelled = False
                    state.outcome = "completed"
                else:
                    state.client_cancelled = True
                    state.outcome = "client_cancelled"
            except asyncio.CancelledError:
                if state is not None:
                    if state.terminal_event_seen:
                        # The client closed after the final event: a completed exchange.
                        state.client_cancelled = False
                        state.outcome = "completed"
                    else:
                        state.client_cancelled = disconnected.is_set()
                        state.outcome = (
                            "client_cancelled" if disconnected.is_set() else "proxy_interrupted"
                        )
                    self.logger.log({**state.as_json(), "error": None})
                    if not state.client_cancelled and not state.response_committed:
                        with contextlib.suppress(OSError, ClientGone):
                            await self.send_error(writer, 502, "Bad Gateway")
                raise
            except Exception as exc:
                state.outcome = "proxy_error"
                self.logger.log({
                    **state.as_json(),
                    "error_type": type(exc).__name__,
                })
                if not state.response_committed:
                    with contextlib.suppress(OSError, ClientGone):
                        await self.send_error(writer, 502, "Bad Gateway")
                return
            if state.outcome == "in_progress":
                state.outcome = "completed"
            self.logger.log({**state.as_json(), "error": None})
        finally:
            if watchdog is not None:
                watchdog.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await watchdog
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()
            self.active_tasks.discard(task)

    async def watch_disconnect(
        self, reader: asyncio.StreamReader, disconnected: asyncio.Event, task: asyncio.Task[None]
    ) -> None:
        try:
            while True:
                data = await reader.read(1)
                if not data:
                    disconnected.set()
                    task.cancel()
                    return
        except ConnectionError:
            disconnected.set()
            task.cancel()

    async def write_health(self, writer: asyncio.StreamWriter) -> None:
        body = b'{"status":"ok"}\n'
        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode("ascii")
            + body
        )
        await writer.drain()

    async def send_error(self, writer: asyncio.StreamWriter, status: int, reason: str) -> None:
        body = (reason + "\n").encode("ascii")
        writer.write(
            f"HTTP/1.1 {status} {reason}\r\nContent-Type: text/plain\r\n"
            f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode("ascii")
            + body
        )
        await writer.drain()

    def start_retry_budget(self, outage: asyncio.Timeout) -> None:
        if outage.when() is None:
            outage.reschedule(asyncio.get_running_loop().time() + self.retry_budget)

    async def wait_for_gate(self, state: RequestState, outage: asyncio.Timeout) -> None:
        if self.gate.clock() < self.gate.blocked_until:
            self.start_retry_budget(outage)
        state.begin_hold()
        try:
            await self.gate.wait()
        finally:
            state.end_hold()

    async def forward(
        self,
        request: Request,
        client_writer: asyncio.StreamWriter,
        state: RequestState,
        disconnected: asyncio.Event,
        outage: asyncio.Timeout,
    ) -> None:
        while True:
            await self.wait_for_gate(state, outage)
            if disconnected.is_set():
                raise ClientGone()
            await self.slots.acquire()
            upstream_writer: asyncio.StreamWriter | None = None
            retry_status: int | None = None
            retry_delay = 0.0
            try:
                # A 429 can install a new deadline while this request waits for
                # a concurrency slot or opens TLS. Check again immediately before
                # writing the request bytes.
                await self.wait_for_gate(state, outage)
                if disconnected.is_set():
                    raise ClientGone()
                connected_at = time.monotonic()
                state.connect_seconds = state.header_seconds = None
                upstream_reader, upstream_writer = await self.connection_factory(
                    self.upstream.host,
                    self.upstream.port,
                    ssl=self.upstream.tls_context,
                    server_hostname=self.upstream.host if self.upstream.tls_context else None,
                    limit=MAX_HEADER_BYTES,
                )
                state.connect_seconds = time.monotonic() - connected_at
                await self.wait_for_gate(state, outage)
                if disconnected.is_set():
                    raise ClientGone()
                sent = time.monotonic()
                state.retry_seconds = (sent - state.started - state.connect_seconds
                                       if state.retry_count else state.held_seconds)
                upstream_writer.write(serialize_request(request, self.upstream))
                await upstream_writer.drain()
                while True:
                    line = await read_line(upstream_reader)
                    headers = await read_headers(upstream_reader)
                    response = parse_response_head(line, headers)
                    state.upstream_statuses.append(response.status)
                    if 100 <= response.status < 200 and response.status != 101:
                        continue
                    state.header_seconds = time.monotonic() - sent
                    if response.status in (429, 503):
                        self.start_retry_budget(outage)
                        retry_status = response.status
                        retry_after = parse_retry_after(response.header("retry-after"))
                        if retry_status == 429:
                            retry_delay = self.gate.block(retry_after)
                        else:
                            retry_delay = max(self.local_backoff.duration(state.retry_count + 1),
                                              retry_after or 0.0)
                    else:
                        self.gate.note_success()
                        outage.reschedule(None)
                        state.response_committed = True
                        await relay_response(
                            upstream_reader,
                            client_writer,
                            disconnect_event=disconnected,
                            response=response,
                            request=request,
                            state=state,
                        )
                        state.outcome = "forwarded"
                        return

                    # The error headers suffice. Never wait for an error body.
                    state.retry_count += 1
                    self.logger.log({"event": "retry_held", "request_id": state.request_id,
                                     "status": retry_status, "delay_seconds": round(retry_delay, 6),
                                     "retry_count": state.retry_count})
                    break
            except ClientGone:
                state.client_cancelled = True
                state.outcome = "client_cancelled"
                raise
            except (OSError, ProtocolError, asyncio.IncompleteReadError, ssl.SSLError) as exc:
                if disconnected.is_set():
                    state.client_cancelled = True
                    state.outcome = "client_cancelled"
                    raise ClientGone() from exc
                if state.response_committed:
                    # Closing preserves bytes already relayed and prevents a second
                    # HTTP response from being injected into the stream.
                    state.outcome = "upstream_stream_error"
                    return
                raise
            finally:
                self.slots.release()
                if upstream_writer is not None:
                    # Stop in-flight work immediately after a client disconnect.
                    if (retry_status is not None or disconnected.is_set()
                            or asyncio.current_task().cancelling()):
                        upstream_writer.transport.abort()
                    else:
                        upstream_writer.close()
                        with contextlib.suppress(OSError):
                            await upstream_writer.wait_closed()

            if retry_status == 503:
                state.begin_hold()
                try:
                    await asyncio.sleep(retry_delay)
                finally:
                    state.end_hold()
            await self.wait_for_gate(state, outage)
            if disconnected.is_set():
                state.client_cancelled = True
                state.outcome = "client_cancelled"
                raise ClientGone()


def parse_retry_after(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        seconds = float(value.strip())
    except ValueError:
        pass
    else:
        if seconds != seconds or seconds == float("inf"):
            return None
        return max(0.0, seconds)
    try:
        retry_at = parsedate_to_datetime(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if retry_at.tzinfo is None:
        return None
    return max(0.0, retry_at.timestamp() - time.time())


def filtered_response_headers(response: ResponseHead) -> list[tuple[str, str]]:
    return [
        (key, value)
        for key, value in response.headers
        if key.lower() not in HOP_BY_HOP_HEADERS and key.lower() != "content-length"
    ]


async def relay_response(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    *,
    disconnect_event: asyncio.Event,
    response: ResponseHead,
    request: Request,
    state: "RequestState | None" = None,
) -> None:
    note = state.note_relayed if state is not None else (lambda _chunk: None)
    headers = [(k,v) for k,v in filtered_response_headers(response)
               if k.lower() != "x-arbor-retry-seconds"]
    if state and state.retry_seconds >= 0.001:
        headers.append(("X-Arbor-Retry-Seconds", str(state.retry_seconds)))
    body_length = response.body_length
    content_length = body_length
    use_chunked = response.chunked or body_length is None
    if request.method == "HEAD" or response.body_length == 0:
        use_chunked = False
    if use_chunked:
        headers.append(("Transfer-Encoding", "chunked"))
    elif content_length is not None:
        headers.append(("Content-Length", str(content_length)))
    headers.append(("Connection", "close"))
    status_line = f"{response.version} {response.status} {response.reason}"
    writer.write(
        (status_line + "\r\n").encode("latin-1")
        + b"".join(f"{key}: {value}\r\n".encode("latin-1") for key, value in headers)
        + b"\r\n"
    )
    await writer.drain()
    if request.method == "HEAD" or response.body_length == 0:
        return
    if response.chunked:
        while True:
            size_line = await read_line(reader)
            try:
                size = int(size_line.split(b";", 1)[0], 16)
                if size < 0:
                    raise ValueError
            except ValueError as exc:
                raise ProtocolError("invalid upstream chunk size") from exc
            if size == 0:
                await read_headers(reader)
                writer.write(b"0\r\n\r\n")
                await writer.drain()
                return
            try:
                chunk = await reader.readexactly(size)
                terminator = await reader.readexactly(2)
            except asyncio.IncompleteReadError as exc:
                raise ProtocolError("upstream chunk ended early") from exc
            if terminator != b"\r\n":
                raise ProtocolError("malformed upstream chunk")
            note(chunk)
            writer.write(size_line + b"\r\n" + chunk + b"\r\n")
            await writer.drain()
    elif body_length is not None:
        while body_length:
            chunk = await reader.read(min(64 * 1024, body_length))
            if not chunk:
                raise ProtocolError("upstream response body ended early")
            if disconnect_event.is_set():
                raise ClientGone()
            note(chunk)
            writer.write(chunk)
            await writer.drain()
            body_length -= len(chunk)
    else:
        while True:
            chunk = await reader.read(64 * 1024)
            if not chunk:
                return
            if disconnect_event.is_set():
                raise ClientGone()
            note(chunk)
            writer.write(f"{len(chunk):X}\r\n".encode("ascii") + chunk + b"\r\n")
            await writer.drain()


def environment_config() -> tuple[str, int, int, str | None]:
    upstream = os.environ.get("DMT_UPSTREAM_BASE_URL")
    if not upstream:
        raise SystemExit("DMT_UPSTREAM_BASE_URL is required")
    try:
        port = int(os.environ.get("DMT_PROXY_PORT", "18080"))
        max_concurrent = int(os.environ.get("DMT_PROXY_MAX_CONCURRENT", "8"))
        retry_initial = float(os.environ.get("DMT_PROXY_RETRY_INITIAL_SECONDS", "1"))
        retry_max = float(os.environ.get("DMT_PROXY_RETRY_MAX_SECONDS", "30"))
    except ValueError as exc:
        raise SystemExit(
            "DMT_PROXY_PORT and DMT_PROXY_MAX_CONCURRENT must be integers; "
            "DMT_PROXY_RETRY_INITIAL_SECONDS and DMT_PROXY_RETRY_MAX_SECONDS must be numbers"
        ) from exc
    if not 0 <= port <= 65535:
        raise SystemExit("DMT_PROXY_PORT is out of range")
    if retry_initial <= 0 or retry_max <= 0 or retry_initial > retry_max:
        raise SystemExit("proxy retry delays must satisfy 0 < initial <= max")
    return upstream, port, max_concurrent, os.environ.get("DMT_PROXY_LOG")


async def main_async() -> None:
    upstream, port, max_concurrent, log_path = environment_config()
    proxy = EndpointProxy(
        upstream=upstream,
        model=os.environ["JTR_MODEL"],
        effort=os.environ["JTR_EFFORT"],
        max_concurrent=max_concurrent,
        log_path=log_path,
    )
    await proxy.start("127.0.0.1", port)
    print(f"listening on http://127.0.0.1:{port}/v1", flush=True)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    serving = asyncio.create_task(proxy.serve_forever())
    try:
        await stop.wait()
    finally:
        drain = float(os.environ.get("DMT_PROXY_DRAIN_SECONDS", "5"))
        await proxy.close(drain_seconds=drain)
        serving.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await serving


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    asyncio.run(main_async())


if __name__ == "__main__":
    if os.getenv("JTR_PIN_JUDGE", "0") != "0":
        from cpu_placement import pin_process
        pin_process(judge=False)
    main()
