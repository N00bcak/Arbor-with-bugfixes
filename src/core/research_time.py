"""Opt-in JTR deadlines. A pending response is provisionally free until settled."""

from __future__ import annotations

import asyncio
import os
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps

_current = ContextVar("research_clock", default=None)
_lane = ContextVar("executor_lane", default=None)
_call = ContextVar("provider_call", default=None)


def now():
    return asyncio.get_running_loop().time()


@dataclass
class Lane:
    name: str
    start: float
    end: float | None = None
    waits: list[tuple[float, float]] = field(default_factory=list)
    pending: float | None = None

    def intervals(self, end):
        yield from self.waits
        if self.pending is not None:
            yield self.pending, end


def excluded(root, lanes, start, end):
    """Sweep lifetimes and waits. Credit each instant only if all workers wait."""
    edges = []
    for lane in [root, *lanes]:
        if lane is not root:
            edges.extend(
                [
                    (lane.start, 1, 0, 0),
                    (lane.end if lane.end is not None else end, -1, 0, 0),
                ]
            )
        for a, b in lane.intervals(end):
            worker = int(lane is not root)
            edges.extend([(a, 0, worker, 1 - worker), (b, 0, -worker, worker - 1)])
    total = 0.0
    previous = start
    active = waiting = coordinator = 0
    for t, da, dw, dc in sorted(edges):
        if (active and active == waiting) or (not active and coordinator):
            total += max(0, min(end, t) - previous)
        previous = max(start, t)
        active += da
        waiting += dw
        coordinator += dc
    return total


class Clock:
    def __init__(self, event, hard_end):
        self.event = event
        self.hard_end = hard_end
        self.root = Lane("coordinator", now())
        self.lanes = []
        self.timers = {}
        self.cooperative = False

    def credit(self, lane, start, end):
        if lane is self.root:
            return excluded(self.root, self.lanes, start, end)
        return sum(max(0, b - max(start, a)) for a, b in lane.intervals(end))

    def refresh(self):
        end = now()
        live = [lane for lane in self.lanes if lane.end is None]
        for timer, (lane, start, limit) in self.timers.items():
            if timer.expired():
                continue
            workers = live if lane is self.root and live else [lane]
            deadline = self.hard_end
            if not (self.cooperative and lane is self.root) and any(w.pending is None for w in workers):
                deadline = min(deadline, start + limit + self.credit(lane, start, end))
            timer.reschedule(deadline)

    async def run(self, run, prompt, limit):
        lane = _lane.get() or self.root
        start = now()
        async with asyncio.timeout(None) as timer:
            self.timers[timer] = lane, start, limit
            cancelled = False
            try:
                self.refresh()
                await asyncio.sleep(0)
                result = await run(prompt)
                await asyncio.sleep(0)
                return result
            except asyncio.CancelledError:
                cancelled = True
                raise
            finally:
                del self.timers[timer]
                end = now()
                credit = self.credit(lane, start, end)
                cutoff = "cancelled" if cancelled else None
                if self.cooperative and lane is self.root and not cancelled and end - start - credit >= limit:
                    cutoff = "research_limit"
                if timer.expired():
                    cutoff = "allocation_cutoff" if timer.when() == self.hard_end else "research_limit"
                self.event(
                    "budget",
                    scope=lane.name,
                    cutoff=cutoff,
                    limit_seconds=limit,
                    elapsed_seconds=end - start,
                    excluded_seconds=credit,
                    charged_seconds=end - start - credit,
                )


def research_limit_reached() -> bool:
    """Stop taking new actions at the charged deadline. Drain admitted tools."""
    clock = _current.get()
    if clock is not None and clock.cooperative:
        for lane, start, limit in clock.timers.values():
            if lane is clock.root:
                end = now()
                return end - start - clock.credit(lane, start, end) >= limit
    return False


async def research_run(run, prompt, limit, reserve, event, *, cooperative=False):
    # Leave room for finalization before the batch script's five-minute warning.
    hard_end = now() + int(os.environ["JTR_JOB_END"]) - time.time() - 300 - reserve
    if hard_end <= now():
        raise asyncio.TimeoutError
    clock = Clock(event, hard_end)
    clock.cooperative = cooperative
    token = _current.set(clock)
    try:
        return await clock.run(run, prompt, limit)
    finally:
        _current.reset(token)


def executor_lane(fn):
    @wraps(fn)
    async def wrapped(*args, **kwargs):
        clock = _current.get()
        if clock is None:
            return await fn(*args, **kwargs)
        lane = Lane(kwargs["node_id"], now())
        clock.lanes.append(lane)
        token = _lane.set(lane)
        try:
            clock.refresh()
            return await fn(*args, **kwargs)
        finally:
            lane.end = now()
            _lane.reset(token)
            clock.refresh()

    return wrapped


def remaining_seconds() -> int | None:
    """Snapshot the current executor, shared search and allocation limits, without rescheduling."""
    clock, lane = _current.get(), _lane.get()
    if clock is None or lane is None:
        return None
    end = now()
    limits = [clock.hard_end - end]
    for scope, start, limit in clock.timers.values():
        if scope is lane or scope is clock.root:
            limits.append(limit - (end - start) + clock.credit(scope, start, end))
    return max(0, int(min(limits)))


async def executor_run(run, prompt, limit):
    clock = _current.get()
    if clock is None:
        return await asyncio.wait_for(run(prompt), timeout=limit)
    return await clock.run(run, prompt, limit)


@dataclass
class Call:
    start: float
    attempt: float | None = None
    retry: float = 0.0


async def request_started(request):
    call = _call.get()
    if call is not None:
        if call.attempt is not None:
            call.retry = now() - call.start  # previous SDK attempts and backoff
        call.attempt = now()


async def response_received(response):
    call = _call.get()
    if call is not None and call.attempt is not None:
        delay = float(response.headers.get("X-Arbor-Retry-Seconds", "0"))
        if 0 <= delay <= now() - call.attempt:
            call.retry += delay


@contextmanager
def provider_wait(*, backoff=False):
    clock = _current.get()
    if clock is None:
        yield
        return
    lane = _lane.get() or clock.root
    if lane.pending is not None:
        raise RuntimeError("Overlapping requests on a single Arbor executor")
    call = Call(now())
    token = _call.set(call)
    lane.pending = call.start
    clock.refresh()
    reason = "backoff" if backoff else "retries"
    try:
        yield
    except Exception:
        reason = "failed"
        raise
    finally:
        _call.reset(token)
        lane.pending = None
        duration = now() - call.start if reason != "retries" else call.retry
        if duration:
            lane.waits.append((call.start, call.start + duration))
            clock.event(
                "provider_wait",
                scope=lane.name,
                reason=reason,
                seconds=duration,
                offset_seconds=call.start - clock.root.start,
            )
        clock.refresh()
