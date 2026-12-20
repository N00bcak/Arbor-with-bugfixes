import asyncio
import os
import time
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from arbor.core import research_time as rt


class ClockTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.events = []
        env = patch.dict(os.environ, {"JTR_JOB_END": str(int(time.time() + 600))})
        env.start()
        self.addCleanup(env.stop)

    def event(self, name, **data):
        self.events.append((name, data))

    def test_overlap(self):
        root = rt.Lane("coordinator", 0, waits=[(0, 2), (12, 14)])
        a = rt.Lane("a", 2, 10, [(3, 9)])
        b = rt.Lane("b", 4, 12, [(6, 11)])
        # 0-2, 3-4, 6-9, 10-11, 12-14
        self.assertEqual(rt.excluded(root, [a, b], 0, 15), 9)
        self.assertEqual(rt.excluded(root, [a, b], 4, 10), 3)

    def test_remaining_snapshot(self):
        self.assertIsNone(rt.remaining_seconds())
        with patch.object(rt, "now", return_value=0):
            clock = rt.Clock(self.event, 100)
        a = rt.Lane("a", 2, waits=[(3, 9)])
        b = rt.Lane("b", 2, waits=[(6, 10)])
        clock.lanes.extend([a, b])
        clock.timers.update(root=(clock.root, 0, 20), a=(a, 2, 16), b=(b, 2, 9))
        token, lane = rt._current.set(clock), rt._lane.set(a)
        try:
            with patch.object(rt, "now", return_value=12):
                # Shared 20-12+3=11, worker A 16-10+6=12. Ignore B's deadline.
                self.assertEqual(rt.remaining_seconds(), 11)
                rt._lane.set(b)
                self.assertEqual(rt.remaining_seconds(), 3)
                clock.hard_end = 14
                self.assertEqual(rt.remaining_seconds(), 2)
                clock.hard_end = 11
                self.assertEqual(rt.remaining_seconds(), 0)
            self.assertEqual(self.events, [])
        finally:
            rt._lane.reset(lane)
            rt._current.reset(token)

    async def test_failed_then_success(self):
        async def agent(_):
            with self.assertRaises(ConnectionError), rt.provider_wait():
                await asyncio.sleep(0.06)
                raise ConnectionError
            with rt.provider_wait(backoff=True):
                await asyncio.sleep(0.02)
            with rt.provider_wait():
                await asyncio.sleep(0.01)
            return "ok"

        @rt.executor_lane
        async def launch(*, node_id):
            return await rt.executor_run(agent, None, 0.05)

        async def root(_):
            return await launch(node_id="a")

        self.assertEqual(await rt.research_run(root, None, 0.05, 0, self.event), "ok")
        self.assertEqual(
            [e[1]["scope"] for e in self.events[-2:]], ["a", "coordinator"]
        )
        for _, data in self.events[-2:]:
            self.assertIsNone(data["cutoff"])
            self.assertGreaterEqual(data["excluded_seconds"], 0.075)
            self.assertGreaterEqual(data["charged_seconds"], 0.009)
            self.assertAlmostEqual(
                data["elapsed_seconds"],
                data["charged_seconds"] + data["excluded_seconds"],
            )

    async def test_success_spends_budget(self):
        async def agent(_):
            with rt.provider_wait():
                await asyncio.sleep(0.04)
            await asyncio.sleep(0)
            self.fail("late answer used")

        with self.assertRaises(asyncio.TimeoutError):
            await rt.research_run(agent, None, 0.02, 0, self.event)
        self.assertEqual(self.events[-1][1]["excluded_seconds"], 0)
        self.assertEqual(self.events[-1][1]["cutoff"], "research_limit")

    async def test_hard_stop(self):
        async def agent(_):
            with rt.provider_wait():
                await asyncio.sleep(2)

        with patch.object(
            rt.time, "time", return_value=int(os.environ["JTR_JOB_END"]) - 300.03
        ):
            with self.assertRaises(asyncio.TimeoutError):
                await rt.research_run(agent, None, 1, 0, self.event)
        self.assertLess(self.events[-1][1]["elapsed_seconds"], 0.5)
        self.assertEqual(self.events[-1][1]["cutoff"], "allocation_cutoff")

    async def test_external_cancel(self):
        async def agent(_):
            with rt.provider_wait():
                raise asyncio.CancelledError

        with self.assertRaises(asyncio.CancelledError):
            await rt.research_run(agent, None, 1, 0, self.event)
        self.assertEqual(self.events[-1][1]["excluded_seconds"], 0)
        self.assertEqual(self.events[-1][1]["cutoff"], "cancelled")

    async def test_ordinary_timeout(self):
        async def agent(_):
            with rt.provider_wait(backoff=True):
                await asyncio.sleep(0.06)

        with self.assertRaises(asyncio.TimeoutError):
            await rt.executor_run(agent, None, 0.01)
