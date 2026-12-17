"""Exercise Dora's bimanual action path without opening a hardware driver."""
import asyncio
import time
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa

import act_real_right_gate as gate
from dora_openarm_actions_executor.main import QPOS_TYPE, _main_executor


class FakeNode:
    def __init__(self):
        self.outputs = []

    def send_output(self, name, value, metadata=None):
        self.outputs.append((name, value, metadata))


class TestBimanual(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.control = gate.Control(bimanual=True)
        self.node = FakeNode()
        self.now = time.monotonic()
        self.control.statuses = {"right": "started", "left": "started"}
        self.control.epochs = {"right": 2, "left": 3}
        self.control.states = {
            side: {"qpos": home.copy(), "qvel": np.zeros(8), "time": self.now, "epoch": epoch}
            for (side, home), epoch in zip(self.control.homes.items(), (2, 3))
        }
        self.control.camera_at = self.now
        self.control.phase = "READY"
        with patch.object(gate, "IO_ALLOWED", True):
            self.control.handle_command("enable", self.node)
        self.assertEqual(self.control.phase, "ENABLED")
        self.assertEqual(self.node.outputs, [])
        self.target = np.concatenate([self.control.home_right, self.control.home_left])
        self.target[0] += 0.5
        self.target[8] -= 0.5

    def move(self, target, *, source_ns=None):
        timestamp = time.time_ns()
        return {
            "id": "move_both",
            "value": pa.array([{"qpos": target.tolist()}], type=QPOS_TYPE),
            "metadata": {
                "timestamp": timestamp,
                "observation_timestamp": timestamp if source_ns is None else source_ns,
            },
        }

    async def test_executor_and_gate_dispatch_matched_bounded_references(self):
        chunk = pa.array([self.target.tolist()] * 3, type=pa.list_(pa.float32()))
        source_ns = time.time_ns()
        self.control.handle_event({
            "id": "policy_actions", "value": chunk,
            "metadata": {"interval": 33_333_333, "observation_timestamp": source_ns},
        }, self.node)
        name, value, metadata = self.node.outputs.pop()
        self.assertEqual(name, "safe_actions")
        self.assertTrue(metadata["reset"])
        events = asyncio.Queue()
        events.put_nowait({"value": value, "metadata": metadata})

        class Relay:
            def __init__(self):
                self.samples = 0
                self.done = asyncio.Event()

            def send_output(relay, name, value, metadata):
                self.assertEqual(name, "move_position_both")
                self.assertEqual(metadata["observation_timestamp"], source_ns)
                with patch.object(gate.time, "monotonic", return_value=self.now + relay.samples / 30):
                    self.control.handle_event({
                        "id": "move_both", "value": value, "metadata": metadata,
                    }, self.node)
                relay.samples += 1
                if relay.samples == 2:
                    relay.done.set()

        relay = Relay()
        task = asyncio.create_task(_main_executor(relay, events, ["right", "left"], True, False, 30, True))
        try:
            await asyncio.wait_for(relay.done.wait(), timeout=2)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        self.assertEqual([name for name, _, _ in self.node.outputs], ["move_right", "move_left"])
        (_, right, right_meta), (_, left, left_meta) = self.node.outputs
        self.assertEqual(right_meta["start_epoch"], 2)
        self.assertEqual(left_meta["start_epoch"], 3)
        self.assertEqual(right_meta["act_command_timestamp_ns"], left_meta["act_command_timestamp_ns"])
        self.assertGreater(right[0].as_py()["qpos"][0], self.control.home_right[0])
        self.assertLess(left[0].as_py()["qpos"][0], self.control.home_left[0])
        for side, output in (("right", right), ("left", left)):
            delta = np.abs(np.asarray(output[0].as_py()["qpos"]) - self.control.homes[side])
            self.assertLess(delta.max(), 0.004)

    def test_left_joint_limit_failure_blocks_both_references(self):
        self.control.handle_event(self.move(self.target), self.node)
        self.target[8] = 2.0  # Within the right arm's range, outside the left arm's range.
        with patch.object(gate.time, "monotonic", return_value=self.now + 0.04):
            self.control.handle_event(self.move(self.target), self.node)
        self.assertEqual(self.control.phase, "PAUSED")
        self.assertIn("left ACT tracking error", self.control.reason)
        self.assertEqual(self.node.outputs, [])

    def test_stale_left_feedback_blocks_both_references(self):
        self.control.states["left"]["time"] -= 1.0
        self.control.handle_event(self.move(self.target), self.node)
        self.assertEqual(self.control.phase, "PAUSED")
        self.assertEqual(self.node.outputs, [])

    def test_pre_enable_sample_is_discarded(self):
        self.control.handle_event(
            self.move(self.target, source_ns=self.control.enable_timestamp_ns - 1), self.node,
        )
        self.assertEqual(self.control.phase, "ENABLED")
        self.assertEqual(self.node.outputs, [])
        self.assertTrue(all(tracker.previous_command is None for tracker in self.control.trackers.values()))
