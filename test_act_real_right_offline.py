"""Offline contract tests; no Dora instance, CAN access or motor enable."""
import time
import unittest
from unittest.mock import patch
import sys
import types
# GPU inference environment does not install Dora; mock it for pure offline tests.
if "dora" not in sys.modules:
    sys.modules["dora"] = types.ModuleType("dora")

import cv2
import numpy as np
import pyarrow as pa

import act_real_observer as obs
import act_real_right_gate as gate
import act_right_policy_server as policy_server

QPOS = pa.struct([("qpos", pa.list_(pa.float32()))])

class FakeDora:
    def __init__(self):
        self.out = []
    def send_output(self, key, value, metadata=None):
        self.out.append((key,value,metadata))

class TestRightOnly(unittest.TestCase):
    def test_camera_and_state_schema(self):
        image = np.zeros((720,1280,3), dtype=np.uint8)
        image[:,0:25] = (5, 10, 20)
        ok, jpeg = cv2.imencode(".jpg", image)
        self.assertTrue(ok)
        a = obs.make_observation(
            np.arange(8, dtype=np.float32),
            np.arange(8,16,dtype=np.float32),
            jpeg.tobytes(), 0,
        )
        self.assertEqual(a.type.names, ["position","camera_ceiling","id"])
        self.assertEqual(len(a.field("position")[0].values), 16)
        model_state = a.field("position")[0].values.to_numpy()
        np.testing.assert_allclose(model_state[:8], np.arange(8,dtype=np.float32))
        np.testing.assert_allclose(model_state[8:], obs.TRAIN_LEFT_STATE, atol=1e-7)
        self.assertFalse(np.allclose(model_state[8:], np.arange(8,16,dtype=np.float32)))
        self.assertEqual(len(a.field("camera_ceiling")[0].values), 1280*720*3)
        self.assertEqual(a.field("id")[0].as_py(), 0)

    def test_policy_removes_left_actions(self):
        old = policy_server.original_infer
        policy_server.original_infer = lambda *args: {
            "interval": 33333333, "cutoff_hz": 15,
            "positions": [list(range(16)),list(range(16,32))]
        }
        try:
            result = policy_server.infer_right_only(None,None,None,None)
            self.assertEqual(result["positions"], [list(range(8)),list(range(16,24))])
        finally:
            policy_server.original_infer = old

    def test_disabled_start_cannot_enable_motor(self):
        c = gate.Control()
        n = FakeDora()
        with patch.object(gate, "IO_ALLOWED", False):
            c.handle_command("start",n)
        self.assertEqual(c.phase,"DISARMED")
        self.assertEqual(n.out,[])

    def test_only_right_motion_after_explicit_authorization(self):
        c = gate.Control()
        n = FakeDora()
        with patch.object(gate, "IO_ALLOWED", True):
            c.handle_command("start",n)
            self.assertEqual([x[0] for x in n.out],["arm_command"])
            self.assertEqual(c.phase,"STARTING")
            now = time.monotonic()
            c.statuses = {"right":"started","left":"started"}
            c.epochs = {"right":2,"left":3}
            c.states = {
                "right":{"qpos":c.home_right.copy(),"qvel":np.zeros(8),"time":now,"epoch":2},
                "left":{"qpos":c.home_left.copy(),"qvel":np.zeros(8),"time":now,"epoch":3},
            }
            c.camera_at = now
            c.stable_since = now - 2
            c.handle_event({"id":"gate_tick"},n)
            self.assertEqual(c.phase,"READY")
            # ACT enable is directly available after WebXR Arm Start (READY).
            c.handle_command("enable",n)
            self.assertEqual(c.phase,"ENABLED")
            # A chunk from before Enable never reaches executor.
            chunk = pa.array([[float(x) for x in c.home_right]],type=pa.list_(pa.float32()))
            c.handle_event({"id":"policy_actions","value":chunk,
                            "metadata":{"interval":33333333,"observation_timestamp":c.enable_timestamp_ns-1}},n)
            self.assertEqual([x[0] for x in n.out],["arm_command"])
            # A new, fresh chunk is admitted and resets the executor.
            c.handle_event({"id":"policy_actions","value":chunk,
                            "metadata":{"interval":33333333,"observation_timestamp":time.time_ns()}},n)
            self.assertEqual([x[0] for x in n.out],["arm_command","safe_actions"])
            self.assertTrue(n.out[-1][2]["reset"])
            target = c.home_right.copy()
            target[0] += .01
            a = pa.array([{"qpos":target.tolist()}],type=QPOS)
            # First command seeds the tracker at actual measured state.
            c.handle_event({"id":"move_right","value":a,"metadata":{"timestamp":time.time_ns()}},n)
            self.assertEqual([x[0] for x in n.out],["arm_command","safe_actions"])
            # Next 30 Hz event may forward a small, rate-limited reference.
            now=c.act_tracker.previous_time
            with patch.object(gate.time,"monotonic",return_value=now+0.035):
                c.handle_event({"id":"move_right","value":a,"metadata":{"timestamp":time.time_ns()}},n)
            self.assertEqual([x[0] for x in n.out],["arm_command","safe_actions","move_right"])
            self.assertEqual(n.out[-1][2]["start_epoch"],2)
            self.assertFalse(any("left" in x[0] for x in n.out))
            # A large new ACT target is not forwarded as a large command.
            bad=target.copy()
            bad[0]+=.4
            prev=len(n.out)
            with patch.object(gate.time,"monotonic",return_value=now+0.07):
                c.handle_event({"id":"move_right","value":pa.array([{"qpos":bad.tolist()}],type=QPOS),
                                "metadata":{"timestamp":time.time_ns()}},n)
            self.assertEqual(c.phase,"ENABLED")
            self.assertEqual(len(n.out),prev+1)
            forwarded=np.asarray(n.out[-1][1][0].as_py()["qpos"])
            self.assertLess(float(np.max(np.abs(forwarded-c.home_right))),.02)

    def test_ui_port_collision_fails_synchronously(self):
        c = gate.Control()
        server = gate.create_ui_server(c, port=0)
        try:
            port = server.server_address[1]
            with self.assertRaises(OSError):
                gate.create_ui_server(c, port=port)
            self.assertEqual(c.phase, "DISARMED")
        finally:
            server.server_close()

    def test_epoch_mismatch_blocks_readiness(self):
        c = gate.Control()
        now = time.monotonic()
        c.statuses = {"right":"started","left":"started"}
        c.epochs = {"right":1,"left":1}
        c.states = {
            "right":{"qpos":c.home_right,"qvel":np.zeros(8),"time":now,"epoch":0},
            "left":{"qpos":c.home_left,"qvel":np.zeros(8),"time":now,"epoch":1},
        }
        c.camera_at = now
        self.assertIn("mismatch", c.readiness_error())

    def test_old_chunk_never_enters_executor(self):
        c = gate.Control()
        n = FakeDora()
        c.phase = "ENABLED"
        c.enable_timestamp_ns = time.time_ns()-1_000_000_000
        now = time.monotonic()
        c.statuses = {"right":"started","left":"started"}
        c.epochs = {"right":1,"left":1}
        c.states = {
            "right":{"qpos":c.home_right,"qvel":np.zeros(8),"time":now,"epoch":1},
            "left":{"qpos":c.home_left,"qvel":np.zeros(8),"time":now,"epoch":1},
        }
        c.camera_at = now
        chunk = pa.array([[float(x) for x in c.home_right]], type=pa.list_(pa.float32()))
        c.handle_event({"id":"policy_actions","value":chunk,
                        "metadata":{"interval":33333333,
                                    "observation_timestamp":time.time_ns()-2_000_000_000}},n)
        self.assertEqual(n.out,[])
        c.handle_event({"id":"policy_actions","value":chunk,
                        "metadata":{"interval":33333333,
                                    "observation_timestamp":time.time_ns()}},n)
        self.assertEqual(n.out[0][0],"safe_actions")
        self.assertTrue(n.out[0][2]["reset"])

    def test_velocity_tracker_limits_and_nan(self):
        from act_right_velocity_tracker import RightActVelocityTracker, TrackingError
        c=gate.Control()
        tracker=RightActVelocityTracker()
        nonfinite=c.home_right.copy()
        nonfinite[0]=np.nan
        with self.assertRaises(TrackingError):
            tracker.next(nonfinite,c.home_right,c.limits,1.0)
        outside=c.home_right.copy()
        outside[3]=99.0
        with self.assertRaises(TrackingError):
            tracker.next(outside,c.home_right,c.limits,1.0)

if __name__ == "__main__":
    unittest.main(verbosity=2)
