"""Offline safety/response tests for direct ACT right-arm bounded tracking."""
import time
import unittest
import numpy as np
import pyarrow as pa
from unittest.mock import patch

from act_right_velocity_tracker import (
    RightActVelocityTracker, TrackingError,
    MAX_SPEED_RAD_S, MAX_ACCEL_RAD_S2,
)
import act_real_right_gate as gate

class Node:
    def __init__(self):
        self.out=[]
    def send_output(self,key,val,metadata=None):
        self.out.append((key,val,metadata or {}))

def ready():
    c=gate.Control()
    now=time.monotonic()
    c.statuses={"right":"started","left":"started"}
    c.epochs={"right":2,"left":3}
    c.states={
        "right":{"qpos":c.home_right.copy(),"qvel":np.zeros(8),"time":now,"epoch":2},
        "left":{"qpos":c.home_left.copy(),"qvel":np.zeros(8),"time":now,"epoch":3},
    }
    c.camera_at=now
    c.phase="READY"
    return c

def action(q,ts=None):
    return {"id":"move_right",
            "value":pa.array([{"qpos":np.asarray(q,dtype=np.float32).tolist()}],
                             type=pa.struct([("qpos",pa.list_(pa.float32()))])),
            "metadata":{"timestamp":time.time_ns() if ts is None else ts}}

class DirectActTests(unittest.TestCase):
    def test_enable_directly_from_ready(self):
        c=ready(); n=Node()
        with patch.object(gate,"IO_ALLOWED",True):
            c.handle_command("enable",n)
        self.assertEqual(c.phase,"ENABLED")
        self.assertEqual(n.out,[])
        self.assertIsNone(c.act_tracker.previous_command)

    def test_no_auto_motion_on_enable(self):
        c=ready(); n=Node()
        with patch.object(gate,"IO_ALLOWED",True):
            c.handle_command("enable",n)
        self.assertEqual(n.out,[])
        c.handle_event(action(c.home_right+np.array([.6,0,0,0,0,0,0,0])),n)
        self.assertEqual(n.out,[]) # first inference seeds at feedback
        self.assertEqual(c.phase,"ENABLED")

    def test_large_act_target_followed_without_large_jump(self):
        c=ready(); n=Node()
        with patch.object(gate,"IO_ALLOWED",True):
            c.handle_command("enable",n)
        # Raw ACT target very far (old gate would reject), but within joint limits.
        target = c.home_right.copy()
        target[3]+=.55
        target[0]-=.4
        c.handle_event(action(target),n)
        self.assertEqual(c.phase,"ENABLED")
        self.assertEqual(n.out,[])
        # Use monotonic simulated milliseconds, preserving real event metadata.
        t0=c.act_tracker.previous_time
        with patch.object(gate.time,"monotonic",return_value=t0+.035):
            c.handle_event(action(target),n)
        self.assertEqual(len(n.out),1)
        key,payload,meta=n.out[0]
        self.assertEqual(key,"move_right")
        self.assertEqual(meta["start_epoch"],2)
        sent=np.asarray(payload[0].as_py()["qpos"],dtype=float)
        self.assertLess(float(np.max(np.abs(sent-c.home_right))),.01)
        self.assertLess(float(np.max(np.abs(sent-c.home_right) / .035)),.10)
        self.assertEqual(c.phase,"ENABLED")
        self.assertFalse(any("left" in k for k,*_ in n.out))

    def test_tracker_velocity_and_accel_limits(self):
        c=gate.Control()
        x=c.home_right.copy()
        target=x.copy()
        target[3]+=.5
        t=RightActVelocityTracker()
        self.assertIsNone(t.next(target,x,c.limits,1.0))
        samples=[]
        for k in range(1,100):
            cmd=t.next(target,x,c.limits,1.0+k/30)
            x=cmd.astype(float).copy() # ideal bounded tracking
            samples.append(cmd.copy())
        arr=np.stack(samples)
        vel=np.diff(np.vstack([c.home_right,arr]),axis=0)*30
        acc=np.diff(vel,axis=0)*30
        self.assertLessEqual(float(np.max(np.abs(vel)-MAX_SPEED_RAD_S)),1e-4)
        self.assertLessEqual(float(np.max(np.abs(acc)-MAX_ACCEL_RAD_S2)),3e-4)

    def test_act_handoff_preserves_startup_hold_offset(self):
        c = ready()
        node = Node()
        c.states["right"]["qpos"][3] -= 0.077
        with patch.object(gate, "IO_ALLOWED", True):
            c.handle_command("enable", node)
        target = c.home_right.copy()
        target[3] += 0.1
        c.handle_event(action(target), node)
        self.assertEqual(node.out, [])
        now = c.act_tracker.previous_time
        with patch.object(gate.time, "monotonic", return_value=now + 1 / 30):
            c.handle_event(action(target), node)
        self.assertEqual(c.phase, "ENABLED")
        command = node.out[-1][1][0].as_py()["qpos"][3]
        self.assertAlmostEqual(command, c.home_right[3] + MAX_ACCEL_RAD_S2[3] / 900, places=6)

    def test_stop_and_pause_block_commands(self):
        c=ready();n=Node()
        with patch.object(gate,"IO_ALLOWED",True):
            c.handle_command("enable",n)
        c.handle_command("pause",n)
        c.handle_event(action(c.home_right),n)
        self.assertEqual(n.out,[])
        self.assertEqual(c.phase,"PAUSED")

    def test_lost_following_feedback_halts_tracking(self):
        c = ready()
        feedback = c.home_right.copy()
        target = feedback.copy()
        target[0] += 1.5
        tracker = RightActVelocityTracker()
        tracker.next(target, feedback, c.limits, 1.0)
        with self.assertRaisesRegex(TrackingError, "tracking|too far"):
            for step in range(1, 360):
                tracker.next(target, feedback, c.limits, 1.0 + step / 30)

    def test_invalid_target_does_not_reach_motor(self):
        c=ready(); n=Node()
        with patch.object(gate,"IO_ALLOWED",True):
            c.handle_command("enable",n)
        bad=c.home_right.copy();bad[0]=float("nan")
        c.handle_event(action(bad),n)
        self.assertEqual(c.phase,"PAUSED")
        self.assertEqual(n.out,[])

    def test_driver_missing_and_old_action_are_not_executed(self):
        c=ready(); n=Node()
        with patch.object(gate,"IO_ALLOWED",True):
            c.handle_command("enable",n)
        c.states["right"]["time"]-=3.0
        c.handle_event(action(c.home_right),n)
        self.assertEqual(c.phase,"PAUSED")
        self.assertEqual(n.out,[])

if __name__=="__main__":
    unittest.main(verbosity=2)
