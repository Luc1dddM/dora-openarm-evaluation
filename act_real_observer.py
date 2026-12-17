"""Pack both arms' positions and the ceiling camera into a Dora observation."""
import os
import time
from pathlib import Path
import cv2
import dora
import numpy as np
import pyarrow as pa

QPOS_DIMS = 8
# The right-only mode anchors the almost-constant left state to its training mean.
TRAIN_LEFT_STATE = np.load(
    Path(__file__).with_name("act_left_state_anchor.npy"),
    allow_pickle=False,
).astype(np.float32)
assert TRAIN_LEFT_STATE.shape == (8,) and np.isfinite(TRAIN_LEFT_STATE).all()
MAX_STATE_AGE_S = 0.5
MAX_CAMERA_AGE_S = 0.5

def qpos(event):
    v = event["value"]
    if pa.types.is_struct(v.type):
        v = v.field("qpos")[0].values
    a = np.asarray(v.to_numpy(), dtype=np.float32).reshape(-1)
    if a.shape != (QPOS_DIMS,) or not np.isfinite(a).all():
        raise ValueError(f"Invalid joint positions: {a.shape}")
    return a.copy()

def make_observation(right, left, jpeg, index, *, bimanual=False):
    decoded = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise ValueError("Camera JPEG decode failed")
    if decoded.shape[:2] != (720, 1280):
        raise ValueError(f"Expected camera native 720x1280 HxW, got {decoded.shape}")
    # The legacy right-only policy was trained on stretched portrait frames.
    if not bimanual:
        decoded = cv2.resize(decoded, (720, 1280), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    state = np.concatenate([right, left if bimanual else TRAIN_LEFT_STATE], axis=0)
    return pa.StructArray.from_arrays(
        [
            pa.array([state.tolist()], type=pa.list_(pa.float32())),
            pa.array([rgb.ravel()], type=pa.list_(pa.uint8())),
            pa.array([index], type=pa.int64()),
        ],
        names=["position", "camera_ceiling", "id"],
    )

def main():
    bimanual = os.environ.get("ACT_BIMANUAL") == "1"
    node = dora.Node()
    positions = {}
    statuses = {"right": "stopped", "left": "stopped"}
    camera = None
    index = 0
    for ev in node:
        if ev["type"] != "INPUT":
            continue
        eid = ev["id"]
        now = time.monotonic()
        if eid in ("right_position", "left_position"):
            positions[eid] = (qpos(ev), now)
        elif eid in ("right_status", "left_status"):
            statuses[eid.split("_")[0]] = ev["value"][0].as_py()
        elif eid == "camera":
            camera = (ev["value"].to_numpy().tobytes(), now)
        elif eid == "tick":
            if statuses["right"] == "stopped" or statuses["left"] == "stopped":
                continue
            if camera is None or now - camera[1] > MAX_CAMERA_AGE_S:
                continue
            if not all(k in positions and now - positions[k][1] < MAX_STATE_AGE_S
                       for k in ("right_position", "left_position")):
                continue
            obs = make_observation(
                positions["right_position"][0],
                positions["left_position"][0],
                camera[0], index, bimanual=bimanual,
            )
            node.send_output("observation", obs, {"timestamp": time.time_ns()})
            index += 1

if __name__ == "__main__":
    main()
