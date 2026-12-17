"""Manual-only Dora safety gate for physical ACT control.

Dora never starts motors automatically. Both arms can be sent to the configured
pedestal startup pose by an explicit local operator command. The ACT model
can send targets to the configured arms only after the operator enables it.
Pause is not an E-stop: use the physical E-stop for an actual emergency.
"""
import html
import json
import os
import queue
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

import dora
import numpy as np
import pyarrow as pa
import yaml

from act_right_velocity_tracker import ActVelocityTracker

CONFIG = (Path(__file__).resolve().parent.parent / "dora-openarm-data-collection"
          / ".venv/lib/python3.12/site-packages/openarm_driver/configs/openarm_pedestal.yaml")
HTTP_PORT = 8765
IO_ALLOWED = os.environ.get("ARM_IO_ENABLED", "0") == "1"
STATE_MAX_AGE = 0.45
CAMERA_MAX_AGE = 0.65
MAX_INFERENCE_AGE_NS = 900_000_000
MAX_ACTION_AGE_NS = 300_000_000
POLICY_CHUNK_TIMEOUT_S = 1.5
STABLE_SECONDS = 1.0
START_TOLERANCE = np.array([.08]*7+[.17])
MAX_JOINT_SPEED = 1.0  # rad/s, measured feedback

def load_safety(path=CONFIG):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    home_right = np.asarray(cfg["start"]["moves"][0]["position"]["right_arm"], dtype=float)
    home_left = np.asarray(cfg["start"]["moves"][0]["position"]["left_arm"], dtype=float)
    limits = {side: np.asarray(cfg["joint_limits"][f"{side}_arm"], dtype=float)
              for side in ("right", "left")}
    if (home_right.shape != (8,) or home_left.shape != (8,)
            or any(limit.shape != (8, 2) for limit in limits.values())):
        raise ValueError("Invalid OpenArm startup pose or joint limits")
    return home_right, home_left, limits

def unpack_state(event):
    item = event["value"][0].as_py()
    qpos = np.asarray(item["qpos"], dtype=float)
    qvel = np.asarray(item["qvel"], dtype=float)
    if qpos.shape != (8,) or qvel.shape != (8,) or not np.isfinite(qpos).all() or not np.isfinite(qvel).all():
        raise ValueError("nonfinite/malformed state")
    statuses = item.get("motor_status", [])
    if len(statuses) != 8 or any(s == "SILENT" for s in statuses):
        raise ValueError("motor silent/missing telemetry")
    bus = item.get("bus") or {}
    if not bus.get("carrier", False):
        raise ValueError("CAN interface carrier missing")
    temperatures = np.asarray(item.get("tmos", []))
    if temperatures.shape == (8,) and np.any(temperatures > 75):
        raise ValueError("motor temperature over 75C")
    epoch = event.get("metadata", {}).get("start_epoch")
    if not isinstance(epoch, int) or isinstance(epoch, bool):
        raise ValueError("joint state missing valid start_epoch")
    return {"qpos": qpos, "qvel": qvel, "time": time.monotonic(), "epoch": epoch}

class Control:
    def __init__(self, *, bimanual=False):
        self.bimanual = bimanual
        self.arm_label = "both arms" if bimanual else "right arm only"
        self.commands = queue.Queue()
        self.lock = threading.RLock()
        self.token = secrets.token_urlsafe(20)
        self.phase = "DISARMED"
        self.reason = "Awaiting explicit Arm Start"
        self.statuses = {"right": "stopped", "left": "stopped"}
        self.epochs = {"right": None, "left": None}
        self.states = {}
        self.camera_at = None
        self.camera_jpeg = None
        self.last_motion_at = None
        self.stable_since = None
        self.home_right, self.home_left, self.arm_limits = load_safety()
        self.limits = self.arm_limits["right"]
        self.homes = {"right": self.home_right, "left": self.home_left}
        self.previous_targets = {}
        self.dispatches = {}
        self.last_command_timestamp_ns = None
        self.last_action = None
        self.last_rejected_action = None
        self.enable_timestamp_ns = None
        self.first_policy_chunk = True
        self.last_policy_chunk_at = None
        self.act_tracker = ActVelocityTracker()
        self.trackers = {"right": self.act_tracker}
        if bimanual:
            self.trackers["left"] = ActVelocityTracker()

    def reset_tracking(self):
        self.previous_targets.clear()
        self.last_command_timestamp_ns = None
        for tracker in self.trackers.values():
            tracker.reset()

    def snapshot(self):
        with self.lock:
            now = time.monotonic()
            result = {
                "phase": self.phase, "reason": self.reason,
                "right": self.statuses["right"], "left": self.statuses["left"],
                "epochs": dict(self.epochs),
                "right_state_age": round(now-self.states["right"]["time"],2) if "right" in self.states else None,
                "left_state_age": round(now-self.states["left"]["time"],2) if "left" in self.states else None,
                "camera_age": round(now-self.camera_at,2) if self.camera_at else None,
                "motor_io_enabled": IO_ALLOWED,
                "right_pos": np.round(self.states["right"]["qpos"],3).tolist() if "right" in self.states else None,
                "left_pos": np.round(self.states["left"]["qpos"],3).tolist() if "left" in self.states else None,
                "last_rejected_action": self.last_rejected_action,
            }
            for side, tracker in self.trackers.items():
                desired = tracker.latest_desired
                target = self.previous_targets.get(side)
                desired_key = "act_track_target" if side == "right" else "left_act_track_target"
                result[desired_key] = np.round(desired, 3).tolist() if desired is not None else None
                result[f"{side}_command_rad"] = np.round(target, 4).tolist() if target is not None else None
                result[f"{side}_reference_velocity_rad_s"] = (
                    np.round(tracker.previous_velocity, 3).tolist() if target is not None else None
                )
                result[f"{side}_dispatched_rad"] = self.dispatches.get(side)
            return result

    def readiness_error(self):
        now = time.monotonic()
        if self.statuses != {"right":"started", "left":"started"}:
            return "Both drivers must report started"
        if any(not isinstance(self.epochs[side], int) or self.epochs[side] < 1
               for side in ("right", "left")):
            return "Driver start_epoch missing"
        if self.camera_at is None or now-self.camera_at > CAMERA_MAX_AGE:
            return "Ceiling camera stream stale"
        if not all(side in self.states and now-self.states[side]["time"] < STATE_MAX_AGE
                   for side in ("right","left")):
            return "Joint state stale or unavailable"
        if any(self.states[side].get("epoch") != self.epochs[side]
               for side in ("right","left")):
            return "Driver status and feedback start_epoch mismatch"
        if any(np.max(np.abs(self.states[side]["qvel"][:7])) > MAX_JOINT_SPEED
               for side in ("right","left")):
            return "High joint speed"
        return None

    def home_error(self):
        for side, home in self.homes.items():
            if side not in self.states:
                return f"No {side} joint state"
            if np.any(np.abs(self.states[side]["qpos"]-home) > START_TOLERANCE):
                return f"{side} has not reached configured startup pose"
        return None

    def pause(self, reason):
        if self.phase == "ENABLED":
            for side, target in self.previous_targets.items():
                feedback = self.states.get(side)
                print("ACT_TRACKING_SNAPSHOT", json.dumps({
                    "side": side,
                    "policy_target_rad": self.trackers[side].latest_desired.tolist(),
                    "gate_command_rad": target.tolist(),
                    "gate_command_timestamp_ns": self.last_command_timestamp_ns,
                    "driver_dispatch": self.dispatches.get(side),
                    "feedback_rad": feedback["qpos"].tolist() if feedback else None,
                }), flush=True)
            self.phase = "PAUSED"
            self.reason = reason
            self.reset_tracking()
            self.enable_timestamp_ns = None
            self.first_policy_chunk = True
            self.last_policy_chunk_at = None
            print("POLICY_PAUSED:", reason, flush=True)

    def handle_command(self, command, node):
        if command == "start":
            if not IO_ALLOWED:
                self.reason = "ARM_IO_ENABLED=0: physical startup blocked"
                return
            if self.phase != "DISARMED":
                self.reason = "Start requires DISARMED; no automatic rearming"
                return
            self.phase = "STARTING"
            self.epochs = {"right": None, "left": None}
            self.statuses = {"right": "stopped", "left": "stopped"}
            self.states.clear()
            self.dispatches.clear()
            self.reset_tracking()
            self.last_rejected_action = None
            self.enable_timestamp_ns = None
            self.first_policy_chunk = True
            self.last_policy_chunk_at = None
            self.reason = "Startup requested; awaiting joint state/pose verification"
            self.stable_since = None
            node.send_output("arm_command", pa.array(["start"]))
            print("OPERATOR_REQUESTED_ARM_START",flush=True)
        elif command == "enable":
            if self.phase == "PAUSED":
                # Preserve the original fault instead of replacing it with
                # an unhelpful generic Enable-denied message.
                return
            if not IO_ALLOWED or self.phase != "READY":
                self.reason = "Enable denied: wait for Arm Start (READY)"
                return
            if self.readiness_error() or self.home_error():
                self.reason = "Enable denied: startup pose, sensors or motor not verified"
                return
            self.phase = "ENABLED"
            self.enable_timestamp_ns = time.time_ns()
            self.first_policy_chunk = True
            self.last_policy_chunk_at = None
            self.reason = f"ACT enabled for {self.arm_label} with bounded target tracking"
            self.last_motion_at = time.monotonic()
            self.reset_tracking()
            print(f"OPERATOR_ENABLED_ACT ({self.arm_label})", flush=True)
        elif command == "pause":
            self.pause("Operator paused: no further policy commands; NOT an E-stop")
            if self.phase != "PAUSED":
                self.phase = "PAUSED"
                self.reason = "Operator paused"
            print("OPERATOR_PAUSED_POLICY",flush=True)
        elif command == "stop":
            # WARNING: the upstream OpenArm driver moves to its configured
            # stop pose before disabling; this is not an emergency stop.
            self.phase = "DISARMED"
            self.reason = "Operator requested configured stop trajectory"
            self.stable_since = None
            self.states.clear()
            self.reset_tracking()
            self.epochs = {"right": None, "left": None}
            self.enable_timestamp_ns = None
            self.first_policy_chunk = True
            self.last_policy_chunk_at = None
            node.send_output("arm_command", pa.array(["stop"]))
            print("OPERATOR_REQUESTED_STOP_TRAJECTORY_NOT_ESTOP",flush=True)

    def handle_event(self, event, node):
        eid = event["id"]
        now = time.monotonic()
        if eid == "gate_tick":
            while not self.commands.empty():
                self.handle_command(self.commands.get_nowait(), node)
            if self.phase == "STARTING":
                if not self.readiness_error() and not self.home_error():
                    if self.stable_since is None:
                        self.stable_since = now
                    elif now - self.stable_since >= STABLE_SECONDS:
                        self.phase = "READY"
                        self.reason = "Both arms at startup pose; operator may Enable ACT"
                        print("BOTH_ARMS_READY_AT_START_POSE",flush=True)
                else:
                    self.stable_since = None
            if self.phase == "ENABLED":
                error = self.readiness_error()
                if error:
                    self.pause(error)
                elif not self.bimanual and np.any(
                    np.abs(self.states["left"]["qpos"]-self.home_left) > 2*START_TOLERANCE
                ):
                    self.pause("Unused left arm drifted away from startup pose")
                elif self.last_motion_at and now - self.last_motion_at > 1.0:
                    self.pause("No action command for >1 second")
                elif (self.last_policy_chunk_at is not None
                      and now - self.last_policy_chunk_at > POLICY_CHUNK_TIMEOUT_S):
                    self.pause("No fresh policy chunk for >1.5 seconds")
            return
        if eid in ("right_status", "left_status"):
            side = eid.split("_")[0]
            status = event["value"][0].as_py()
            new_epoch = event.get("metadata", {}).get("start_epoch")
            if status == "started":
                if isinstance(new_epoch, int) and not isinstance(new_epoch, bool) and new_epoch >= 1:
                    if self.epochs[side] is not None and new_epoch != self.epochs[side]:
                        self.pause(f"{side} driver session changed")
                    self.epochs[side] = new_epoch
                else:
                    self.epochs[side] = None
            self.statuses[side] = status
            if self.phase == "ENABLED" and self.statuses[side] == "stopped":
                self.pause("Driver stopped")
            return
        if eid in ("right_state", "left_state"):
            side = eid.split("_")[0]
            try:
                self.states[side] = unpack_state(event)
            except (ValueError, TypeError, KeyError) as e:
                self.states.pop(side, None)
                self.pause(f"Bad {side} feedback: {e}")
            return
        if eid in ("right_dispatched_position", "left_dispatched_position"):
            side = eid.split("_")[0]
            metadata = event.get("metadata", {})
            if side not in self.trackers or metadata.get("start_epoch") != self.epochs[side]:
                return
            try:
                position = event["value"].field("qpos")[0].values.to_numpy()
            except (AttributeError, KeyError, IndexError, ValueError, TypeError):
                return
            if position.shape == (8,) and np.isfinite(position).all():
                self.dispatches[side] = {
                    "qpos": position.tolist(),
                    "command_timestamp_ns": metadata.get("act_command_timestamp_ns"),
                    "dispatch_timestamp_ns": metadata.get("dispatch_timestamp"),
                }
            return
        if eid == "camera":
            self.camera_at = now
            self.camera_jpeg = event["value"].to_numpy().tobytes()
            return
        if eid == "policy_actions":
            # Never preload the executor before Enable: its chunk may be
            # several seconds into the trajectory by the time Enable is clicked.
            if self.phase != "ENABLED":
                return
            if self.readiness_error():
                self.pause("Cannot admit policy chunk: state/camera/driver not ready")
                return
            source_ns = event.get("metadata", {}).get("observation_timestamp")
            current_ns = time.time_ns()
            if (not isinstance(source_ns, int) or isinstance(source_ns, bool)
                    or self.enable_timestamp_ns is None
                    or source_ns < self.enable_timestamp_ns
                    or current_ns < source_ns
                    or current_ns - source_ns > MAX_INFERENCE_AGE_NS):
                # A pre-Enable or stale chunk must never enter executor.
                return
            if self.bimanual:
                interval = event["metadata"].get("interval")
                chunk = event["value"]
                positions = chunk.to_pylist() if chunk.type == pa.list_(pa.float32()) else []
                if (type(interval) is not int or interval <= 0 or len(positions) < 2
                        or any(not isinstance(row, list) or len(row) != 16 for row in positions)
                        or not np.isfinite(np.asarray(positions, dtype=float)).all()):
                    self.pause("Malformed bimanual policy chunk")
                    return
            safe_metadata = dict(event.get("metadata", {}))
            safe_metadata["reset"] = bool(self.first_policy_chunk)
            self.first_policy_chunk = False
            self.last_policy_chunk_at = now
            node.send_output("safe_actions", event["value"], safe_metadata)
            return
        move_event = "move_both" if self.bimanual else "move_right"
        if eid != move_event or self.phase != "ENABLED":
            return
        self.handle_move(event, node, now)

    def handle_move(self, event, node, now):
        error = self.readiness_error()
        if error:
            self.pause(error)
            return
        metadata = event.get("metadata", {})
        current_ns = time.time_ns()
        timestamp = metadata.get("timestamp")
        if self.bimanual:
            source_ns = metadata.get("observation_timestamp")
            if type(source_ns) is not int:
                self.pause("Missing bimanual observation timestamp")
                return
            if self.enable_timestamp_ns is None or source_ns < self.enable_timestamp_ns:
                return
            if (source_ns > current_ns
                    or current_ns - source_ns > POLICY_CHUNK_TIMEOUT_S * 1e9):
                self.pause("Bimanual action lacks a fresh observation from this Enable session")
                return
            if type(timestamp) is not int:
                self.pause("Missing bimanual action timestamp")
                return
        if isinstance(timestamp, int) and abs(current_ns - timestamp) > MAX_ACTION_AGE_NS:
            self.pause("Stale action timestamp")
            return
        try:
            values = event["value"]
            if pa.types.is_struct(values.type):
                values = values.field("qpos")[0].values
            target = np.asarray(values.to_numpy(), dtype=float)
            if target.shape != (8 * len(self.trackers),):
                raise ValueError(f"Unexpected ACT target shape {target.shape}")
        except (ValueError, TypeError, IndexError, KeyError, AttributeError) as exc:
            self.pause(f"Invalid ACT target: {exc}")
            return

        # Validate and advance both trackers before publishing either arm's reference.
        commands = {}
        for (side, tracker), desired in zip(self.trackers.items(), np.split(target, len(self.trackers))):
            try:
                commands[side] = tracker.next(
                    desired, self.states[side]["qpos"], self.arm_limits[side], now,
                    initial_reference=self.homes[side],
                )
            except ValueError as exc:
                self.pause(f"{side} ACT tracking error: {exc}")
                return
        if any(command is None for command in commands.values()):
            # The first sample seeds the trackers from the startup hold setpoints.
            if all(tracker.previous_time == now for tracker in self.trackers.values()):
                self.last_motion_at = now
            return

        command_timestamp_ns = time.time_ns()
        for side, command in commands.items():
            bounded_payload = pa.array(
                [{"qpos": command.tolist()}],
                type=pa.struct([("qpos", pa.list_(pa.float32()))]),
            )
            node.send_output(f"move_{side}", bounded_payload, {
                **metadata,
                "start_epoch": self.epochs[side],
                "act_command_timestamp_ns": command_timestamp_ns,
            })
        self.previous_targets = commands
        self.last_command_timestamp_ns = command_timestamp_ns
        self.last_motion_at = now

def create_ui_server(control, port=HTTP_PORT):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.partition("?")[0]
            if path == "/camera.jpg":
                with control.lock:
                    frame = control.camera_jpeg
                    if control.camera_at is None or time.monotonic() - control.camera_at > CAMERA_MAX_AGE:
                        frame = None
                if frame is None:
                    self.send_error(503, "Camera feed unavailable")
                    return
                self.send_body(frame, "image/jpeg")
                return
            if path == "/camera":
                page = """<!doctype html><html lang="vi"><meta charset="utf-8">
<title>Camera ACT</title><body style="margin:0;background:#111;color:white;font:16px sans-serif">
<p id="status" role="status">Đang chờ hình camera…</p>
<img id="preview" alt="Camera ACT" hidden style="max-width:100%;max-height:100vh">
<script>
let preview = document.querySelector('#preview');
const message = document.querySelector('#status');
async function update() {
  const next = new Image();
  next.src = '/camera.jpg?t=' + Date.now();
  try {
    await next.decode();
    next.alt = preview.alt;
    next.style.cssText = preview.style.cssText;
    preview.replaceWith(next);
    preview = next;
    message.hidden = true;
  } catch {
    preview.hidden = true;
    message.hidden = false;
  }
  setTimeout(update, 250);
}
update();
</script></body></html>"""
                self.send_body(page.encode(), "text/html; charset=utf-8")
                return
            if path != "/":
                self.send_error(404); return
            with control.lock:
                snap = control.snapshot()
            rows = "".join(f"<li>{html.escape(str(k))}: {html.escape(str(v))}</li>" for k,v in snap.items())
            buttons = "".join(
                '<form method="post" action="/'+name+'"><input type="hidden" name="csrf" value="'+control.token+'">'
                '<button type="submit">'+text+'</button></form>'
                for name,text in (
                    ("start","1. Arm Start: both arms to WebXR home"),
                    ("enable", f"2. Enable ACT for {control.arm_label}"),
                    ("pause","PAUSE: stop new commands (NOT E-STOP)"),
                    ("stop","STOP: configured stop trajectory and disable (NOT E-STOP)"),
                )
            )
            refresh = "<meta http-equiv='refresh' content='3'>"
            body = ("<html>"+refresh+"<body>"
                    f"<h2>OpenArm ACT controller for {control.arm_label}</h2>"
                    "<p style='color:red'>No collision check can verify real objects. "
                    "Use PHYSICAL E-STOP for emergencies. Stop moves the robot!</p>"
                    "<p><a href='/camera' target='_blank' rel='noopener'>Open camera</a></p>"
                    "<ul>"+rows+"</ul>"+buttons+"</body></html>").encode()
            self.send_body(body, "text/html; charset=utf-8")
        def send_body(self, body, content_type):
            self.send_response(200); self.send_header("Content-Type",content_type)
            self.send_header("Cache-Control","no-store")
            self.send_header("Content-Length",str(len(body))); self.end_headers(); self.wfile.write(body)
        def do_POST(self):
            name = self.path.lstrip("/")
            if name not in ("start","enable","pause","stop"):
                self.send_error(404);return
            length = min(int(self.headers.get("Content-Length","0")),2048)
            form = parse_qs(self.rfile.read(length).decode("utf-8","replace"))
            if form.get("csrf",[""])[0] != control.token:
                self.send_error(403);return
            with control.lock:
                control.commands.put(name)
            self.send_response(303); self.send_header("Location","/");self.end_headers()
        def log_message(self, fmt, *args):
            pass
    # Bind synchronously so a duplicate Dora run fails CLOSED instead of
    # silently losing its control UI in a background thread.
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)

def main():
    controller = Control(bimanual=os.environ.get("ACT_BIMANUAL") == "1")
    ui_server = create_ui_server(controller)
    threading.Thread(target=ui_server.serve_forever, daemon=True).start()
    print(f"OPERATOR_UI http://127.0.0.1:{HTTP_PORT}/",flush=True)
    print(f"MOTOR_IO_ENABLED={IO_ALLOWED}; no automatic Arm Start",flush=True)
    node = dora.Node()
    for ev in node:
        if ev["type"] == "INPUT":
            with controller.lock:
                controller.handle_event(ev,node)

if __name__ == "__main__":
    main()
