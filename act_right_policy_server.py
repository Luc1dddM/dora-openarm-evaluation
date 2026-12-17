"""Serve the local OpenArm ACT checkpoint in right-only or bimanual mode.

By default, forward the right 8 action values. ACT_BIMANUAL=1 forwards both arms.
The ACT Bottle bimanual observer sends the camera's native landscape frames.
"""
from contextlib import contextmanager
from dataclasses import fields
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import local_policy_server as server

CHECKPOINTS = Path(__file__).resolve().parent / "checkpoints"
ACT_BOTTLE = CHECKPOINTS / "act_bottle/drive-download-20261215T024846Z-1-001"
original_infer = server.infer


@contextmanager
def compatible_checkpoint(path):
    config_path = Path(path) / "config.json"
    if not config_path.is_file():
        yield path
        return
    config = json.loads(config_path.read_text())
    supported = {field.name for field in fields(server.get_policy_class("act").config_class)}
    unused = {key for key in ("dtype", "optimizer_fused")
              if key in config and config[key] is None and key not in supported}
    if not unused:
        yield path
        return

    # LeRobot rejects unknown fields. Stage a compatible manifest alongside links
    # to the original weights and processor assets.
    with TemporaryDirectory(prefix="openarm-act-") as directory:
        staged = Path(directory)
        for asset in config_path.parent.iterdir():
            if asset.name != config_path.name and asset.is_file():
                (staged / asset.name).symlink_to(asset.resolve())
        for key in unused:
            del config[key]
        (staged / config_path.name).write_text(json.dumps(config))
        print(f"Using compatible ACT config for {config_path.parent}", flush=True)
        yield directory


def infer_bimanual(policy, preprocessor, postprocessor, observation):
    result = original_infer(policy, preprocessor, postprocessor, observation)
    if any(len(a) != 16 for a in result["positions"]):
        raise ValueError("ACT must output 16D actions (right8 + left8)")
    return result


def infer_right_only(policy, preprocessor, postprocessor, observation):
    result = infer_bimanual(policy, preprocessor, postprocessor, observation)
    result["positions"] = [action[:8] for action in result["positions"]]
    return result

if __name__ == "__main__":
    bimanual = os.environ.get("ACT_BIMANUAL") == "1"
    default_checkpoint = ACT_BOTTLE if bimanual else CHECKPOINTS / "act_pick_and_place"
    server.CAMERA_KEY_MAP = {"camera_ceiling": "observation.images.ceiling"}
    server.KNOWN_RESOLUTIONS[1280 * 720 * 3] = (720, 1280) if bimanual else (1280, 720)
    if bimanual:
        server.DEFAULT_SOCKET = "/dev/shm/policy-server-act-bimanual.socket"
    server.infer = infer_bimanual if bimanual else infer_right_only
    with compatible_checkpoint(os.environ.get("ACT_CHECKPOINT", str(default_checkpoint))) as path:
        server.PRETRAINED_PATH = path
        server.main()
