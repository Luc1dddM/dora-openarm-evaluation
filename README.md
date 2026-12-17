# OpenArm ACT inference with Dora

Run an ACT policy on [OpenArm](https://openarm.dev/) with [Dora](https://dora-rs.ai/) and LeRobot. For a first run without hardware, use [MuJoCo](#run-in-mujoco). For a physical pedestal robot, choose the mode matching your training data.

| Mode | Checkpoint | Inputs and motion |
| --- | --- | --- |
| MuJoCo | Downloaded automatically from Hugging Face | Five simulated cameras and two simulated arms |
| ACT Bottle | Download manually | Landscape ceiling image and live state from both arms. ACT controls both arms. |
| ACT Pick & Place | Download manually | Portrait-resized ceiling image, live right state and fixed left training mean. ACT controls the right arm. |

**Arm Start moves both physical arms in either hardware mode.** The right-only setting applies to ACT predictions.

## Install

Use Linux with Bash, Git, [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.12. The server and Dora communicate through a Unix socket in `/dev/shm` on the same machine. Run commands from the repository root in every terminal.

```bash
git clone --recurse-submodules https://github.com/Luc1dddM/dora-openarm-evaluation.git
cd dora-openarm-evaluation
```

If you already cloned without submodules, run `git submodule update --init --recursive`. On a fresh checkout, apply the two patches once. They preserve observation timestamps and allow the executor to send paired arm commands.

```bash
git apply --check patches/*.patch && git apply patches/*.patch
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python dora-rs-cli==1.0.1 dora-rs==1.0.1 \
  numpy pyarrow pyyaml opencv-python \
  -e nodes/dora-openarm-actions-executor -e nodes/dora-openarm-local-policy-server

uv venv .venv_server --python 3.12
uv pip install --python .venv_server/bin/python lerobot==0.6.1 pyarrow pyyaml
```

The server selects CUDA when available and falls back to CPU on Linux. Check GPU detection with `.venv_server/bin/python -c 'import torch; print(torch.cuda.is_available())'`. Slow inference can cause the hardware controller to pause.

## Run in MuJoCo

Use a graphical desktop for the viewer. The first server launch downloads [the cube policy](https://huggingface.co/enactic/act-openarm-2-cell-pick_up_cube_mujoco) to the Hugging Face cache. This mode needs no manual checkpoint.

**Terminal A** — wait for `Listening on /dev/shm/policy-server.socket`.

```bash
.venv_server/bin/python -u src/local_policy_server.py /dev/shm/policy-server.socket
```

**Terminal B** — build once, then run the simulation.

```bash
source .venv/bin/activate
dora build dataflow-local-inference.yaml --uv
dora run dataflow-local-inference.yaml --uv
```

Stop the simulation with Ctrl+C, then stop the server in Terminal A.

<details>
<summary>Docker alternative for simulation</summary>

With Docker available and the Dora environment active, run the following from the repository root.

```bash
docker build -t openarm-inference-image-lerobot:latest .
dora build dataflow-docker-inference.yaml --uv
dora run dataflow-docker-inference.yaml --uv
```

</details>

## Prepare a real-robot checkpoint

Download the complete LeRobot ACT export for your chosen task from your model provider. Weights are excluded from Git. Extract the archive and put the **contents** of the exported model folder in the matching directory below.

| Mode | Default directory relative to the repository root |
| --- | --- |
| Both arms | `checkpoints/act_bottle/drive-download-20261215T024846Z-1-001/` |
| Right arm | `checkpoints/act_pick_and_place/` |

For example, if the Bottle ZIP contains the files directly at its root, use the following commands. Adjust the ZIP location as needed.

```bash
dest=checkpoints/act_bottle/drive-download-20261215T024846Z-1-001
mkdir -p "$dest"
unzip ~/Downloads/drive-download-20261215T024846Z-1-001.zip -d "$dest"
ls -lh "$dest"
```

Each model directory should look like this. Keep the processor files and their matching weights together.

```text
config.json
model.safetensors
policy_preprocessor.json
policy_preprocessor_step_3_normalizer_processor.safetensors
policy_postprocessor.json
policy_postprocessor_step_0_unnormalizer_processor.safetensors
train_config.json  (optional)
```

If extraction creates an extra folder such as `pretrained_model/`, point Terminal A directly at the folder containing `config.json` with `export ACT_CHECKPOINT=/absolute/path/to/pretrained_model`. Run `unset ACT_CHECKPOINT` to restore the defaults before switching modes. Both policies must accept 16 state values and predict 16 action values in right-then-left order. The bundled `act_left_state_anchor.npy` is specific to the right-only training data.

## Prepare the hardware environment

The dataflows look for a separate driver environment at `../dora-openarm-data-collection/.venv`. Reuse a compatible environment if you already have one. Otherwise, create it from the evaluation repository root. No second checkout is required.

```bash
driver=../dora-openarm-data-collection/.venv
uv venv "$driver" --python 3.12
uv pip install --python "$driver/bin/python" dora-rs==1.0.1 openarm-driver==0.5.1 \
  opencv-video-capture==0.5.0 -e nodes/dora-openarm
test -f "$driver/lib/python3.12/site-packages/openarm_driver/configs/openarm_pedestal.yaml"
```

Verify the pedestal configuration, calibration and CAN interfaces for your robot. Set `CAPTURE_PATH` in the selected hardware YAML to your ceiling camera (default `/dev/video6`). Both modes require 1280 × 720 JPEG frames. The observer handles the right-only resize.

### Offline checks

These tests read the pedestal configuration and use simulated inputs. They require no checkpoint or connected robot. The UI test opens a temporary localhost port.

```bash
.venv/bin/python -m unittest -v test_act_right_velocity_tracker test_act_real_bimanual_offline
.venv_server/bin/python -m unittest -v test_act_real_right_offline
.venv/bin/dora validate --offline dataflow-act-real-bimanual.yaml
.venv/bin/dora validate --offline dataflow-act-real-right.yaml
```

## Run on a physical robot

Read the [OpenArm safety guide](https://docs.openarm.dev/getting-started/safety-guide/) first. Keep the physical emergency stop within reach, clear both arms' workspaces and verify both drivers are stopped before starting a session. Offline checks cannot establish collision clearance or validate model behavior.

Choose **one** pair of commands. Start Terminal A first and wait for `Listening on` before starting Terminal B. The server alone loads the model without starting the drivers.

### ACT Bottle — both arms

```bash
# Terminal A
ACT_BIMANUAL=1 .venv_server/bin/python -u act_right_policy_server.py
```

```bash
# Terminal B
ARM_IO_ENABLED=1 .venv/bin/dora run dataflow-act-real-bimanual.yaml --uv
```

### ACT Pick & Place — right arm

```bash
# Terminal A
ACT_BIMANUAL=0 .venv_server/bin/python -u act_right_policy_server.py /dev/shm/policy-server-act-right.socket
```

```bash
# Terminal B
ARM_IO_ENABLED=1 .venv/bin/dora run dataflow-act-real-right.yaml --uv
```

### Start and stop a session

1. Open [the local operator UI](http://127.0.0.1:8765/) on the robot computer. Verify camera and driver status.
2. Click **Arm Start** only when both arms can move to their home poses. Wait for **READY**.
3. Click **Enable ACT** to start policy control. Monitor the robot throughout the run.
4. **Pause** stops new targets. Motors can still hold torque. **Stop** can move both arms through a configured trajectory. Neither control replaces the emergency stop.
5. Follow the robot shutdown procedure and verify both drivers are stopped before pressing Ctrl+C in Terminal B and then Terminal A. Never restart nodes while motors are active.

If the UI reports stale feedback or a tracking fault, inspect the reported cause before re-enabling. If the server cannot find the model, check for nested directories and broken symlinks with `ls -lL` in the checkpoint directory. If the client cannot connect, compare the server's socket with `SOCKET` in the selected YAML.

## License and conduct

Based on [Enactic's OpenArm evaluation project](https://github.com/enactic/dora-openarm-evaluation). Licensed under [Apache 2.0](LICENSE). Copyright 2026 Enactic, Inc.

See the [Code of Conduct](CODE_OF_CONDUCT.md).
