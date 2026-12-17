"""Kaggle kernel entry point. build_kernel.py fills in the four values below and bundles the repo.

Runs on Kaggle's own Python with only the standard library:
1. unpack the bundled repo (the repo is private, so the kernel can't git clone it),
2. get a Python >= 3.12 environment with lerobot (Kaggle's own if new enough, else a uv venv
   with a torch build that matches the GPU driver),
3. find the outputs of earlier kernels under /kaggle/input (each has a stage_output.json),
4. run pipeline/run_stage.py, which writes /kaggle/working/status.json for the orchestrator.

No secrets are needed here: models and datasets are public on the Hugging Face Hub, and the
results travel back through the kernel's output, which the GitHub workflow downloads.
"""

import base64
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path

STAGE = "__STAGE__"
SEGMENT = int("__SEGMENT__")
BUDGET_HOURS = float("__BUDGET_HOURS__")
BUNDLE = "__BUNDLE__"

START = time.time()
WORK = Path("/kaggle/working")
CODE = Path("/kaggle/temp/vla-code") if Path("/kaggle/temp").exists() else Path("/tmp/vla-code")
RES = WORK / "results" / STAGE
LOG = RES / f"entry_seg{SEGMENT}.log"


def log(msg):
    line = f"[entry {time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def sh(cmd, check=True, **kw):
    log("$ " + (cmd if isinstance(cmd, str) else " ".join(cmd)))
    p = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, **kw)
    with open(LOG, "a") as f:
        f.write(p.stdout[-20000:] + p.stderr[-20000:])
    if check and p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {cmd}\n{p.stderr[-3000:]}")
    return p


def fail(msg):
    status = {"stage": STAGE, "segment": SEGMENT, "ok": False, "finished": False, "error": msg[-4000:],
              "hours": round((time.time() - START) / 3600, 2), "where": "entry"}
    (WORK / "status.json").write_text(json.dumps(status, indent=2))
    (WORK / "stage_output.json").write_text(json.dumps({"stage": STAGE, "segment": SEGMENT}))
    log("FAILED: " + msg)
    # Exit 0 so Kaggle keeps the output: the orchestrator reads the failure from status.json.
    sys.exit(0)


def torch_index_for_driver():
    """Pick a PyTorch wheel index the installed driver can run."""
    p = sh("nvidia-smi", check=False)
    m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", p.stdout)
    if not m:
        return None
    ver = int(m.group(1)) * 10 + int(m.group(2))
    for need, tag in [(130, "cu130"), (128, "cu128"), (126, "cu126"), (118, "cu118")]:
        if ver >= need:
            return f"https://download.pytorch.org/whl/{tag}"
    return None


def python_env():
    """Return a python executable with lerobot installed."""
    req = str(CODE / "requirements.txt")
    sh("apt-get install -y -q libegl1 libgl1 libglib2.0-0 ffmpeg > /dev/null 2>&1 || true", check=False)
    if sys.version_info >= (3, 12):
        sh([sys.executable, "-m", "pip", "install", "-q", "-r", req])
        return sys.executable
    log(f"Kaggle Python is {sys.version.split()[0]}; lerobot 0.7.1 needs 3.12, so making a uv venv")
    sh([sys.executable, "-m", "pip", "install", "-q", "uv"])
    venv = Path("/kaggle/temp/venv") if Path("/kaggle/temp").exists() else Path("/tmp/venv")
    sh([sys.executable, "-m", "uv", "venv", "--python", "3.12", str(venv)])
    py = str(venv / "bin" / "python")
    idx = torch_index_for_driver()
    if idx:
        sh([sys.executable, "-m", "uv", "pip", "install", "--python", py, "--index-url", idx,
            "torch>=2.7,<2.16", "torchvision>=0.22,<0.30"])
    sh([sys.executable, "-m", "uv", "pip", "install", "--python", py, "-r", req])
    return py


def find_inputs():
    """Map stage name -> folder, from the stage_output.json files of mounted earlier kernels."""
    found = {}
    root = Path("/kaggle/input")
    if root.exists():
        for marker in root.rglob("stage_output.json"):
            try:
                found[json.loads(marker.read_text())["stage"]] = str(marker.parent)
            except Exception:  # noqa: BLE001
                pass
    return found


def main():
    RES.mkdir(parents=True, exist_ok=True)
    try:
        CODE.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE)), mode="r:gz") as t:
            t.extractall(CODE, filter="data") if sys.version_info >= (3, 12) else t.extractall(CODE)
        py = python_env()
    except Exception as e:  # noqa: BLE001
        fail(f"setup failed: {e}")
    inputs = find_inputs()
    log(f"inputs: {inputs}")
    left = BUDGET_HOURS - (time.time() - START) / 3600
    env = dict(os.environ, MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", PYTHONUNBUFFERED="1",
               TOKENIZERS_PARALLELISM="false")
    cmd = [py, str(CODE / "pipeline" / "run_stage.py"), "--stage", STAGE, "--segment", str(SEGMENT),
           "--work", str(WORK), "--inputs", json.dumps(inputs), "--deadline_hours", f"{left:.3f}"]
    log("$ " + " ".join(cmd))
    rc = subprocess.call(cmd, env=env, cwd=CODE)
    if not (WORK / "status.json").exists():
        fail(f"run_stage exited {rc} without writing status.json")
    log(f"done, exit {rc}")


main()
