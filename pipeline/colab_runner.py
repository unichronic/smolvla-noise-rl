"""Run one one-shot pipeline stage (eval_sft or final_eval) on a free Google Colab GPU.

scripts/make_colab_notebook.py wraps this file, with the repo bundled in, into a notebook. The notebook:
1. checks that the Colab runtime has a GPU,
2. reads your Kaggle credentials from Colab secrets (never printed),
3. unpacks the bundled repo and installs lerobot (a Python 3.12 venv if Colab's Python is older),
4. downloads the inputs it needs from your finished Kaggle kernels,
5. runs pipeline/run_stage.py exactly as a Kaggle kernel would,
6. uploads the results to a private Kaggle dataset, where the GitHub orchestrator picks them up on its
   next check and marks the stage done.

Keep the Colab tab open until the last cell prints "Uploaded".
"""

import base64
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

BUNDLE = "__BUNDLE__"
KAGGLE_USER = "__KAGGLE_USER__"
KERNEL_PREFIX = "__KERNEL_PREFIX__"
DATASET = "vla-rl-colab-results"

# Which earlier stages each Colab-able stage reads, and which files of their kernel output it needs.
NEEDS = {
    "eval_sft": {"sft": r"((^|/)status\.json|(^|/)stage_output\.json|checkpoints/\d+/pretrained_model/.*)$"},
    "final_eval": {
        "sft": r"((^|/)status\.json|(^|/)stage_output\.json|checkpoints/\d+/pretrained_model/.*)$",
        "dsrl": r"((^|/)status\.json|(^|/)stage_output\.json|checkpoint\.pt)$",
    },
}

ROOT = Path("/content")
CODE = ROOT / "vla-code"
WORK = ROOT / "work"
INPUTS = ROOT / "inputs"
START = time.time()


def log(msg):
    print(f"[colab {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sh(cmd, check=True):
    log("$ " + (cmd if isinstance(cmd, str) else " ".join(cmd)))
    p = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True)
    if check and p.returncode != 0:
        print(p.stdout[-3000:], p.stderr[-3000:])
        raise RuntimeError(f"command failed ({p.returncode})")
    return p


def check_gpu():
    p = sh("nvidia-smi", check=False)
    if p.returncode != 0:
        raise SystemExit("No GPU. In Colab choose Runtime > Change runtime type > T4 GPU, then run this cell again.")
    log(p.stdout.splitlines()[9] if len(p.stdout.splitlines()) > 9 else "GPU found")


def kaggle_api():
    """Authenticate with the secrets named in the notebook's instructions. Values are never printed."""
    from google.colab import userdata  # type: ignore

    def secret(name):
        try:
            return userdata.get(name)
        except Exception:  # noqa: BLE001 - missing secret or notebook access not granted
            return None

    token, key = secret("KAGGLE_API_TOKEN"), secret("KAGGLE_KEY")
    if not (token or key):
        raise SystemExit("Add a Colab secret named KAGGLE_API_TOKEN (or KAGGLE_KEY), turn on notebook access, "
                         "and run this cell again.")
    os.environ["KAGGLE_USERNAME"] = secret("KAGGLE_USERNAME") or KAGGLE_USER
    if token:
        os.environ["KAGGLE_API_TOKEN"] = token
    if key:
        os.environ["KAGGLE_KEY"] = key
    sh([sys.executable, "-m", "pip", "install", "-q", "kaggle>=2.0,<3", "six"])
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    return api, os.environ["KAGGLE_USERNAME"]


def download(api, kernel, dest, pattern):
    dest.mkdir(parents=True, exist_ok=True)
    token = None
    for _ in range(100):
        r = api.kernels_output(kernel, str(dest), file_pattern=pattern, force=True, quiet=True,
                               page_token=token, page_size=100)
        token = r[1] if isinstance(r, tuple) and len(r) > 1 else None
        if not token:
            break


def finished_kernel(api, user, stage, tmp):
    """Newest kernel of `stage` (any run, segment or retry) whose status.json says finished."""
    found = []
    for k in api.kernels_list(user=user, search=f"{KERNEL_PREFIX}-", page_size=100) or []:
        ref = getattr(k, "ref", "") or ""
        if re.search(rf"/{re.escape(KERNEL_PREFIX)}-r\d+-{stage}-s\d+(-t\d+)?$", ref):
            found.append(ref)

    def order(ref):
        m = re.search(r"-r(\d+)-.*-s(\d+)(?:-t(\d+))?$", ref)
        return tuple(int(x or 0) for x in m.groups())

    for ref in sorted(found, key=order, reverse=True):
        d = tmp / ref.replace("/", "__")
        download(api, ref, d, r"(^|/)status\.json$")
        st = next(d.rglob("status.json"), None)
        if st and json.loads(st.read_text()).get("finished"):
            return ref
    raise SystemExit(f"No finished {stage} kernel found on Kaggle yet.")


def python_env():
    req = str(CODE / "requirements.txt")
    sh("apt-get install -y -q libegl1 libgl1 libglib2.0-0 ffmpeg > /dev/null 2>&1 || true", check=False)
    if sys.version_info >= (3, 12):
        sh([sys.executable, "-m", "pip", "install", "-q", "-r", req])
        return sys.executable
    log(f"Colab Python is {sys.version.split()[0]}; lerobot needs 3.12, so making a uv venv (a few minutes)")
    sh([sys.executable, "-m", "pip", "install", "-q", "uv"])
    venv = ROOT / "venv"
    sh([sys.executable, "-m", "uv", "venv", "--python", "3.12", str(venv)])
    py = str(venv / "bin" / "python")
    m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", sh("nvidia-smi", check=False).stdout)
    ver = int(m.group(1)) * 10 + int(m.group(2)) if m else 0
    tag = next((t for need, t in [(130, "cu130"), (128, "cu128"), (126, "cu126"), (118, "cu118")] if ver >= need), None)
    if tag:
        sh([sys.executable, "-m", "uv", "pip", "install", "--python", py, "--index-url",
            f"https://download.pytorch.org/whl/{tag}", "torch>=2.7,<2.16", "torchvision>=0.22,<0.30"])
    sh([sys.executable, "-m", "uv", "pip", "install", "--python", py, "-r", req])
    return py


def upload(api, user, stage, status, inputs_used):
    out = ROOT / "upload"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    with tarfile.open(out / "results.tar.gz", "w:gz") as t:
        t.add(WORK / "results" / stage, arcname=f"results/{stage}")
    (out / "colab_status.json").write_text(json.dumps(
        {**status, "inputs": inputs_used, "where": "colab", "uploaded": time.time()}, indent=2))
    (out / "dataset-metadata.json").write_text(json.dumps(
        {"title": "vla-rl colab results", "id": f"{user}/{DATASET}", "licenses": [{"name": "CC0-1.0"}]}))
    try:
        api.dataset_status(f"{user}/{DATASET}")
        exists = True
    except Exception:  # noqa: BLE001
        exists = False
    if exists:
        api.dataset_create_version(str(out), version_notes=f"{stage} from Colab", quiet=True)
    else:
        api.dataset_create_new(str(out), public=False, quiet=True)
    log(f"Uploaded {stage} results to the private Kaggle dataset {user}/{DATASET}.")


def run(stage="eval_sft", deadline_hours=8.0):
    if stage not in NEEDS:
        raise SystemExit(f"Colab can run {sorted(NEEDS)}, not {stage}.")
    check_gpu()
    api, user = kaggle_api()
    shutil.rmtree(CODE, ignore_errors=True)
    CODE.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE)), mode="r:gz") as t:
        t.extractall(CODE)
    py = python_env()

    inputs, used = {}, {}
    for need, pattern in NEEDS[stage].items():
        kernel = finished_kernel(api, user, need, ROOT / "probe")
        d = INPUTS / need
        shutil.rmtree(d, ignore_errors=True)
        log(f"Downloading {need} from {kernel}")
        download(api, kernel, d, pattern)
        inputs[need], used[need] = str(d), kernel

    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True)
    left = deadline_hours - (time.time() - START) / 3600
    env = dict(os.environ, MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", PYTHONUNBUFFERED="1",
               TOKENIZERS_PARALLELISM="false")
    cmd = [py, str(CODE / "pipeline" / "run_stage.py"), "--stage", stage, "--segment", "0", "--work", str(WORK),
           "--inputs", json.dumps(inputs), "--deadline_hours", f"{left:.3f}"]
    log(f"Running {stage}. This takes a few hours; keep this tab open.")
    subprocess.call(cmd, env=env, cwd=CODE)
    status = json.loads((WORK / "status.json").read_text())
    log("status: " + json.dumps({k: status.get(k) for k in ("ok", "finished", "metrics", "error")})[:1500])
    if not (status.get("ok") and status.get("finished")):
        raise SystemExit(f"{stage} did not finish; nothing uploaded.")
    upload(api, user, stage, status, used)
