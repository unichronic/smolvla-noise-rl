#!/usr/bin/env python
"""Run one pipeline stage on a GPU machine (a Kaggle session, or any box with lerobot installed).

Called by pipeline/kaggle_entry.py inside Kaggle, but it works anywhere:

  python pipeline/run_stage.py --stage baseline --work /tmp/work --deadline_hours 10

Inputs from earlier stages are folders that hold a ``stage_output.json`` (Kaggle mounts the
output of earlier kernels under /kaggle/input). Every stage writes small results to
``<work>/results/<stage>/`` and returns a status dict; ``finished: false`` means "start another
segment of this stage, it will resume".
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
MARGIN_S = 25 * 60  # stop this long before the deadline, to save and copy outputs


def log(msg: str) -> None:
    print(f"[run_stage {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd: list[str], deadline: float | None = None, log_file: Path | None = None, env=None) -> int:
    """Run a command, tee its output to log_file, kill its process group at the deadline. Returns exit code (-9 on timeout)."""
    log("$ " + " ".join(cmd))
    fh = open(log_file, "a") if log_file else None
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.PIPE,
                         text=True, bufsize=1, start_new_session=True, env=env, cwd=ROOT)
    try:
        p.stdin.write("n\n" * 20)  # LIBERO's first import may ask about a custom data path
        p.stdin.close()
    except BrokenPipeError:
        pass
    timed_out = threading.Event()

    def kill():
        timed_out.set()
        log("deadline reached, stopping the command")
        try:
            os.killpg(p.pid, signal.SIGTERM)
            time.sleep(60)
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    timer = None
    if deadline is not None:
        timer = threading.Timer(max(60.0, deadline - time.time()), kill)
        timer.daemon = True
        timer.start()
    try:
        for line in p.stdout:
            sys.stdout.write(line)
            if fh:
                fh.write(line)
                fh.flush()
        rc = p.wait()
    finally:
        if timer:
            timer.cancel()
        if fh:
            fh.close()
    if timed_out.is_set():
        return -9
    if rc < 0:
        # Killed by a signal before our deadline: on Kaggle/Colab a SIGKILL like this is usually the
        # out-of-memory killer. Report it as a crash (KILLED), never as a clean timeout.
        msg = f"[run_stage] command killed by signal {-rc} before the deadline (often out of memory); {mem_info()}"
        log(msg)
        if log_file:
            with open(log_file, "a") as f:
                f.write(msg + "\n")
        return KILLED
    return rc


KILLED = -1000


def mem_info() -> str:
    try:
        m = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
        return f"RAM available {m['MemAvailable'] / 1e6:.1f} of {m['MemTotal'] / 1e6:.1f} GB"
    except Exception:  # noqa: BLE001
        return "RAM unknown"


def tail(path: Path, n: int = 80) -> str:
    """Last n lines of a log, without the Hub's repeated unauthenticated-request warnings."""
    if not path.exists():
        return ""
    lines = [l for l in path.read_text(errors="replace").splitlines(keepends=True)
             if "unauthenticated requests to the HF Hub" not in l]
    return "".join(lines[-n:])


def latest_checkpoint(train_dir: Path) -> Path | None:
    """Newest checkpoints/<step>/ (Kaggle outputs may drop the 'last' symlink)."""
    ck = train_dir / "checkpoints"
    if not ck.is_dir():
        return None
    steps = [d for d in ck.iterdir() if d.is_dir() and d.name.isdigit()]
    return max(steps, key=lambda d: int(d.name)) if steps else None


def find_train_dir(root: Path) -> Path | None:
    for d in [root, *root.rglob("*")]:
        if d.is_dir() and (d / "checkpoints").is_dir():
            return d
    return None


def dsrl_args(cfg: dict, policy: str, out: Path, mode: str, rename: dict, episodes: int, extra: list[str] = ()) -> list[str]:
    return [PY, "scripts/train_dsrl.py", "--policy_path", policy, "--mode", mode, "--suite", cfg["suite"],
            "--out", str(out), "--amp", "--n_envs", str(cfg["n_envs"]), "--episodes_per_task", str(episodes),
            "--rename_map", json.dumps(rename), *extra]


# ---------------------------------------------------------------- stages

def stage_smoke(cfg, inputs, work, res, deadline):
    info = {"python": sys.version}
    run(["nvidia-smi"], log_file=res / "nvidia_smi.txt")
    code = (
        "import json, torch, lerobot\n"
        "import lerobot.policies  # registers the policy config classes\n"
        "from lerobot.configs.policies import PreTrainedConfig\n"
        "from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata\n"
        "out = {'torch': torch.__version__, 'cuda': torch.cuda.is_available(), 'lerobot': lerobot.__version__}\n"
        "if torch.cuda.is_available(): out['gpu'] = torch.cuda.get_device_name(0)\n"
        f"for p in ['{cfg['sft']['base_policy']}', '{cfg['baseline']['policy']}']:\n"
        "    c = PreTrainedConfig.from_pretrained(p)\n"
        "    out[p] = {'input_features': {k: list(v.shape) for k, v in c.input_features.items()}}\n"
        f"m = LeRobotDatasetMetadata('{cfg['sft']['dataset']}')\n"
        "out['dataset_features'] = {k: v.get('shape') for k, v in m.features.items()}\n"
        "out['dataset_episodes'] = m.total_episodes\n"
        "print('INSPECT ' + json.dumps(out))\n"
    )
    lf = res / "inspect.log"
    rc = run([PY, "-c", code], log_file=lf)
    for line in lf.read_text().splitlines():
        if line.startswith("INSPECT "):
            info.update(json.loads(line[8:]))
    if rc != 0:
        raise RuntimeError("inspect failed:\n" + tail(lf))
    rc = run([PY, "scripts/select_episodes.py", "--suite", cfg["suite"], "--per_task", str(cfg["sft"]["demos_per_task"]),
              "--details", str(res / "sft_episodes.json")], log_file=res / "select_episodes.log")
    info["select_episodes_ok"] = rc == 0
    # A tiny real rollout: 2 episodes of task 0 with the released LIBERO model.
    out = work / "smoke_eval"
    rc = run(dsrl_args(cfg, cfg["baseline"]["policy"], out, "eval_base", {}, 2, ["--task_ids", "0"])
             + ["--n_envs", "2"], deadline, res / "eval.log")
    if rc != 0:
        raise RuntimeError("smoke rollout failed:\n" + tail(res / "eval.log"))
    ev = json.loads((out / "eval_base.json").read_text())
    info["smoke_eval"] = {"success_rate": ev["success_rate"], "per_task": ev["per_task"]}
    (res / "smoke.json").write_text(json.dumps(info, indent=2))
    return {"finished": True, "metrics": info["smoke_eval"]}


def partial_eval(log_path):
    """Rebuild a score from the per-task lines ("[tag] suite/3: 7/20") of an eval cut off by the time limit."""
    import math
    import re
    per = {}
    try:
        text = Path(log_path).read_text(errors="ignore")
    except OSError:
        return None
    for m in re.finditer(r"\[\w+\] (\S+/\d+): (\d+)/(\d+)", text):
        per[m.group(1)] = {"n": int(m.group(3)), "successes": int(m.group(2))}
    n = sum(v["n"] for v in per.values())
    if not n:
        return None
    k = sum(v["successes"] for v in per.values())
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {"success_rate": p, "ci95": [c - h, c + h], "per_task": per, "partial": True, "n": n}


def _eval(cfg, policy, rename, tag, work, res, deadline, mode="eval_base", episodes=None, prep=None):
    out = work / tag
    out.mkdir(parents=True, exist_ok=True)
    if prep:
        prep(out)
    rc = run(dsrl_args(cfg, policy, out, mode, rename, episodes or cfg["eval_episodes_per_task"]), deadline, res / f"{tag}.log")
    name = "eval_base.json" if mode == "eval_base" else "eval_agent.json"
    if rc != 0 or not (out / name).exists():
        partial = partial_eval(res / f"{tag}.log")
        if rc == -9 and partial:  # ran out of time: keep the tasks that finished
            (res / f"{tag}.json").write_text(json.dumps(partial, indent=2))
            return {"finished": True, "metrics": {k: partial[k] for k in ("success_rate", "ci95", "partial", "n")}}
        raise RuntimeError(f"{tag} failed (exit {rc}):\n" + tail(res / f"{tag}.log"))
    shutil.copy(out / name, res / f"{tag}.json")
    s = json.loads((out / name).read_text())
    return {"finished": True, "metrics": {"success_rate": s["success_rate"], "ci95": s["ci95"]}}


def stage_baseline(cfg, inputs, work, res, deadline):
    return _eval(cfg, cfg["baseline"]["policy"], {}, "baseline", work, res, deadline)


def sft_policy_dir(inputs) -> Path:
    td = find_train_dir(Path(inputs["sft"]))
    ck = latest_checkpoint(td) if td else None
    if ck is None:
        raise RuntimeError(f"no SFT checkpoint under {inputs['sft']}")
    return ck / "pretrained_model"


def stage_sft(cfg, inputs, work, res, deadline):
    s = cfg["sft"]
    train_dir = work / "sft"
    lf = res / "train.log"
    if "sft" in inputs:  # resume: copy only the newest checkpoint from the previous segment
        prev = find_train_dir(Path(inputs["sft"]))
        ck = latest_checkpoint(prev) if prev else None
        if ck is None:
            raise RuntimeError("resume requested but no checkpoint in the previous segment")
        dst = train_dir / "checkpoints" / ck.name
        shutil.copytree(ck, dst, dirs_exist_ok=True)
        if int(ck.name) >= s["steps"]:  # the target was lowered below where training already is
            return {"finished": True, "metrics": {"step": int(ck.name), "target_steps": s["steps"]}}
        cmd = [PY, "-m", "lerobot.scripts.lerobot_train", "--resume=true",
               f"--config_path={dst / 'pretrained_model' / 'train_config.json'}", f"--steps={s['steps']}"]
    else:
        ep_file = res / "sft_episodes.json"
        p = subprocess.run([PY, "scripts/select_episodes.py", "--repo_id", s["dataset"], "--suite", cfg["suite"],
                            "--per_task", str(s["demos_per_task"]), "--details", str(ep_file)],
                           capture_output=True, text=True, cwd=ROOT, input="n\n" * 20)
        if p.returncode != 0:
            raise RuntimeError("select_episodes failed:\n" + p.stderr[-3000:])
        (res / "select_episodes.log").write_text(p.stderr[-20000:])
        episodes = json.loads(p.stdout.strip().splitlines()[-1])
        if len(episodes) < s["demos_per_task"]:
            raise RuntimeError(f"only {len(episodes)} demo episodes matched the suite's tasks:\n" + p.stderr[-3000:])
        cmd = [PY, "-m", "lerobot.scripts.lerobot_train",
               f"--policy.path={s['base_policy']}", "--policy.push_to_hub=false",
               f"--policy.empty_cameras={s['empty_cameras']}",
               f"--dataset.repo_id={s['dataset']}", f"--dataset.episodes={json.dumps(episodes)}",
               f"--rename_map={json.dumps(s['rename_map'])}",
               f"--batch_size={s['batch_size']}", f"--steps={s['steps']}", f"--save_freq={s['save_freq']}",
               f"--num_workers={s['num_workers']}",
               f"--output_dir={train_dir}", "--job_name=sft", "--trackio.enable=false"]
        if s.get("mixed_precision", "no") not in ("no", "", None):  # "no" is the default; draccus would read it as False
            cmd.append(f"--accelerator.mixed_precision={s['mixed_precision']}")
    rc = run(cmd, deadline, lf)
    ck = latest_checkpoint(train_dir)
    step = int(ck.name) if ck else 0
    # keep only the newest checkpoint so the next segment downloads less
    if ck:
        for d in (train_dir / "checkpoints").iterdir():
            if d.is_dir() and d.name.isdigit() and d != ck:
                shutil.rmtree(d)
    (res / "train_log_tail.txt").write_text(tail(lf, 200))
    if rc not in (0, -9):
        raise RuntimeError(f"lerobot-train exited {rc}:\n" + tail(lf))
    if ck is None:
        raise RuntimeError("training saved no checkpoint before the deadline; lower save_freq")
    return {"finished": step >= s["steps"], "metrics": {"step": step, "target_steps": s["steps"]}}


def stage_eval_sft(cfg, inputs, work, res, deadline):
    return _eval(cfg, str(sft_policy_dir(inputs)), cfg["sft"]["rename_map"], "eval_sft", work, res, deadline)


def stage_dsrl(cfg, inputs, work, res, deadline, more=False):
    d = dict(cfg["dsrl"])
    if more:  # keep training the finished 200-round agent towards more_iterations
        d["iterations"] = d["more_iterations"]
    out = work / ("dsrl_more" if more else "dsrl")
    out.mkdir(parents=True, exist_ok=True)
    src = (inputs.get("dsrl_more") or inputs.get("dsrl")) if more else inputs.get("dsrl")
    if more and src is None:
        raise RuntimeError("dsrl_more needs the finished dsrl stage's checkpoint")
    if src:
        prev = next(Path(src).rglob("checkpoint.pt"), None)
        if prev is None:  # the previous segment died before its first save: start over rather than stall
            log("no checkpoint.pt in the previous segment; starting RL training from the beginning")
        else:
            shutil.copy(prev, out / "checkpoint.pt")
    lf = res / "train.log"
    # train_dsrl saves and exits every few iterations (its host RAM grows with each rollout); relaunch it,
    # resuming from the checkpoint, until it finishes or this session runs out of time.
    rc, launches, last_progress = 0, 0, None
    while not (out / "train_done.json").exists() and time.time() < deadline - 10 * 60:
        hours = max(0.2, (deadline - time.time() - MARGIN_S) / 3600)
        extra = ["--iterations", str(d["iterations"]), "--warmup_iterations", str(d["warmup_iterations"]),
                 "--updates_per_iter", str(d["updates_per_iter"]), "--batch_size", str(d["batch_size"]),
                 "--eval_every", str(d["eval_every"]), "--iters_per_process", str(d.get("iters_per_process", 0)),
                 "--max_hours", f"{hours:.2f}"]
        rc = run(dsrl_args(cfg, str(sft_policy_dir(inputs)), out, "train", cfg["sft"]["rename_map"],
                           d["eval_episodes_per_task"], extra), deadline + MARGIN_S / 2, lf)
        launches += 1
        if rc != 0:
            break
        progress = len(json.loads((out / "history.json").read_text())) if (out / "history.json").exists() else None
        if progress == last_progress:  # exited cleanly without saving anything new: don't spin
            log("train_dsrl exited without new progress; stopping this segment")
            break
        last_progress = progress
    log(f"train_dsrl launched {launches} times, last exit {rc}")
    for f in out.glob("*.json"):
        shutil.copy(f, res / f.name)
    (res / "train_log_tail.txt").write_text(tail(lf, 200))
    hist = json.loads((out / "history.json").read_text()) if (out / "history.json").exists() else []
    it = max([h["iteration"] for h in hist], default=-1) + 1
    saved = (out / "checkpoint.pt").exists()
    if rc == KILLED and not (saved and it > 0):
        raise RuntimeError("train_dsrl was killed before saving any progress (often out of memory):\n" + tail(lf))
    if rc not in (0, -9, KILLED):
        raise RuntimeError(f"train_dsrl exited {rc}:\n" + tail(lf))
    if not saved and not (out / "train_done.json").exists():
        raise RuntimeError(f"train_dsrl exited {rc} without saving a checkpoint:\n" + tail(lf))
    evals = [h for h in hist if "eval_success" in h]
    return {"finished": (out / "train_done.json").exists(),
            "metrics": {"iteration": it, "target_iterations": d["iterations"],
                        "last_eval": evals[-1] if evals else None}}


def stage_final_eval(cfg, inputs, work, res, deadline, more=False):
    src = "dsrl_more" if more else "dsrl"
    ck = next(Path(inputs[src]).rglob("checkpoint.pt"), None)
    if ck is None:
        raise RuntimeError(f"no {src} checkpoint.pt found")
    return _eval(cfg, str(sft_policy_dir(inputs)), cfg["sft"]["rename_map"], "final_eval_more" if more else "final_eval",
                 work, res, deadline, mode="eval_agent", prep=lambda out: shutil.copy(ck, out / "checkpoint.pt"))


def stage_dsrl_more(cfg, inputs, work, res, deadline):
    return stage_dsrl(cfg, inputs, work, res, deadline, more=True)


def stage_final_eval_more(cfg, inputs, work, res, deadline):
    return stage_final_eval(cfg, inputs, work, res, deadline, more=True)


def stage_videos(cfg, inputs, work, res, deadline):
    """Replay chosen evaluation episodes (scripts/video_spec.json) on video with the 200-round agent, then make GIFs."""
    ck = next(Path(inputs["dsrl"]).rglob("checkpoint.pt"), None)
    if ck is None:
        raise RuntimeError("no dsrl checkpoint.pt found")
    out = work / "videos"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(ck, out / "checkpoint.pt")
    lf = res / "videos.log"
    rc = run(dsrl_args(cfg, str(sft_policy_dir(inputs)), out, "record", cfg["sft"]["rename_map"], 1,
                       ["--record_spec", str(ROOT / "scripts" / "video_spec.json")]), deadline, lf)
    vids = out / "videos"
    man = json.loads((vids / "manifest.json").read_text()) if (vids / "manifest.json").exists() else []
    if not man:
        raise RuntimeError(f"recording made no clips (exit {rc}):\n" + tail(lf))
    if run([PY, "scripts/make_gifs.py", "--videos", str(vids)], deadline, res / "gifs.log") != 0:
        log("GIF step failed; keeping the MP4s:\n" + tail(res / "gifs.log"))
    for f in vids.iterdir():
        if f.suffix in (".mp4", ".gif", ".json"):
            shutil.copy(f, res / f.name)
    return {"finished": True,  # partial videos are still worth keeping
            "metrics": {"clips": len(man), "successes": sum(m["success"] for m in man), "exit": rc}}


STAGES = {f.__name__[6:]: f for f in [stage_smoke, stage_baseline, stage_sft, stage_eval_sft, stage_dsrl, stage_final_eval,
                                          stage_dsrl_more, stage_final_eval_more, stage_videos]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=sorted(STAGES))
    p.add_argument("--segment", type=int, default=0)
    p.add_argument("--work", default="/kaggle/working")
    p.add_argument("--inputs", default="{}", help="JSON: stage name -> folder with that stage's earlier output")
    p.add_argument("--config", default=str(ROOT / "pipeline" / "config.json"))
    p.add_argument("--deadline_hours", type=float, default=11.0)
    args = p.parse_args()

    start = time.time()
    deadline = start + args.deadline_hours * 3600 - MARGIN_S
    cfg = json.loads(Path(args.config).read_text())
    work = Path(args.work)
    res = work / "results" / args.stage
    res.mkdir(parents=True, exist_ok=True)
    inputs = json.loads(args.inputs)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

    status = {"stage": args.stage, "segment": args.segment, "started": start}
    try:
        status.update(STAGES[args.stage](cfg, inputs, work, res, deadline))
        status["ok"] = True
    except Exception as e:  # noqa: BLE001 - every failure is reported back to the orchestrator
        status.update({"ok": False, "finished": False, "error": str(e)[-4000:]})
        log(f"stage failed: {e}")
    status["hours"] = round((time.time() - start) / 3600, 2)
    (work / "status.json").write_text(json.dumps(status, indent=2))
    (res / f"status_seg{args.segment}.json").write_text(json.dumps(status, indent=2))
    (work / "stage_output.json").write_text(json.dumps({"stage": args.stage, "segment": args.segment}))
    sys.exit(0 if status["ok"] else 1)


if __name__ == "__main__":
    main()
