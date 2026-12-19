#!/usr/bin/env python
"""Drive the Kaggle pipeline from GitHub Actions, one short "tick" at a time.

Each tick (hourly cron, or a manual run) reads pipeline/state.json and does at most one thing:
- if a kernel is running, check it; when it finishes, download its small results into results/,
- push the next segment of a resumable stage (it continues from the previous kernel's output),
- or push the next stage in the queue once the weekly GPU quota allows it.
The workflow then commits state.json and results/ back to the repo.

  python pipeline/orchestrator.py start                 # queue every stage (new run)
  python pipeline/orchestrator.py start --stages sft,eval_sft
  python pipeline/orchestrator.py tick
  python pipeline/orchestrator.py pause | resume | status

Credentials come from the environment (GitHub secrets): KAGGLE_USERNAME plus KAGGLE_API_TOKEN
(or the older KAGGLE_KEY). Nothing here ever prints them.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "pipeline" / "state.json"
CONFIG = ROOT / "pipeline" / "config.json"
RESULTS = ROOT / "results"
BUNDLE_PATHS = ["vla_rl", "scripts", "pipeline/run_stage.py", "pipeline/config.json", "requirements.txt"]
RUNNING = {"QUEUED", "RUNNING", "NEW_SCRIPT", "CANCEL_REQUESTED"}
COLAB_DATASET = "vla-rl-colab-results"  # pipeline/colab_runner.py uploads here
OUTPUT_PATTERN = r"(status\.json|stage_output\.json|results/.*|\.json|\.txt|\.log)$"


def now() -> float:
    return time.time()


def iso(t: float) -> str:
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


# ---------------------------------------------------------------- Kaggle access

class KaggleClient:
    """Thin wrapper so tests can swap in a fake."""

    def __init__(self):
        for k in ("KAGGLE_API_TOKEN", "KAGGLE_KEY", "KAGGLE_USERNAME"):
            if os.environ.get(k) == "":  # an unset GitHub secret arrives as an empty string
                del os.environ[k]
        from kaggle.api.kaggle_api_extended import KaggleApi

        self.api = KaggleApi()
        self.api.authenticate()
        self.user = os.environ.get("KAGGLE_USERNAME") or self.api.get_config_value("username")
        if not self.user:
            raise SystemExit("Set the KAGGLE_USERNAME secret: kernel ids need your Kaggle user name.")

    def push(self, folder: str, timeout_s: int, accelerator: str) -> str | None:
        r = self.api.kernels_push(folder, timeout=str(timeout_s), acc=accelerator)
        if r is None:
            return "push returned nothing"
        if getattr(r, "error", None):
            return str(r.error)
        bad = getattr(r, "invalidKernelSources", None) or getattr(r, "invalid_kernel_sources", None)
        if bad:
            return f"Kaggle did not accept these kernel sources: {bad}"
        return None

    def status(self, kernel: str) -> tuple[str, str]:
        r = self.api.kernels_status(kernel)
        st = getattr(r.status, "name", str(r.status)).split(".")[-1].upper()
        return st, (getattr(r, "failure_message", "") or "")

    def output(self, kernel: str, path: str) -> None:
        # kernels_output returns one page of the output listing per call; walk every page.
        token = None
        for _ in range(100):
            r = self.api.kernels_output(kernel, path, file_pattern=OUTPUT_PATTERN, force=True, quiet=True,
                                        page_token=token, page_size=100)
            token = r[1] if isinstance(r, tuple) and len(r) > 1 else None
            if not token:
                break

    def colab_results(self, path: str) -> bool:
        """Download the private dataset a Colab run uploads its results to. False if there is none."""
        try:
            self.api.dataset_download_files(f"{self.user}/{COLAB_DATASET}", path=path, force=True, quiet=True,
                                            unzip=True)
            return True
        except Exception as e:  # noqa: BLE001 - no Colab run yet is the normal case
            print(f"no Colab results: {str(e)[:200]}")
            return False

    def gpu_hours_left(self) -> tuple[float | None, float | None]:
        """(hours left this week, refresh time as unix seconds). (None, None) if the quota can't be read."""
        try:
            q = self.api.quota_view()
            g = q.gpu_quota
            left = (g.total_time_allowed.total_seconds() - g.time_used.total_seconds()) / 3600
            ref = q.quota_refresh_time
            if ref is not None and ref.utcoffset() is None:
                ref = ref.replace(tzinfo=timezone.utc)
            return left, (ref.timestamp() if ref else None)
        except Exception:  # noqa: BLE001 - quota is advisory; Kaggle refuses the push anyway if it's out
            return None, None


# ---------------------------------------------------------------- state

def load_state() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"run": 0, "paused": False, "pause_reason": "", "queue": [], "current": None, "done": {},
            "wait_until": None, "log": []}


def save_state(state: dict) -> None:
    state["log"] = state["log"][-60:]
    STATE.write_text(json.dumps(state, indent=2) + "\n")


def note(state: dict, msg: str) -> str:
    state["log"].append({"t": iso(now()), "msg": msg})
    print(msg)
    return msg


def stage_cfg(cfg: dict, name: str) -> dict:
    for s in cfg["stages"]:
        if s["name"] == name:
            return s
    raise KeyError(name)


# ---------------------------------------------------------------- kernel building

def bundle_b64() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for rel in BUNDLE_PATHS:
            p = ROOT / rel
            if p.exists():
                t.add(p, arcname=rel, filter=lambda ti: None if "__pycache__" in ti.name else ti)
    return base64.b64encode(buf.getvalue()).decode()


def code_hash() -> str:
    """Hash of the code a kernel runs (file contents only, so a fresh checkout hashes the same)."""
    h = hashlib.sha256()
    for rel in BUNDLE_PATHS:
        p = ROOT / rel
        files = sorted(f for f in p.rglob("*") if f.is_file() and "__pycache__" not in f.parts) if p.is_dir() else [p]
        for f in files:
            if f.exists():
                h.update(str(f.relative_to(ROOT)).encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()[:16]


def slug_for(cfg: dict, run: int, stage: str, segment: int, retry: int) -> str:
    s = f"{cfg['kernel_prefix']}-r{run}-{stage}-s{segment}" + (f"-t{retry}" if retry else "")
    return re.sub(r"[^a-z0-9-]", "-", s.lower())


def build_kernel(folder: Path, user: str, slug: str, stage: str, segment: int, budget_h: float, sources: list[str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    entry = (ROOT / "pipeline" / "kaggle_entry.py").read_text()
    entry = (entry.replace('"__STAGE__"', json.dumps(stage))
             .replace('"__SEGMENT__"', json.dumps(str(segment)))
             .replace('"__BUDGET_HOURS__"', json.dumps(f"{budget_h:.2f}"))
             .replace('"__BUNDLE__"', json.dumps(bundle_b64())))
    (folder / "entry.py").write_text(entry)
    meta = {
        "id": f"{user}/{slug}", "title": slug, "code_file": "entry.py", "language": "python",
        "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_tpu": "false",
        "enable_internet": "true", "dataset_sources": [], "competition_sources": [],
        "kernel_sources": sources, "model_sources": [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))


# ---------------------------------------------------------------- the state machine

def push_segment(state, cfg, client, stage: str, segment: int, retry: int, prev_kernel: str | None) -> str:
    sc = stage_cfg(cfg, stage)
    left, refresh = client.gpu_hours_left()
    need = cfg["min_quota_hours"] if sc["resumable"] else sc["est_hours"] + 0.3
    if left is not None and left < need and sc.get("optional"):
        # Optional extra work runs only on GPU time left over this week; it never waits for a reset.
        if prev_kernel:  # stopped partway: keep the progress so far as this stage's result
            state["done"][stage] = {"kernel": prev_kernel, "finished_at": iso(now()), "segments": segment,
                                    "metrics": {"stopped": "weekly GPU time used up"}}
            state["current"] = None
            note(state, f"{stage} stopped at the weekly GPU limit ({left:.1f} h left); keeping its progress.")
        else:
            dropped = [n for n in state["queue"] if n == stage or stage in stage_cfg(cfg, n)["needs"]]
            state["queue"] = [n for n in state["queue"] if n not in dropped]
            state["current"] = None
            note(state, f"Skipped {', '.join(dropped)}: only {left:.1f} h of GPU time left this week.")
        return _next(state, cfg, client)
    if left is not None and left < need:
        state["wait_until"] = refresh or now() + 6 * 3600
        return note(state, f"Waiting for GPU quota: {left:.1f} h left this week, {stage} needs {need:.1f} h. "
                           f"Trying again after {iso(state['wait_until'])}.")
    budget = cfg["segment_hours"] if left is None else min(cfg["segment_hours"], left - 0.3)
    if not sc["resumable"]:  # one-shot stages get a cap near their estimate, so a hang can't burn a whole session
        budget = min(budget, max(1.0, 2 * sc["est_hours"]))
    sources = [state["done"][n]["kernel"] for n in sc["needs"] if state["done"][n].get("kernel")]
    if prev_kernel:
        sources.append(prev_kernel)
    slug = slug_for(cfg, state["run"], stage, segment, retry)
    kernel = f"{client.user}/{slug}"
    with tempfile.TemporaryDirectory() as d:
        build_kernel(Path(d), client.user, slug, stage, segment, budget, sources)
        err = client.push(d, int(min(12 * 3600, budget * 3600 + 900)), cfg["accelerator"])
    if err:
        state["paused"] = True
        state["pause_reason"] = f"Kaggle refused to start {kernel}: {err}"
        return note(state, state["pause_reason"])
    state["current"] = {"stage": stage, "segment": segment, "retry": retry, "kernel": kernel,
                        "sources": sources, "pushed_at": now(), "budget_hours": round(budget, 2),
                        "code": code_hash()}
    state["wait_until"] = None
    return note(state, f"Started {stage} segment {segment} on Kaggle ({kernel}, up to {budget:.1f} h).")


def collect(client, kernel: str, stage: str) -> dict | None:
    """Download a finished kernel's small files; copy results/<stage>/ into the repo. Returns its status.json."""
    with tempfile.TemporaryDirectory() as d:
        try:
            client.output(kernel, d)
        except Exception as e:  # noqa: BLE001
            print(f"download failed: {e}")
            return None
        found = list(Path(d).rglob("status.json"))
        src = next((p for p in Path(d).rglob(f"results/{stage}") if p.is_dir()), None)
        if src:
            shutil.copytree(src, RESULTS / stage, dirs_exist_ok=True)
        return json.loads(found[0].read_text()) if found else None


def import_colab(state: dict, cfg: dict, client) -> str | None:
    """Take a queued one-shot stage's results from a Colab run (see pipeline/colab_runner.py), if there are any.

    The run is accepted only if it used the same input kernels this run finished with, so results from an
    older fine-tune are never mixed in.
    """
    wanted = [n for n in state["queue"] if not stage_cfg(cfg, n)["resumable"]
              and all(m in state["done"] for m in stage_cfg(cfg, n)["needs"])]
    if not wanted or not hasattr(client, "colab_results"):
        return None
    with tempfile.TemporaryDirectory() as d:
        if not client.colab_results(d):
            return None
        marker = next(Path(d).rglob("colab_status.json"), None)
        if marker is None:
            return None
        st = json.loads(marker.read_text())
        stage = st.get("stage")
        if stage not in wanted or not (st.get("ok") and st.get("finished")):
            return None
        need = {n: state["done"][n].get("kernel") for n in stage_cfg(cfg, stage)["needs"]}
        if st.get("inputs") != need:
            print(f"Colab results for {stage} used {st.get('inputs')}, this run has {need}; ignoring them.")
            return None
        tar = next(Path(d).rglob("results.tar.gz"), None)
        if tar is None:
            return None
        with tarfile.open(tar) as t:
            t.extractall(RESULTS.parent, filter="data") if sys.version_info >= (3, 12) else t.extractall(RESULTS.parent)
    state["done"][stage] = {"kernel": None, "where": "colab", "finished_at": iso(now()), "segments": 1,
                            "metrics": st.get("metrics")}
    state["queue"].remove(stage)
    note(state, f"Finished {stage} on Colab: {json.dumps(st.get('metrics'))}")
    write_summary(state)
    return f"Imported {stage} from Colab."


def tick(state: dict, cfg: dict, client) -> str:
    if state["paused"]:
        return f"Paused: {state['pause_reason']}"
    imported = import_colab(state, cfg, client)
    if imported:
        return imported
    if state.get("wait_until") and now() < state["wait_until"]:
        return f"Waiting for GPU quota until {iso(state['wait_until'])}."

    cur = state["current"]
    if cur and cur.get("on_resume"):  # paused earlier with a plan for what to do once resumed
        r = cur["on_resume"]
        return push_segment(state, cfg, client, cur["stage"], r["segment"], r["retry"], r["prev"])
    if cur:
        st, msg = client.status(cur["kernel"])
        if st in RUNNING:
            return f"{cur['stage']} segment {cur['segment']} is {st.lower()} ({cur['kernel']})."
        status = collect(client, cur["kernel"], cur["stage"])
        if status is None:
            status = {"ok": False, "finished": False, "error": f"Kaggle status {st}: {msg or 'no status.json in the output'}"}
        sc = stage_cfg(cfg, cur["stage"])
        if status.get("ok") and status.get("finished"):
            state["done"][cur["stage"]] = {"kernel": cur["kernel"], "finished_at": iso(now()),
                                           "segments": cur["segment"] + 1, "metrics": status.get("metrics")}
            state["current"] = None
            note(state, f"Finished {cur['stage']}: {json.dumps(status.get('metrics'))}")
            write_summary(state)
            return _next(state, cfg, client)
        if status.get("ok"):  # resumable stage, not done yet
            if not sc["resumable"] or cur["segment"] + 1 >= cfg["max_segments"]:
                state["paused"] = True
                state["pause_reason"] = (f"{cur['stage']} still unfinished after {cur['segment'] + 1} segments "
                                         f"({json.dumps(status.get('metrics'))}). Resume to run one more segment.")
                cur["on_resume"] = {"segment": cur["segment"] + 1, "retry": 0, "prev": cur["kernel"]}
                return note(state, state["pause_reason"])
            note(state, f"{cur['stage']} segment {cur['segment']} ended at {json.dumps(status.get('metrics'))}; continuing.")
            return push_segment(state, cfg, client, cur["stage"], cur["segment"] + 1, 0, cur["kernel"])
        # failed
        err = status.get("error", "unknown error")
        if cur["retry"] < cfg["max_retries"]:
            note(state, f"{cur['stage']} segment {cur['segment']} failed ({err[:300]}); retrying once.")
            prev = cur["sources"][-1] if cur["segment"] > 0 else None
            return push_segment(state, cfg, client, cur["stage"], cur["segment"], cur["retry"] + 1, prev)
        if cur.get("code") != code_hash():  # a fix landed after this kernel started: try once more with it
            note(state, f"{cur['stage']} segment {cur['segment']} failed ({err[:300]}); "
                        "the code changed since it started, so retrying with the new code.")
            prev = cur["sources"][-1] if cur["segment"] > 0 else None
            return push_segment(state, cfg, client, cur["stage"], cur["segment"], cur["retry"] + 1, prev)
        state["paused"] = True
        state["pause_reason"] = f"{cur['stage']} failed: {err[:1500]}"
        prev = cur["sources"][-1] if cur["segment"] > 0 else None
        cur["on_resume"] = {"segment": cur["segment"], "retry": cur["retry"] + 1, "prev": prev}
        write_summary(state)
        return note(state, state["pause_reason"])
    return _next(state, cfg, client)


def _next(state, cfg, client) -> str:
    if not state["queue"]:
        return "Nothing queued."
    stage = state["queue"][0]
    missing = [n for n in stage_cfg(cfg, stage)["needs"] if n not in state["done"]]
    if missing:
        state["paused"] = True
        state["pause_reason"] = f"{stage} needs {missing} to finish first."
        return note(state, state["pause_reason"])
    msg = push_segment(state, cfg, client, stage, 0, 0, None)
    if state["current"] and state["current"]["stage"] == stage:
        state["queue"].pop(0)
    return msg


# ---------------------------------------------------------------- summary

def _rate(path: Path) -> str:
    if not path.exists():
        return "not run yet"
    d = json.loads(path.read_text())
    lo, hi = d["ci95"]
    return f"{100 * d['success_rate']:.1f}% (95% CI {100 * lo:.1f}–{100 * hi:.1f}%)"


def write_summary(state: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    lines = ["# Results", "", f"Updated {iso(now())}. Suite: LIBERO-Object, fixed evaluation seeds.", "",
             "| Policy | Success rate |", "|---|---|",
             f"| Released SmolVLA LIBERO model | {_rate(RESULTS / 'baseline' / 'baseline.json')} |",
             f"| Few-demo SFT (before RL) | {_rate(RESULTS / 'eval_sft' / 'eval_sft.json')} |",
             f"| Few-demo SFT + noise-steering RL (200 rounds) | {_rate(RESULTS / 'final_eval' / 'final_eval.json')} |"]
    if (RESULTS / "final_eval_more" / "final_eval_more.json").exists() or "final_eval_more" in state.get("queue", []):
        lines.append(f"| Few-demo SFT + noise-steering RL (more rounds, if GPU time was left) | "
                     f"{_rate(RESULTS / 'final_eval_more' / 'final_eval_more.json')} |")
    lines.append("")
    if state.get("paused"):
        lines += [f"Pipeline paused: {state['pause_reason']}", ""]
    lines += ["## Pipeline log", ""] + [f"- {e['t']}: {e['msg']}" for e in state["log"][-15:]]
    (RESULTS / "SUMMARY.md").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- CLI

def main(argv=None, client_factory=KaggleClient) -> str:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["tick", "start", "pause", "resume", "status"])
    p.add_argument("--stages", default="", help="comma list for start; blank means every stage")
    args = p.parse_args(argv)
    cfg = json.loads(CONFIG.read_text())
    state = load_state()

    if args.command == "status":
        print(json.dumps(state, indent=2))
        return "status"
    if args.command == "pause":
        state["paused"], state["pause_reason"] = True, "paused by hand"
        msg = note(state, "Paused by hand.")
    elif args.command == "resume":
        state["paused"], state["pause_reason"], state["wait_until"] = False, "", None
        msg = note(state, "Resumed.")
    elif args.command == "start":
        names = [s["name"] for s in cfg["stages"]]
        wanted = [s.strip() for s in args.stages.split(",") if s.strip()] or names
        bad = [s for s in wanted if s not in names]
        if bad:
            raise SystemExit(f"unknown stages: {bad}; known: {names}")
        if state["current"]:
            raise SystemExit(f"{state['current']['kernel']} is still active; pause it or wait for it first.")
        state["run"] += 1
        state["queue"] = [n for n in names if n in wanted]  # keep pipeline order
        state["paused"], state["pause_reason"], state["wait_until"] = False, "", None
        msg = note(state, f"Run {state['run']} queued: {', '.join(state['queue'])}.")
        msg += " " + tick(state, cfg, client_factory())
    else:
        idle = not state["current"] and not state["queue"]
        if idle or state["paused"]:
            msg = tick(state, cfg, None)  # no Kaggle call needed
        # While waiting for quota the client is still needed: tick() looks for results from a Colab run.
        else:
            msg = tick(state, cfg, client_factory())
    save_state(state)
    write_summary(state)
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as f:
            f.write(f"message={msg.splitlines()[0][:200]}\n")
    return msg


if __name__ == "__main__":
    print(main())
