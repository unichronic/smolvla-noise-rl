"""Orchestrator state machine against a fake Kaggle, plus the kernel bundle and stage-runner helpers."""

import ast
import base64
import io
import json
import sys
import tarfile
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))

import orchestrator as orch  # noqa: E402
import run_stage  # noqa: E402


class FakeKaggle:
    """Each pushed kernel finishes on the next status check; outputs come from a script of statuses."""

    user = "shuv"

    def __init__(self, plan, hours_left=30.0):
        self.plan = plan  # stage -> list of status dicts, one per segment run (consumed in order)
        self.pushed = []  # (kernel, metadata, entry source)
        self.hours_left = hours_left
        self.outputs = {}

    def push(self, folder, timeout_s, acc):
        meta = json.loads((Path(folder) / "kernel-metadata.json").read_text())
        entry = (Path(folder) / "entry.py").read_text()
        kernel = meta["id"]
        stage = json.loads(entry.split("STAGE = ")[1].splitlines()[0])
        self.outputs[kernel] = self.plan[stage].pop(0)
        self.pushed.append((kernel, meta, entry))
        return None

    def status(self, kernel):
        return "COMPLETE", ""

    def output(self, kernel, path):
        st = self.outputs[kernel]
        (Path(path) / "status.json").write_text(json.dumps(st))
        r = Path(path) / "results" / st["stage"]
        r.mkdir(parents=True)
        (r / f"{st['stage']}.json").write_text(json.dumps({"success_rate": 0.5, "ci95": [0.4, 0.6]}))

    def gpu_hours_left(self):
        return self.hours_left, time.time() + 3 * 24 * 3600


@pytest.fixture()
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(orch, "STATE", tmp_path / "state.json")
    monkeypatch.setattr(orch, "RESULTS", tmp_path / "results")
    return tmp_path


def ok(stage, finished=True, **m):
    return {"stage": stage, "ok": True, "finished": finished, "metrics": m}


def drive(client, *argv, ticks=20):
    orch.main(["start", *argv], client_factory=lambda: client)
    for _ in range(ticks):
        orch.main(["tick"], client_factory=lambda: client)
    return orch.load_state()


def test_full_pipeline_with_resume_and_dependencies(repo):
    plan = {"smoke": [ok("smoke")], "baseline": [ok("baseline")],
            "sft": [ok("sft", False, step=8000), ok("sft", False, step=16000), ok("sft", step=20000)],
            "eval_sft": [ok("eval_sft")], "dsrl": [ok("dsrl", False, iteration=200), ok("dsrl")],
            "final_eval": [ok("final_eval")], "dsrl_more": [ok("dsrl_more")], "final_eval_more": [ok("final_eval_more")],
            "videos": [ok("videos")]}
    k = FakeKaggle(plan)
    st = drive(k)
    assert set(st["done"]) == {"smoke", "baseline", "sft", "eval_sft", "dsrl", "final_eval", "dsrl_more", "final_eval_more",
                               "videos"}
    assert not st["queue"] and st["current"] is None and not st["paused"]
    ids = [m["id"] for _, m, _ in k.pushed]
    assert ids[2:5] == ["shuv/vla-rl-r1-sft-s0", "shuv/vla-rl-r1-sft-s1", "shuv/vla-rl-r1-sft-s2"]
    meta = {m["id"]: m for _, m, _ in k.pushed}
    # a resumed segment mounts the previous segment; later stages mount what they need
    assert meta["shuv/vla-rl-r1-sft-s1"]["kernel_sources"] == ["shuv/vla-rl-r1-sft-s0"]
    assert meta["shuv/vla-rl-r1-dsrl-s1"]["kernel_sources"] == ["shuv/vla-rl-r1-sft-s2", "shuv/vla-rl-r1-dsrl-s0"]
    assert meta["shuv/vla-rl-r1-final-eval-s0"]["kernel_sources"] == ["shuv/vla-rl-r1-sft-s2", "shuv/vla-rl-r1-dsrl-s1"]
    assert meta["shuv/vla-rl-r1-videos-s0"]["kernel_sources"] == ["shuv/vla-rl-r1-sft-s2", "shuv/vla-rl-r1-dsrl-s1"]
    assert all(m["is_private"] == "true" and m["enable_gpu"] == "true" for m in meta.values())
    summary = (repo / "results" / "SUMMARY.md").read_text()
    assert "50.0% (95% CI 40.0–60.0%)" in summary


def test_failure_retries_once_then_pauses_and_resume_retries(repo):
    bad = {"stage": "smoke", "ok": False, "finished": False, "error": "EGL not found"}
    k = FakeKaggle({"smoke": [bad, bad, ok("smoke")]})
    st = drive(k, "--stages", "smoke", ticks=5)
    assert st["paused"] and "EGL not found" in st["pause_reason"]
    assert [m["id"] for _, m, _ in k.pushed] == ["shuv/vla-rl-r1-smoke-s0", "shuv/vla-rl-r1-smoke-s0-t1"]
    orch.main(["resume"], client_factory=lambda: k)
    for _ in range(3):
        orch.main(["tick"], client_factory=lambda: k)
    st = orch.load_state()
    assert "smoke" in st["done"] and not st["paused"]


def test_failure_after_a_code_fix_retries_with_the_new_code(repo, monkeypatch):
    bad = {"stage": "smoke", "ok": False, "finished": False, "error": "old bug"}
    k = FakeKaggle({"smoke": [bad, bad, ok("smoke")]})
    drive(k, "--stages", "smoke", ticks=0)
    orch.main(["tick"], client_factory=lambda: k)  # first failure: the normal retry
    monkeypatch.setattr(orch, "code_hash", lambda: "fixed")  # a fix is pushed while the retry runs
    orch.main(["tick"], client_factory=lambda: k)  # retry fails on the old code: try once more, no pause
    st = orch.load_state()
    assert not st["paused"] and st["current"]["kernel"] == "shuv/vla-rl-r1-smoke-s0-t2"
    orch.main(["tick"], client_factory=lambda: k)
    assert "smoke" in orch.load_state()["done"]


def test_waits_for_quota(repo):
    k = FakeKaggle({"baseline": [ok("baseline")]}, hours_left=1.0)
    st = drive(k, "--stages", "baseline", ticks=2)
    assert not k.pushed and st["wait_until"] and st["queue"] == ["baseline"]
    assert "Waiting for GPU quota" in st["log"][-1]["msg"]


def test_kernel_entry_is_valid_and_bundles_the_code(tmp_path):
    orch.build_kernel(tmp_path, "shuv", "vla-rl-r1-sft-s0", "sft", 0, 10.5, [])
    src = (tmp_path / "entry.py").read_text()
    tree = ast.parse(src)
    consts = {n.targets[0].id: n.value for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
    assert ast.literal_eval(consts["STAGE"]) == "sft"
    blob = base64.b64decode(ast.literal_eval(consts["BUNDLE"]))
    names = tarfile.open(fileobj=io.BytesIO(blob)).getnames()
    for need in ["vla_rl/sac.py", "scripts/train_dsrl.py", "pipeline/run_stage.py", "pipeline/config.json", "requirements.txt"]:
        assert need in names
    assert not any("__pycache__" in n for n in names)
    assert json.loads((tmp_path / "kernel-metadata.json").read_text())["code_file"] == "entry.py"


def test_latest_checkpoint_and_deadline_kill(tmp_path):
    for s in ["001000", "003000", "002000"]:
        (tmp_path / "run" / "checkpoints" / s / "pretrained_model").mkdir(parents=True)
    assert run_stage.find_train_dir(tmp_path) == tmp_path / "run"
    assert run_stage.latest_checkpoint(tmp_path / "run").name == "003000"
    t0 = time.time()
    rc = run_stage.run([sys.executable, "-c", "import time; time.sleep(300)"], deadline=time.time() - 1, log_file=tmp_path / "l.txt")
    assert rc == -9 and time.time() - t0 < 200
    # A kill before the deadline (e.g. the out-of-memory killer) is a crash, not a clean timeout.
    rc = run_stage.run([sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"],
                       deadline=time.time() + 3600, log_file=tmp_path / "k.txt")
    assert rc == run_stage.KILLED and "killed by signal 9" in (tmp_path / "k.txt").read_text()


def _colab_upload(dest, stage, inputs, metrics):
    """What pipeline/colab_runner.py puts in the Kaggle dataset."""
    r = dest / "results" / stage
    r.mkdir(parents=True)
    (r / f"{stage}.json").write_text(json.dumps({"success_rate": 0.9, "ci95": [0.85, 0.94]}))
    with tarfile.open(dest / "results.tar.gz", "w:gz") as t:
        t.add(r, arcname=f"results/{stage}")
    (dest / "colab_status.json").write_text(json.dumps(
        {"stage": stage, "ok": True, "finished": True, "metrics": metrics, "inputs": inputs}))


def test_imports_colab_results_while_waiting_for_quota(repo):
    plan = {"sft": [ok("sft", step=12000)], "eval_sft": [], "dsrl": [ok("dsrl")], "final_eval": [ok("final_eval")]}
    k = FakeKaggle(plan)
    drive(k, "--stages", "sft,eval_sft,dsrl,final_eval", ticks=0)
    k.hours_left = 0.0  # Kaggle quota runs out: after the fine-tune, the next stage waits ...
    orch.main(["tick"], client_factory=lambda: k)
    st = orch.load_state()
    assert st["done"]["sft"]["kernel"] == "shuv/vla-rl-r1-sft-s0"
    assert st["queue"][0] == "eval_sft" and st.get("wait_until")
    k.colab = None
    k.colab_results = lambda path: (_colab_upload(Path(path), *k.colab), True)[1] if k.colab else False
    assert "Waiting" in orch.main(["tick"], client_factory=lambda: k)
    # ... a Colab run built on another fine-tune is ignored ...
    k.colab = ("eval_sft", {"sft": "shuv/some-old-sft"}, {"success_rate": 0.9})
    assert "Waiting" in orch.main(["tick"], client_factory=lambda: k)
    # ... and one built on this run's fine-tune is taken, even while waiting for quota.
    k.colab = ("eval_sft", {"sft": "shuv/vla-rl-r1-sft-s0"}, {"success_rate": 0.9})
    assert "Imported eval_sft" in orch.main(["tick"], client_factory=lambda: k)
    st = orch.load_state()
    assert st["done"]["eval_sft"]["where"] == "colab" and "eval_sft" not in st["queue"]
    assert (repo / "results" / "eval_sft" / "eval_sft.json").exists()
    assert "90.0%" in (repo / "results" / "SUMMARY.md").read_text()


def test_colab_notebook_builds_and_parses(tmp_path):
    import subprocess
    out = tmp_path / "nb.ipynb"
    subprocess.run([sys.executable, str(Path(orch.ROOT) / "scripts" / "make_colab_notebook.py"), "--out", str(out)],
                   check=True, capture_output=True)
    nb = json.loads(out.read_text())
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for c in code:
        ast.parse("".join(c["source"]))
    runner = "".join(code[1]["source"])
    assert "__BUNDLE__" not in runner and "__KERNEL_PREFIX__" not in runner and 'KERNEL_PREFIX = "vla-rl"' in runner


def test_dsrl_stage_relaunches_until_done(tmp_path, monkeypatch):
    """train_dsrl exits every few iterations; the stage relaunches it from the checkpoint until it is done."""
    fake = tmp_path / "fake_train.py"
    fake.write_text(
        "import json, sys, pathlib\n"
        "out = pathlib.Path(sys.argv[1])\n"
        "h = json.loads((out / 'history.json').read_text()) if (out / 'history.json').exists() else []\n"
        "h += [{'iteration': len(h) + i} for i in range(5)]\n"
        "(out / 'history.json').write_text(json.dumps(h)); (out / 'checkpoint.pt').write_text('x')\n"
        "if len(h) >= 15: (out / 'train_done.json').write_text('{}')\n")
    monkeypatch.setattr(run_stage, "dsrl_args", lambda cfg, policy, out, *a, **k: [sys.executable, str(fake), str(out)])
    monkeypatch.setattr(run_stage, "sft_policy_dir", lambda inputs: tmp_path)
    cfg = {"dsrl": {"iterations": 15, "warmup_iterations": 2, "updates_per_iter": 1, "batch_size": 4,
                    "eval_every": 0, "eval_episodes_per_task": 1, "iters_per_process": 5},
           "sft": {"rename_map": {}}}
    res = tmp_path / "res"
    res.mkdir()
    r = run_stage.stage_dsrl(cfg, {"sft": str(tmp_path)}, tmp_path / "work", res, time.time() + 3 * 3600)
    assert r["finished"] and r["metrics"]["iteration"] == 15


def test_optional_more_training_runs_only_on_leftover_gpu_time(repo):
    plan = {"sft": [ok("sft")], "dsrl": [ok("dsrl")], "final_eval": [ok("final_eval")],
            "dsrl_more": [ok("dsrl_more", False, iteration=300), ok("dsrl_more")], "final_eval_more": [ok("final_eval_more")]}
    # Enough GPU time: both extra stages run after the 200-round result.
    k = FakeKaggle({**plan, "dsrl_more": list(plan["dsrl_more"])})
    st = drive(k, "--stages", "sft,dsrl,final_eval,dsrl_more,final_eval_more", ticks=8)
    assert {"final_eval", "dsrl_more", "final_eval_more"} <= set(st["done"])
    assert [m["id"].split("-r1-")[1] for _, m, _ in k.pushed] == [
        "sft-s0", "dsrl-s0", "final-eval-s0", "dsrl-more-s0", "dsrl-more-s1", "final-eval-more-s0"]


def test_optional_more_training_is_skipped_without_gpu_time(repo):
    k = FakeKaggle({"sft": [ok("sft")], "dsrl": [ok("dsrl")], "final_eval": [ok("final_eval")]})
    drive(k, "--stages", "sft,dsrl,final_eval,dsrl_more,final_eval_more", ticks=2)  # final_eval started
    k.hours_left = 1.0  # quota gone before the extra stages
    for _ in range(3):
        orch.main(["tick"], client_factory=lambda: k)
    st = orch.load_state()
    assert "final_eval" in st["done"] and not st["queue"] and not st["current"] and not st.get("wait_until")
    assert "Skipped dsrl_more, final_eval_more" in " ".join(e["msg"] for e in st["log"])


def test_videos_stage_records_clips_and_makes_gifs(tmp_path, monkeypatch):
    """The videos stage replays the spec's batches (faked here) and builds the README GIFs from them."""
    np = pytest.importorskip("numpy")
    pytest.importorskip("PIL")
    fake = tmp_path / "fake_record.py"
    fake.write_text(
        "import json, sys, pathlib, numpy as np\n"
        "out = pathlib.Path(sys.argv[1]); v = out / 'videos'; v.mkdir(parents=True, exist_ok=True)\n"
        "assert (out / 'checkpoint.pt').exists()\n"
        "rows = []\n"
        "for task, seed, steer, ok, why in [(2, 102005, 'base', False, ['contrast:102005']),\n"
        "                                   (2, 102005, 'agent', True, ['contrast:102005']),\n"
        "                                   (0, 100000, 'agent', True, ['success:100000']),\n"
        "                                   (3, 103009, 'agent', False, ['all_fail:103009']),\n"
        "                                   (7, 107001, 'agent', False, ['all_fail:107001'])]:\n"
        "    n = f'task{task}_seed{seed}_{steer}'\n"
        "    (v / f'{n}.mp4').write_bytes(b'mp4')\n"
        "    np.savez_compressed(v / f'{n}.npz', frames=np.full((6 + task, 32, 32, 3), 25 * task, np.uint8), fps=10.0)\n"
        "    rows.append({'task': task, 'batch_start': seed, 'steer': steer, 'seed': seed, 'success': ok, 'steps': 9,\n"
        "                 'file': f'{n}.mp4', 'small': f'{n}.npz', 'why': why})\n"
        "(v / 'manifest.json').write_text(json.dumps(rows))\n")
    monkeypatch.setattr(run_stage, "dsrl_args", lambda cfg, policy, out, *a, **k: [sys.executable, str(fake), str(out)])
    monkeypatch.setattr(run_stage, "sft_policy_dir", lambda inputs: tmp_path)
    dsrl = tmp_path / "dsrl"
    dsrl.mkdir()
    (dsrl / "checkpoint.pt").write_text("x")
    res = tmp_path / "res"
    res.mkdir()
    r = run_stage.stage_videos({"sft": {"rename_map": {}}}, {"sft": str(tmp_path), "dsrl": str(dsrl)},
                               tmp_path / "work", res, time.time() + 3600)
    assert r["finished"] and r["metrics"]["clips"] == 5
    for g in ("contrast.gif", "successes.gif", "shared_failures.gif"):
        assert (res / g).stat().st_size > 0, g
    made = {m["gif"]: m for m in json.loads((res / "gifs.json").read_text())}
    assert made["contrast.gif"]["sft"] is False and made["contrast.gif"]["rl"] is True
    assert (res / "task0_seed100000_agent.mp4").exists() and (res / "manifest.json").exists()


def test_video_spec_is_valid():
    spec = json.loads((ROOT / "scripts" / "video_spec.json").read_text())
    n = spec["n_envs"]
    for c in spec["clips"]:
        assert c["steer"] in ("base", "agent") and (c["batch_start"] - spec["eval_seed"] - 1000 * c["task"]) % n == 0
    covered = {(c["task"], s) for c in spec["clips"] if c["steer"] == "agent" for s in range(c["batch_start"], c["batch_start"] + n)}
    assert all(tuple(x) in covered for x in spec["all_fail"])
    assert len(spec["clips"]) * n <= 64  # keep the stage near its 2-hour estimate
