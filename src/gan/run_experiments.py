"""Run a group of controlled GAN experiments sequentially and write a comparison table.

    python -m src.gan.run_experiments --group ablation500 [--only name1 name2] [--force]

Each training run and each evaluation runs in its OWN subprocess so that host memory
(CUDA runtime, data loader, reference features) is fully released between steps; on this
machine a CUDA PyTorch process commits ~2.2 GB before doing any work and the page file
cannot grow. Before each step the free system commit and free disk space are checked; the
group stops cleanly if either is too low. Results are collected from the metrics.json files
written by src.gan.evaluate into runs/gan/<group>_comparison.csv.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

from .evaluate import headline
from .utils import available_commit_gb, load_gan_config, project_path

MIN_FREE_DISK_GB = 5.0
MIN_FREE_COMMIT_GB = 3.0
EXPERIMENTS_FILE = project_path("configs/gan_experiments.yaml")


def training_summary(log_csv: Path, tail_steps: int = 50) -> dict:
    if not log_csv.exists():
        return {}
    df = pd.read_csv(log_csv)
    last = df[df["step"] > df["step"].max() - tail_steps]
    out = {f"last{tail_steps}_{k}": round(float(last[k].mean()), 3)
           for k in ("gp", "d_input_grad_norm", "w_dist", "d_param_grad_norm", "g_param_grad_norm",
                     "fake_rms") if k in last}
    steps = df["step"].diff().fillna(df["step"])
    out |= {"max_gp": round(float(df["gp"].max()), 2),
            "peak_mem_alloc_mb": float(df["max_mem_alloc_mb"].max()),
            "peak_mem_reserved_mb": float(df["max_mem_reserved_mb"].max()),
            "train_minutes": round(float((df["sec_per_step"] * steps).sum()) / 60, 1)}
    return out


def _resources_ok(path: Path) -> tuple[bool, str]:
    disk = shutil.disk_usage(path).free / 2**30
    commit = available_commit_gb()
    msg = f"free disk {disk:.1f} GB, free commit {commit:.1f} GB" if commit is not None \
        else f"free disk {disk:.1f} GB"
    ok = disk >= MIN_FREE_DISK_GB and (commit is None or commit >= MIN_FREE_COMMIT_GB)
    return ok, msg


def _run(args: list[str], log: Path) -> int:
    env = os.environ | {"PYTHONUNBUFFERED": "1"}
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n$ {' '.join(args)}\n"); f.flush()
        return subprocess.call([sys.executable, "-m", *args], stdout=f, stderr=subprocess.STDOUT,
                               env=env, cwd=project_path("."))


def run_group(group: str, only: list[str] | None = None, force: bool = False,
              config: str | None = None) -> pd.DataFrame:
    spec = yaml.safe_load(open(EXPERIMENTS_FILE, encoding="utf-8"))["groups"][group]
    out_root = project_path(load_gan_config(config, spec["common"])["train"]["out_dir"])
    out_root.mkdir(parents=True, exist_ok=True)
    table, log = out_root / f"{group}_comparison.csv", out_root / f"{group}_driver.log"
    cfg_args = ["--config", config] if config else []
    rows = pd.read_csv(table).to_dict("records") if table.exists() else []

    for ex in spec["experiments"]:
        name = ex["name"]
        if only and name not in only:
            continue
        sets = spec["common"] + ex.get("overrides", [])
        cfg = load_gan_config(config, sets)
        final = project_path(cfg["train"]["ckpt_dir"]) / name / \
            f"step_{int(cfg['train']['max_steps']):07d}.pt"
        status, t0 = "ok", time.time()

        if not ex.get("reuse") and (force or not final.exists()):
            ok, msg = _resources_ok(out_root)
            print(f"[{name}] before training: {msg}")
            if not ok:
                print("STOP: insufficient resources"); break
            print(f"[{name}] training: {ex.get('factor')}")
            # resume from checkpoints/<run>/last.pt if a previous attempt was interrupted
            resume = [] if force else ["--resume", "auto"]
            rc = _run(["src.gan.train", *cfg_args, "--run-name", name, *resume, "--set", *sets], log)
            if rc != 0:
                status = f"training exited with code {rc} (see {log.name})"
        if not final.exists():
            rows.append({"group": group, "name": name, "factor": ex.get("factor"),
                         "status": status if status != "ok" else "missing checkpoint"})
            pd.DataFrame(rows).to_csv(table, index=False)
            continue

        ok, msg = _resources_ok(out_root)
        print(f"[{name}] before evaluation: {msg}")
        if not ok:
            print("STOP: insufficient resources"); break
        gens = ex.get("generators", ["raw"])
        suffix = ex.get("eval_suffix", "")
        rc = _run(["src.gan.evaluate", *cfg_args, "--run-name", name, "--checkpoint", str(final),
                   "--generators", *gens, "--set", *sets,
                   *(["--out-suffix", suffix] if suffix else [])], log)
        step = int(cfg["train"]["max_steps"])
        for gname in gens:
            mpath = project_path(cfg["train"]["out_dir"]) / name / \
                f"eval_s{step:07d}_{gname}{'_' + suffix if suffix else ''}" / "metrics.json"
            if rc != 0 or not mpath.exists():
                row = {"group": group, "name": name, "gen": gname, "factor": ex.get("factor"),
                       "status": f"evaluation exited with code {rc}"}
            else:
                row = {"group": group, "name": name, "factor": ex.get("factor"), "status": status,
                       **headline(json.loads(mpath.read_text(encoding="utf-8"))),
                       **training_summary(project_path(cfg["train"]["out_dir"]) / name / "train_log.csv")}
            rows = [r for r in rows if not (r["name"] == name and r.get("gen") == gname)] + [row]
            print(json.dumps({k: row.get(k) for k in ("name", "gen", "status", "cnn_balacc_syn",
                                                       "fd_syn", "cnn_div_ratio", "env_period_syn")}))
        pd.DataFrame(rows).to_csv(table, index=False)
        print(f"[{name}] done in {time.time() - t0:.0f} s")
    df = pd.DataFrame(rows)
    df.to_csv(table, index=False)
    print("written:", table.as_posix())
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description="Run controlled GAN experiments")
    ap.add_argument("--group", required=True)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--force", action="store_true", help="retrain even if finished")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    run_group(args.group, args.only, args.force, args.config)


if __name__ == "__main__":
    main()
