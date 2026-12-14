"""Does the critic's auxiliary head classify REAL respiratory cycles? (evaluation only)

    python -m src.gan.aux_eval --run-name auxbal_lrd5_gn --checkpoint checkpoints/gan/<run>/step_0000200.pt \
        --set data.protocol=strict

Runs the checkpoint's critic in eval mode (phase shuffle off) on
  * all real validation cycles of the split (patients never seen in GAN training), and
  * a fixed, seeded, class-stratified subsample of the GAN-training cycles,
and reports balanced accuracy, macro-F1, per-class recall and the confusion matrix. This is
the honest test of whether the class signal is learned; training-batch accuracy is not used.
No test-partition data is read. Output (aggregate only) goes to
runs/gan/<run>/aux_eval_s<step>.json and is never overwritten.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from .diag_cnn import classification_metrics
from .train import configure_cache_dirs
from .utils import load_gan_config, project_path, write_json


def _predict(critic, df, root, classes, sample_len, device, batch: int = 16):
    import torch
    from .dataset import WaveformDataset
    ds = WaveformDataset(df, root, classes, sample_len)
    preds = []
    with torch.no_grad():
        for i in range(0, len(ds), batch):
            xs, ys = zip(*(ds[j] for j in range(i, min(i + batch, len(ds)))))
            x, y = torch.stack(xs).to(device), torch.stack(ys).to(device)
            preds.append(critic.forward_with_aux(x, y)[1].argmax(1).cpu().numpy())
    return ds.labels, np.concatenate(preds)


def evaluate_aux(cfg: dict, run_name: str, checkpoint: str, n_train_per_class: int = 150) -> dict:
    configure_cache_dirs(cfg)
    import torch
    from .models import build_models
    from .splits import load_split

    ck = torch.load(project_path(checkpoint), map_location="cpu", weights_only=False)
    step = int(ck["step"])
    out = project_path(cfg["train"]["out_dir"]) / run_name / f"aux_eval_s{step:07d}.json"
    if out.exists():
        raise FileExistsError(f"{out} exists; refusing to overwrite")
    ck_cfg = ck["config"]
    _, critic = build_models(ck_cfg)
    if not critic.has_aux:
        raise ValueError("checkpoint critic has no auxiliary head")
    critic.load_state_dict(ck["critic"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    critic.to(device).eval()

    d = ck_cfg["data"]
    classes, root, L = list(d["classes"]), project_path(d["processed_root"]), int(d["sample_len"])
    gan_train, val, summary = load_split(ck_cfg)
    rng = np.random.default_rng(int(ck_cfg["seed"]))
    idx = []
    for c in classes:                         # seeded, class-stratified subsample
        pos = np.flatnonzero(gan_train["label_name"].to_numpy() == c)
        idx.extend(rng.permutation(pos)[:n_train_per_class].tolist())
    sub = gan_train.iloc[sorted(idx)]

    res = {"run": run_name, "checkpoint_step": step, "protocol": summary["protocol"],
           "note": "critic aux head, eval mode, real cycles only; prediction does not use the "
                   "label (aux head is label-independent)"}
    for name, df in (("real_val", val), ("real_gan_train_subsample", sub)):
        y, p = _predict(critic, df, root, classes, L, device)
        res[name] = classification_metrics(y, p, classes) | {
            "pred_class_frac": {c: round(float((p == i).mean()), 4) for i, c in enumerate(classes)}}
    write_json(out, res)
    print(json.dumps({k: (v["balanced_accuracy"], v["per_class_recall"]) if isinstance(v, dict)
                      and "balanced_accuracy" in v else v for k, v in res.items()}, indent=1))
    print("written:", out.as_posix())
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate the critic auxiliary head on real data")
    ap.add_argument("--config", default=None)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--n-train-per-class", type=int, default=150)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    evaluate_aux(load_gan_config(a.config, a.set), a.run_name, a.checkpoint, a.n_train_per_class)


if __name__ == "__main__":
    main()
