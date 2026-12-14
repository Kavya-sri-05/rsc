"""Measure the actual gradient magnitudes of each loss term (no training, aggregate output).

    python -m src.gan.grad_probe --name aux_w1 --checkpoints init checkpoints/gan/aux_lrd5_w1/step_0000100.pt ...

For each model state and several real GAN-train batches it reports L2 norms of:
  generator parameters : grad of the adversarial term  -D(G(z,y),y)
                         grad of the auxiliary term    CE(aux(G(z,y)), y)
  generated waveform   : same two terms, d/dx at the generator output
  critic shared trunk  : grad of the Wasserstein term  D(fake)-D(real)
                         grad of the gradient penalty
                         grad of the auxiliary term    CE(aux(real), y)   (real samples only)
"init" means a fresh initialisation with the configured seed (identical to a new run's start).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .train import configure_cache_dirs
from .utils import load_gan_config, project_path, seed_everything, write_json


def _norm(grads) -> float:
    import torch
    gs = [g for g in grads if g is not None]
    return float(torch.sqrt(sum((g.detach().float() ** 2).sum() for g in gs))) if gs else 0.0


def probe_state(cfg, g, c, batches, gp_lambda: float, device) -> dict:
    import torch
    import torch.nn.functional as F

    from .losses import gradient_penalty

    g.train(); c.train()
    gp_, cp_ = list(g.parameters()), list(c.body.parameters())
    acc = {k: [] for k in ("G_adv", "G_cls", "x_adv", "x_cls", "D_wass", "D_gp", "D_cls",
                           "aux_real_acc")}
    for real, y in batches:
        real, y = real.to(device), y.to(device)
        # ---- generator side (critic frozen, as in training)
        c.requires_grad_(False)
        z = g.sample_latent(real.size(0), device)
        fake = g(z, y)
        score, logits = c.forward_with_aux(fake, y)
        adv, cls = -score.mean(), F.cross_entropy(logits, y)
        acc["G_adv"].append(_norm(torch.autograd.grad(adv, gp_, retain_graph=True)))
        acc["G_cls"].append(_norm(torch.autograd.grad(cls, gp_, retain_graph=True)))
        acc["x_adv"].append(_norm(torch.autograd.grad(adv, fake, retain_graph=True)))
        acc["x_cls"].append(_norm(torch.autograd.grad(cls, fake)))
        c.requires_grad_(True)
        # ---- critic shared trunk
        fake = fake.detach()
        s_real, logits_r = c.forward_with_aux(real, y)
        wass = c(fake, y).mean() - s_real.mean()
        gp = gradient_penalty(c, real, fake, y, gp_lambda)
        cls_r = F.cross_entropy(logits_r, y)
        acc["D_wass"].append(_norm(torch.autograd.grad(wass, cp_, retain_graph=True)))
        acc["D_gp"].append(_norm(torch.autograd.grad(gp, cp_, retain_graph=True)))
        acc["D_cls"].append(_norm(torch.autograd.grad(cls_r, cp_)))
        acc["aux_real_acc"].append(float((logits_r.argmax(1) == y).float().mean()))
    out = {k: round(float(np.median(v)), 6) for k, v in acc.items()}
    out["ratio_G_cls_over_adv"] = round(out["G_cls"] / max(out["G_adv"], 1e-12), 8)
    out["ratio_x_cls_over_adv"] = round(out["x_cls"] / max(out["x_adv"], 1e-12), 8)
    out["ratio_D_cls_over_wass"] = round(out["D_cls"] / max(out["D_wass"], 1e-12), 8)
    out["ratio_D_cls_over_gp"] = round(out["D_cls"] / max(out["D_gp"], 1e-12), 8)
    return out


def run(cfg: dict, name: str, checkpoints: list[str], n_batches: int, batch: int) -> dict:
    configure_cache_dirs(cfg)
    import torch

    from .dataset import make_loader
    from .models import build_models
    from .splits import load_split

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, _, _ = load_split(cfg)
    loader, _ = make_loader(tr, project_path(cfg["data"]["processed_root"]), list(cfg["data"]["classes"]),
                            int(cfg["data"]["sample_len"]), batch, True, 999, 0, False)
    it = iter(loader)
    batches = [next(it) for _ in range(n_batches)]          # identical batches for every state
    results = {}
    for ck in checkpoints:
        if ck == "init":
            seed_everything(int(cfg["seed"]))
            g, c = build_models(cfg)
            label, step = "init", 0
        else:
            st = torch.load(ck, map_location="cpu", weights_only=False)
            g, c = build_models(st["config"])
            g.load_state_dict(st["generator"]); c.load_state_dict(st["critic"])
            label, step = Path(ck).parent.name + "/" + Path(ck).stem, int(st["step"])
        torch.manual_seed(0)
        r = probe_state(cfg, g.to(dev), c.to(dev), batches, float(cfg["train"]["gp_lambda"]), dev)
        results[label] = {"step": step, **r}
        print(label, json.dumps(r))
        del g, c
    out = project_path(cfg["train"]["out_dir"]) / "grad_probe" / f"{name}.json"
    if out.exists():
        raise FileExistsError(f"{out} exists; refusing to overwrite")
    write_json(out, {"n_batches": n_batches, "batch_size": batch, "results": results})
    print("written:", out.as_posix())
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Measure per-term gradient magnitudes")
    ap.add_argument("--config", default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("--checkpoints", nargs="+", default=["init"])
    ap.add_argument("--n-batches", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    run(load_gan_config(args.config, args.set), args.name, args.checkpoints, args.n_batches, args.batch)


if __name__ == "__main__":
    main()
