"""WGAN-GP losses (Gulrajani et al., 2017) for a conditional critic D(x, y)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def gradient_penalty(critic, real: torch.Tensor, fake: torch.Tensor, y: torch.Tensor,
                     gp_lambda: float = 10.0, return_norm: bool = False):
    """lambda * E[(||grad_x D(x_hat, y)||_2 - 1)^2] on random real/fake interpolates.

    With ``return_norm`` also returns the mean input-gradient norm (target: 1 for a
    1-Lipschitz critic), the most direct diagnostic of whether the penalty is effective.
    """
    alpha = torch.rand(real.size(0), 1, 1, device=real.device, dtype=real.dtype)
    x_hat = (alpha * real.detach() + (1 - alpha) * fake.detach()).requires_grad_(True)
    out = critic(x_hat, y)
    (grad,) = torch.autograd.grad(out.sum(), x_hat, create_graph=True)
    norms = grad.flatten(1).norm(2, dim=1)
    gp = gp_lambda * ((norms - 1) ** 2).mean()
    return (gp, norms.detach().mean()) if return_norm else gp


def critic_loss(critic, real: torch.Tensor, fake: torch.Tensor, y: torch.Tensor,
                gp_lambda: float = 10.0, aux_weight: float = 0.0) -> tuple[torch.Tensor, dict]:
    """L_D = E[D(fake)] - E[D(real)] + GP  [+ aux_weight * CE(aux(real), y)].

    The auxiliary classification term uses REAL samples only, so the critic's class head is
    never trained to recognise generated audio as a class. Returns (loss, scalar stats).
    """
    use_aux = aux_weight > 0
    if use_aux:
        s_real, logits = critic.forward_with_aux(real, y)
        d_real = s_real.mean()
    else:
        d_real = critic(real, y).mean()
    d_fake = critic(fake.detach(), y).mean()
    gp, gnorm = gradient_penalty(critic, real, fake, y, gp_lambda, return_norm=True)
    loss = d_fake - d_real + gp
    stats = {"d_real": d_real.item(), "d_fake": d_fake.item(), "gp": gp.item(),
             "w_dist": (d_real - d_fake).item(), "d_input_grad_norm": gnorm.item()}
    if use_aux:
        ce = F.cross_entropy(logits, y)
        loss = loss + aux_weight * ce
        stats |= {"aux_real_ce": ce.item(),
                  "aux_real_acc": (logits.argmax(1) == y).float().mean().item()}
    stats["d_loss"] = loss.item()
    return loss, stats


def generator_loss(critic, fake: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """L_G = -E[D(G(z, y), y)]."""
    return -critic(fake, y).mean()


def generator_loss_aux(critic, fake: torch.Tensor, y: torch.Tensor,
                       aux_weight: float) -> tuple[torch.Tensor, dict]:
    """L_G = -E[D(G(z,y),y)] + aux_weight * CE(aux(G(z,y)), y).

    Gives the generator an explicit class-prediction gradient through generated samples (the
    critic's parameters are frozen by the caller during the generator step)."""
    score, logits = critic.forward_with_aux(fake, y)
    adv = -score.mean()
    ce = F.cross_entropy(logits, y)
    return adv + aux_weight * ce, {"g_adv": adv.item(), "aux_fake_ce": ce.item(),
                                   "aux_fake_acc": (logits.argmax(1) == y).float().mean().item()}


# ----------------------------------------------------------------------------- gradient balancing
def critic_terms(critic, real: torch.Tensor, fake: torch.Tensor, y: torch.Tensor,
                 gp_lambda: float = 10.0) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """(adversarial critic loss incl. GP, auxiliary CE on REAL samples, stats) for balancing."""
    s_real, logits = critic.forward_with_aux(real, y)
    d_real = s_real.mean()
    d_fake = critic(fake.detach(), y).mean()
    gp, gnorm = gradient_penalty(critic, real, fake, y, gp_lambda, return_norm=True)
    adv = d_fake - d_real + gp
    ce = F.cross_entropy(logits, y)
    return adv, ce, {"d_real": d_real.item(), "d_fake": d_fake.item(), "gp": gp.item(),
                     "w_dist": (d_real - d_fake).item(), "d_input_grad_norm": gnorm.item(),
                     "aux_real_ce": ce.item(),
                     "aux_real_acc": (logits.argmax(1) == y).float().mean().item()}


def generator_terms(critic, fake: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """(adversarial generator loss, auxiliary CE on GENERATED samples, stats) for balancing."""
    score, logits = critic.forward_with_aux(fake, y)
    adv, ce = -score.mean(), F.cross_entropy(logits, y)
    return adv, ce, {"g_adv": adv.item(), "aux_fake_ce": ce.item(),
                     "aux_fake_acc": (logits.argmax(1) == y).float().mean().item()}


class GradBalancer:
    """Adaptive auxiliary weight from measured gradient norms at a reference parameter.

    lambda_t = clip(target_ratio * ||d adv / d ref|| / (||d cls / d ref|| + eps), w_min, w_max),
    smoothed with an EMA (beta). Same idea as the adaptive GAN weight of Esser et al. (2021,
    VQGAN). The weight is detached (a scale, not a learnable function of the parameters).
    Measured on this data, the unbalanced class gradient is only ~0.1-0.5% of the adversarial
    gradient after the first ~100 steps, so a fixed weight of 1 makes the class term inert.
    """

    def __init__(self, target_ratio: float = 0.5, w_min: float = 1.0, w_max: float = 1e4,
                 beta: float = 0.9, eps: float = 1e-8):
        if not (0 < target_ratio and 0 < w_min <= w_max and 0 <= beta < 1):
            raise ValueError("invalid GradBalancer settings")
        self.target_ratio, self.w_min, self.w_max, self.beta, self.eps = \
            target_ratio, w_min, w_max, beta, eps
        self.weight: float | None = None          # smoothed weight (state, checkpointed)

    def update(self, adv: torch.Tensor, cls: torch.Tensor, ref: torch.Tensor) -> tuple[float, dict]:
        g_adv, = torch.autograd.grad(adv, ref, retain_graph=True)
        g_cls, = torch.autograd.grad(cls, ref, retain_graph=True)
        n_adv, n_cls = float(g_adv.norm()), float(g_cls.norm())
        raw = self.target_ratio * n_adv / (n_cls + self.eps)
        if not (raw == raw) or raw == float("inf"):           # NaN / inf safeguard
            raw = self.w_max
        raw = min(max(raw, self.w_min), self.w_max)
        self.weight = raw if self.weight is None else self.beta * self.weight + (1 - self.beta) * raw
        return self.weight, {"ref_grad_adv": n_adv, "ref_grad_cls": n_cls, "weight_raw": raw}

    def state_dict(self) -> dict:
        return {"weight": self.weight}

    def load_state_dict(self, s: dict) -> None:
        self.weight = s["weight"]
