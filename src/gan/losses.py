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
