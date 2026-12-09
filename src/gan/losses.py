"""WGAN-GP losses (Gulrajani et al., 2017) for a conditional critic D(x, y)."""
from __future__ import annotations

import torch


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
                gp_lambda: float = 10.0) -> tuple[torch.Tensor, dict]:
    """L_D = E[D(fake)] - E[D(real)] + GP. Returns (loss, scalar stats)."""
    d_real = critic(real, y).mean()
    d_fake = critic(fake.detach(), y).mean()
    gp, gnorm = gradient_penalty(critic, real, fake, y, gp_lambda, return_norm=True)
    loss = d_fake - d_real + gp
    return loss, {"d_loss": loss.item(), "w_dist": (d_real - d_fake).item(), "gp": gp.item(),
                  "d_real": d_real.item(), "d_fake": d_fake.item(),
                  "d_input_grad_norm": gnorm.item()}


def generator_loss(critic, fake: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """L_G = -E[D(G(z, y), y)]."""
    return -critic(fake, y).mean()
