import torch
import torch.nn as nn
from torch import Tensor


class VelocityVerlet(nn.Module):
    def __init__(
            self,
            system,
            dt: float,
    ):
        super().__init__()

        self.system = system
        self.dt = dt


    def forward(self, z: Tensor) -> Tensor:
        q_dim = self.system.q_dim
        force = self.system.force(z[..., :q_dim])

        z_next, _ = self.step(z, force)
        return z_next

    def step(self, z: Tensor, force: Tensor) -> tuple[Tensor, Tensor]:
        """One kick-drift-kick step given the force already evaluated at `z`'s q.

        Returns (z_next, force_next) so a caller stepping sequentially can pass
        force_next back in as `force` next time, instead of recomputing it --
        that value is exactly the force this step would otherwise redo at its start.
        """
        q_dim = self.system.q_dim

        q = z[..., :q_dim]
        p = z[..., q_dim:]

        # `system.mass` may be a fixed-dtype Tensor (e.g. ThreeBody, one value per
        # body) rather than a plain Python float (HarmonicOscillator, OneBody) --
        # match it to z's own dtype so a float64 rollout (e.g. eval's reference)
        # doesn't get silently rounded through a float32 mass tensor.
        mass = self.system.mass
        if isinstance(mass, Tensor):
            mass = mass.to(dtype=p.dtype)

        p_half = p + 0.5 * self.dt * force
        q_next = q + self.dt * p_half / mass
        force_next = self.system.force(q_next)
        p_next = p_half + 0.5 * self.dt * force_next

        return torch.cat((q_next, p_next), dim=-1), force_next