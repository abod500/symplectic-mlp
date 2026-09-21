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

        q = z[..., :q_dim]
        p = z[..., q_dim:]

        p_half = p + 0.5 * self.dt * self.system.force(q)
        q_next = q + self.dt * p_half / self.system.mass
        p_next = p_half + 0.5 * self.dt * self.system.force(q_next)

        return torch.cat((q_next, p_next), dim=-1)