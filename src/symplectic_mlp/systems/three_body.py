from dataclasses import dataclass, field

import torch
from torch import Tensor


@dataclass
class ThreeBody:
    """Planar gravitational three-body problem.

    q = [x0, y0, x1, y1, x2, y2], one 2D position per body, flattened.
    """

    g: float = 1.0
    masses: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    eps: float = 1e-9

    @property
    def n_bodies(self) -> int:
        return len(self.masses)

    @property
    def q_dim(self) -> int:
        return 2 * self.n_bodies

    @property
    def state_dim(self) -> int:
        return 2 * self.q_dim

    @property
    def mass(self) -> Tensor:
        # Repeated per coordinate (x, y) so it broadcasts elementwise against
        # p/q of shape (..., q_dim), matching how the integrator uses it.
        return torch.repeat_interleave(torch.tensor(self.masses, dtype=torch.float32), 2)

    def potential_energy(self, q: Tensor) -> Tensor:
        positions = q.reshape(*q.shape[:-1], self.n_bodies, 2)
        masses = torch.tensor(self.masses, dtype=q.dtype, device=q.device)

        diff = positions.unsqueeze(-2) - positions.unsqueeze(-3)  # [..., i, j, :] = q_i - q_j
        dist = torch.linalg.vector_norm(diff, dim=-1).clamp_min(self.eps)
        pair_mass = masses.unsqueeze(-1) * masses.unsqueeze(-2)  # [..., i, j]

        upper = torch.triu(torch.ones_like(dist, dtype=torch.bool), diagonal=1)
        pairwise_potential = (-self.g * pair_mass / dist).masked_fill(~upper, 0.0)

        return pairwise_potential.sum(dim=(-2, -1)).unsqueeze(-1)

    def force(self, q: Tensor) -> Tensor:
        positions = q.reshape(*q.shape[:-1], self.n_bodies, 2)
        masses = torch.tensor(self.masses, dtype=q.dtype, device=q.device)

        diff = positions.unsqueeze(-2) - positions.unsqueeze(-3)  # [..., i, j, :] = q_i - q_j
        dist = torch.linalg.vector_norm(diff, dim=-1).clamp_min(self.eps)
        pair_mass = masses.unsqueeze(-1) * masses.unsqueeze(-2)  # [..., i, j]

        coeff = self.g * pair_mass / dist.pow(3)
        force_per_body = (-coeff.unsqueeze(-1) * diff).sum(dim=-2)  # diagonal (i == j) is exactly zero

        return force_per_body.reshape(*q.shape[:-1], self.q_dim)
