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
        return torch.repeat_interleave(torch.tensor(list(self.masses), dtype=torch.float32), 2)

    def _positions(self, q: Tensor) -> Tensor:
        return q.reshape(*q.shape[:-1], self.n_bodies, 2)

    def _pairwise(self, q: Tensor):
        positions = self._positions(q)
        masses = torch.tensor(list(self.masses), dtype=q.dtype, device=q.device)

        diff = positions.unsqueeze(-2) - positions.unsqueeze(-3)  # [..., i, j, :] = q_i - q_j
        dist = torch.linalg.vector_norm(diff, dim=-1).clamp_min(self.eps)
        pair_mass = masses.unsqueeze(-1) * masses.unsqueeze(-2)  # [..., i, j]

        return diff, dist, pair_mass

    def potential_energy(self, q: Tensor) -> Tensor:
        _, dist, pair_mass = self._pairwise(q)

        pairwise_potential = -self.g * pair_mass / dist
        upper = torch.triu(torch.ones_like(dist, dtype=torch.bool), diagonal=1)
        total = pairwise_potential.masked_fill(~upper, 0.0).sum(dim=(-2, -1))

        return total.unsqueeze(-1)

    def force(self, q: Tensor) -> Tensor:
        diff, dist, pair_mass = self._pairwise(q)

        coeff = self.g * pair_mass / dist.pow(3)
        force_on_i_from_j = -coeff.unsqueeze(-1) * diff  # diagonal (i == j) is exactly zero
        force_per_body = force_on_i_from_j.sum(dim=-2)

        return force_per_body.reshape(*q.shape[:-1], self.q_dim)
