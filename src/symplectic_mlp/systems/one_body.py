from dataclasses import dataclass

import torch
from torch import Tensor



@dataclass
class OneBody:
    mass: float = 1.0
    mu: float = 1.0

    @property
    def q_dim(self) -> int:
        return 2

    @property
    def state_dim(self) -> int:
        return 4

    def potential_energy(self, q: Tensor) -> Tensor:
        r = torch.linalg.vector_norm(q, dim=-1, keepdim=True)
        return -self.mu * self.mass / r

    def force(self, q: Tensor) -> Tensor:
        r = torch.linalg.vector_norm(q, dim=-1, keepdim=True)
        return -self.mu * self.mass * q / (r ** 3)