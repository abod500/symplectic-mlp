from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class HarmonicOscillator:
    mass: float = 1.0
    spring_constant: float = 1.0

    @property
    def q_dim(self) -> int:
        return 1

    @property
    def state_dim(self) -> int:
        return 2

    def potential_energy(self, q:Tensor) -> Tensor:
        return 0.5 * self.spring_constant * q**2

    def force(self, q:Tensor) -> Tensor:
        return -self.spring_constant * q