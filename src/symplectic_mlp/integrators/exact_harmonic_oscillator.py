from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class ExactHarmonicOscillator:
    def step(
            self,
            system,
            z: Tensor,
            dt: float,
    ) -> Tensor:
        pass