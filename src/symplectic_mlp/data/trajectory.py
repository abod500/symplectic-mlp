import torch
from torch import Tensor


class TrajectoryGenerator:
    def __init__(
            self,
            integrator,
            n_steps: int,
    ):
        self.integrator = integrator
        self.n_steps = n_steps

    def generate(self, z0:Tensor) -> Tensor:
        trajectory = [z0]

        z = z0

        for _ in range(self.n_steps):
            z = self.integrator(z)
            trajectory.append(z)

        return torch.stack(trajectory, dim=0)
    