import torch
from torch import Tensor
from tqdm import tqdm


class TrajectoryGenerator:
    def __init__(
            self,
            integrator,
            n_steps: int,
    ):
        self.integrator = integrator
        self.n_steps = n_steps

    def generate(self, z0: Tensor, show_progress: bool = True) -> Tensor:
        trajectory = [z0]

        z = z0
        steps = tqdm(range(self.n_steps), desc="Generating trajectory", disable=not show_progress)

        if hasattr(self.integrator, "step"):
            # Sequential rollout: each step's force-at-q_next is the next step's
            # force-at-q, so carrying it forward halves the integrator's force evals.
            system = self.integrator.system
            force = system.force(z[..., :system.q_dim])

            for _ in steps:
                z, force = self.integrator.step(z, force)
                trajectory.append(z)
        else:
            for _ in steps:
                z = self.integrator(z)
                trajectory.append(z)

        return torch.stack(trajectory, dim=0)
