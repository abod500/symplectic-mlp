import math

import torch
import torch.nn as nn

from torch import Tensor

class RandomPlanarRotation(nn.Module):
    def __init__(self, q_dim: int):
        super().__init__()

        self.q_dim = q_dim
        self.n_bodies = q_dim // 2

    def forward(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        batch_size = x.shape[0]
        theta = 2.0 * math.pi * torch.rand(batch_size, dtype=x.dtype, device=x.device)

        rotation = torch.stack(
            (
                torch.cos(theta), -torch.sin(theta),
                torch.sin(theta), torch.cos(theta)
            ), dim=-1
        ).reshape(batch_size, 2, 2)

        return self._rotate_state(x, rotation), self._rotate_state(y, rotation)

    def _rotate_state(self, z: Tensor, rotation: Tensor) -> Tensor:
        q = z[..., :self.q_dim]
        p = z[..., self.q_dim:]

        q = q.reshape(z.shape[0], self.n_bodies, 2)
        p = p.reshape(z.shape[0], self.n_bodies, 2)

        q_rotated = torch.einsum("bij,bni->bnj", rotation, q)
        p_rotated = torch.einsum("bij,bni->bnj", rotation, p)

        return torch.cat(
            (
                q_rotated.reshape(z.shape[0], self.q_dim),
                p_rotated.reshape(z.shape[0], self.q_dim)
            ), dim=-1
        )

