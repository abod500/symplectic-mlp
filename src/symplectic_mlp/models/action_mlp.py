from typing import Optional

import torch
import torch.nn as nn

from torch import Tensor
from torch.func import grad, vmap


class ActionMLP(nn.Module):
    def __init__(
            self,
            input_dim: int,
            output_dim: int,
            hidden_dim: int = 128,
            n_hidden_layers: int = 2,
            time_reversible: bool = True,
            n_fixed_point_iters: int = 5,
            fixed_point_mixing: float = 0.7,
            fixed_point_tol: Optional[float] = None,
            initial_guess_model: Optional[nn.Module] = None,
    ):
        super().__init__()

        self.state_dim = input_dim
        self.q_dim = input_dim // 2
        self.hidden_dim = hidden_dim
        self.time_reversible = time_reversible
        self.n_fixed_point_iters = n_fixed_point_iters
        self.fixed_point_mixing = fixed_point_mixing
        self.fixed_point_tol = fixed_point_tol
        self.initial_guess_model = initial_guess_model

        layers = [
            nn.Linear(self.state_dim, hidden_dim),
            nn.SiLU()
        ]

        for _ in range(n_hidden_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.SiLU()])

        layers.append(nn.Linear(hidden_dim, 1))

        self.net = nn.Sequential(*layers)

    def raw_action(self, z_mid: Tensor) -> Tensor:
        return self.net(z_mid).squeeze(-1)

    def action(self, z_mid: Tensor) -> Tensor:
        if not self.time_reversible:
            return self.raw_action(z_mid)

        q = z_mid[..., :self.q_dim]
        p = z_mid[..., self.q_dim:]

        reversed_state = torch.cat((q, -p), dim=-1)
        reversed_action = self.raw_action(reversed_state)

        return 0.5 * (self.raw_action(z_mid) + reversed_action)

    def _increments_single(self, z_mid: Tensor) -> Tensor:
        gradient = grad(self.action)(z_mid)

        grad_q = gradient[..., :self.q_dim]
        grad_p = gradient[..., self.q_dim:]

        return torch.cat((grad_p, -grad_q), dim=-1)

    def increments(self, z_mid: Tensor) -> Tensor:
        if z_mid.ndim == 1:
            return self._increments_single(z_mid)

        return vmap(self._increments_single)(z_mid)

    
    def _forward_single(self, z: Tensor) -> Tensor:
        y = z if self.initial_guess_model is None else self.initial_guess_model(z)

        for _ in range(self.n_fixed_point_iters):
            z_mid = 0.5 * (z + y)
            y_new = z + self._increments_single(z_mid)
            y_next = self.fixed_point_mixing * y_new + (1 - self.fixed_point_mixing) * y

            if self.fixed_point_tol is not None and self._converged(y_next, y):
                return y_next

            y = y_next

        return y

    def _converged(self, y_next: Tensor, y: Tensor) -> bool:
        try:
            return (y_next - y).norm().item() < self.fixed_point_tol
        except RuntimeError:
            return False

    def forward(self, z: Tensor) -> Tensor:
        if z.ndim == 1:
            return self._forward_single(z)

        return vmap(self._forward_single)(z)
