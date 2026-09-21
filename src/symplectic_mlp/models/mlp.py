import torch.nn as nn
from torch import Tensor


class MLP(nn.Module):
    def __init__(
            self,
            input_dim: int,
            output_dim: int,
            hidden_dim: int = 64,
            n_hidden_layers: int =2,
    ):
        super().__init__()

        layers = [
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU()
        ]

        for _ in range(n_hidden_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.SiLU()])

        layers.append(
            nn.Linear(hidden_dim, output_dim)
        )

        self.net = nn.Sequential(*layers)

    def forward(self, z:Tensor) -> Tensor:
        return self.net(z)

    