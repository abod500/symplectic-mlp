import torch
from torch import Tensor

from symplectic_mlp.metrics.symplectic import symplectic_error
from symplectic_mlp.metrics.jacobian import map_jacobian

def symplectic_loss(
        map_fn,
        z: Tensor,
        q_dim: int,
) -> Tensor:
    jac = map_jacobian(map_fn, z)
    return symplectic_error(
        jac,
        q_dim=q_dim
    ).mean()

