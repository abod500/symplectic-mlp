import torch
from torch import Tensor

from symplectic_mlp.metrics.jacobian import map_jacobian
from symplectic_mlp.metrics.context import MetricContext


def symplectic_mse_metric(
    context: MetricContext,
    options=None
) -> Tensor:
    error = symplectic_error(
        context.jacobian,
        q_dim=context.q_dim,
    )

    return error.mean()

def symplectic_matrix(
        q_dim: int,
        *,
        dtype: torch.dtype,
        device: torch.device
) -> Tensor:
    identity = torch.eye(
        q_dim,
        dtype=dtype,
        device=device,
    )

    zeros = torch.zeros(
        (q_dim, q_dim),
        dtype=dtype,
        device=device,
    )

    top = torch.cat((zeros, identity), dim=1)
    bottom = torch.cat((-identity, zeros), dim=1)

    return torch.cat((top, bottom), dim=0)

def symplectic_residual(
        jac: Tensor,
        q_dim: int,
) -> Tensor:

    J = symplectic_matrix(
        q_dim=q_dim,
        dtype=jac.dtype,
        device=jac.device,
    )
    # print(jac[0])
    return jac.transpose(-1, -2) @ J @ jac - J

def symplectic_error(
        jac: Tensor,
        q_dim: int
) -> Tensor:
    residual = symplectic_residual(
        jac=jac,
        q_dim=q_dim
    )

    if residual.ndim == 2:
        return residual.pow(2).sum()
    # print(residual[-1])
    # print(residual.pow(2).sum(dim=(-2, -1))[-1])
    return residual.pow(2).sum(dim=(-2, -1))