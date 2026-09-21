import torch
from torch import Tensor
from torch.func import jacrev, vmap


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

def map_jacobian(
        map_fn,
        z: Tensor,
) -> Tensor:
    jacobian_fn = jacrev(map_fn)

    if z.ndim == 1:
        return jacobian_fn(z)

    return vmap(jacobian_fn)(z)

def symplectic_residual(
        map_fn,
        z: Tensor,
        q_dim: int,
) -> Tensor:
    jac = map_jacobian(map_fn, z)

    J = symplectic_matrix(
        q_dim=q_dim,
        dtype=z.dtype,
        device=z.device,
    )
    # print(jac[0])
    return jac.transpose(-1, -2) @ J @ jac - J

def symplectic_error(
        map_fn,
        z: Tensor,
        q_dim: int
) -> Tensor:
    residual = symplectic_residual(
        map_fn=map_fn,
        z=z,
        q_dim=q_dim
    )

    if residual.ndim == 2:
        return residual.pow(2).sum()
    # print(residual[-1])
    # print(residual.pow(2).sum(dim=(-2, -1))[-1])
    return residual.pow(2).sum(dim=(-2, -1))

def symplectic_loss(
        map_fn,
        z: Tensor,
        q_dim: int,
) -> Tensor:
    return symplectic_error(
        map_fn=map_fn,
        z=z,
        q_dim=q_dim
    ).mean()

