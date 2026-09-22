import torch
from torch import Tensor
from torch.func import jvp, vjp, vmap

from symplectic_mlp.metrics.context import MetricContext
from symplectic_mlp.metrics.symplectic import symplectic_matrix

def sample_probes(
        z: Tensor,
        n_probes: int,
        distribution: str = "gaussian"
):
    shape = (n_probes, *z.shape)
    if distribution == "gaussian":
        probes = torch.randn(shape, dtype=z.dtype, device=z.device)

    else:
        raise NotImplementedError('Not Implemented yet')

    return probes

def symplectic_residual_vector(
        map_fn,
        z: Tensor,
        probe: Tensor,
        J: Tensor
) -> Tensor:

    _, jv = jvp(map_fn, (z,), (probe,))
    _, vjp_fn = vjp(map_fn, z)
    jact_j_jacv = vjp_fn(J @ jv)[0]

    return jact_j_jacv - J @ probe

def symplectic_estimation_error(
        map_fn,
        z: Tensor,
        q_dim: int,
        n_probes: int=10,
        distribution: str = 'gaussian'
) -> Tensor:

    J = symplectic_matrix(
        q_dim=q_dim,
        dtype=z.dtype,
        device=z.device
    )

    probes = sample_probes(z, n_probes=n_probes, distribution=distribution)

    if z.ndim == 1:
        errors = []

        for probe in probes:
            errors.append(
                symplectic_residual_vector(map_fn, z, probe, J).pow(2).sum()
            )

        return torch.stack(errors).mean()

    else:
        probe_residual = vmap(symplectic_residual_vector, in_dims=(None, 0, 0, None))

        residuals = vmap(probe_residual, in_dims=(None, None, 0, None))(
            map_fn,
            z,
            probes,
            J
        )

        # print(residuals.shape)

        squared_norms = residuals.pow(2).sum(dim=-1)

        # print(squared_norms.shape)
        # print(squared_norms.mean(dim=0).shape)

        return squared_norms.mean(dim=0)

def symplectic_estimation_metric(
        context: MetricContext,
        options=None
) -> Tensor:

    options = options or {}

    errors = symplectic_estimation_error(
        map_fn=context.model,
        z=context.x,
        q_dim=context.q_dim,
        n_probes=options.get('n_probes', 1),
        distribution=options.get('distribution', 'gaussian')
    )

    return errors.mean()
