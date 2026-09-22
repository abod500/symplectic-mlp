from torch import Tensor
from torch.func import jacrev, vmap


def map_jacobian(
        map_fn,
        z: Tensor,
) -> Tensor:
    jacobian_fn = jacrev(map_fn)

    if z.ndim == 1:
        return jacobian_fn(z)

    return vmap(jacobian_fn)(z)