import torch
from torch import Tensor

from symplectic_mlp.metrics.context import MetricContext


def volume_metric(
    context: MetricContext,
    options=None
) -> Tensor:
    
    error = volume_error(
        context.jacobian,
    )

    return error.mean()

def volume_error(
        jacobian: Tensor,
) -> Tensor:
    
    det = torch.linalg.det(jacobian)

    return (det - 1).abs()