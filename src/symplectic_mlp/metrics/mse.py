import torch.nn.functional as F
from torch import Tensor

from symplectic_mlp.metrics.context import MetricContext


def mse_metric(
    context: MetricContext,
    options=None
) -> Tensor:
    
    return F.mse_loss(
        context.prediction,
        context.target,
    )