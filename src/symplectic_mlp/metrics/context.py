from dataclasses import dataclass

from torch import Tensor


@dataclass
class MetricContext:
    model: object

    x: Tensor
    prediction: Tensor
    target: Tensor

    q_dim: int

    jacobian: Tensor | None = None