from dataclasses import dataclass
from typing import Callable

from symplectic_mlp.metrics.mse import mse_metric
from symplectic_mlp.metrics.symplectic import symplectic_metric
from symplectic_mlp.metrics.volume import volume_metric


@dataclass(frozen=True)
class MetricSpec:
    function: Callable
    requires_jacobian: bool = False


METRIC_REGISTRY = {
    "mse": MetricSpec(
        function=mse_metric,
    ),

    "symplectic": MetricSpec(
        function=symplectic_metric,
        requires_jacobian=True,
    ),

    "volume": MetricSpec(
        function=volume_metric,
        requires_jacobian=True,
    ),
}