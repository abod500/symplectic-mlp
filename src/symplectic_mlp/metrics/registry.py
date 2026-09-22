from dataclasses import dataclass
from typing import Callable

from symplectic_mlp.metrics.mse import mse_metric
from symplectic_mlp.metrics.symplectic import symplectic_mse_metric
from symplectic_mlp.metrics.symplectic_estimation import symplectic_estimation_metric
from symplectic_mlp.metrics.volume import volume_metric


@dataclass(frozen=True)
class MetricSpec:
    function: Callable
    requires_jacobian: bool = False


METRIC_REGISTRY = {
    "mse": MetricSpec(
        function=mse_metric,
        requires_jacobian=False
    ),

    "symplectic_mse": MetricSpec(
        function=symplectic_mse_metric,
        requires_jacobian=True,
    ),

    "symplectic_estimation": MetricSpec(
            function=symplectic_estimation_metric,
            requires_jacobian=False,
        ),

    "volume": MetricSpec(
        function=volume_metric,
        requires_jacobian=True,
    ),
}