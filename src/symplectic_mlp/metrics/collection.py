from symplectic_mlp.metrics.context import MetricContext
from symplectic_mlp.metrics.jacobian import map_jacobian
from symplectic_mlp.metrics.registry import METRIC_REGISTRY


def compute_metrics(
    metric_names,
    *,
    model,
    x,
    prediction,
    target,
    q_dim,
    metric_options=None,
    jacobian=None,
):

    metric_options = metric_options or {}

    for name in metric_names:
        if name not in METRIC_REGISTRY:
            raise ValueError(
                f"Unknown metric: {name}"
            )

    requires_jacobian = any(
        METRIC_REGISTRY[name].requires_jacobian
        for name in metric_names
    )

    if requires_jacobian and jacobian is None:
        jacobian = map_jacobian(
            model,
            x,
        )

    context = MetricContext(
        model=model,
        x=x,
        prediction=prediction,
        target=target,
        q_dim=q_dim,
        jacobian=jacobian,
    )

    return {
        name: METRIC_REGISTRY[name].function(
            context,
            metric_options.get(name, {})
        )
        for name in metric_names
    }