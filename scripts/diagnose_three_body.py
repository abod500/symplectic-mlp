import matplotlib.pyplot as plt
import torch

from symplectic_mlp.data.trajectory import TrajectoryGenerator
from symplectic_mlp.integrators.velocity_verlet import VelocityVerlet
from symplectic_mlp.metrics.symplectic import symplectic_error
from symplectic_mlp.metrics.jacobian import map_jacobian
from symplectic_mlp.systems.three_body import ThreeBody
from symplectic_mlp.visualization.plots import plot_symplectic_error

z0_values = [
    # 0.5773502692,  0.0,
    # -0.2886751346,  0.5,
    # -0.2886751346, -0.5,

    #  0.0,           1.2247448714,
    # -1.0606601718, -0.6123724357,
    #  1.0606601718, -0.6123724357,
    # 1.0, 0.0,
    # -0.5, 0.86602540378,
    # -0.5, -0.86602540378,
    # 0.0, 0.5,
    # -0.43301270189, -0.25,
    # 0.43301270189, -0.25,

    0.5773502692, 0.0,
    -0.2886751346, 0.5,
    -0.2886751346, -0.5,
    0.0, 1.0,
    -0.8660254038, -0.5,
    0.8660254038, -0.5,
]

dt = 0.0001
n_steps = 200000


def rollout(dtype: torch.dtype):
    system = ThreeBody(g=1.0, masses=[1.0, 1.0, 1.0])
    verlet = VelocityVerlet(system, dt=dt)
    z0 = torch.tensor(z0_values, dtype=dtype)

    generator = TrajectoryGenerator(integrator=verlet, n_steps=n_steps)
    trajectory = generator.generate(z0)

    return trajectory, system, verlet


def symplectic_errors_for(trajectory: torch.Tensor, system, verlet, batch_size: int = 100000) -> torch.Tensor:
    z_batches = [trajectory[:-1][i:i + batch_size] for i in range(0, len(trajectory) - 1, batch_size)]
    return torch.cat([
        symplectic_error(map_jacobian(verlet, z=z_batch), q_dim=system.q_dim)
        for z_batch in z_batches
    ])


trajectories = {}
errors_by_precision = {}

for dtype, label in [(torch.float32, "float32"), (torch.float64, "float64")]:
    trajectory, system, verlet = rollout(dtype)
    trajectories[label] = trajectory

    errors = symplectic_errors_for(trajectory, system, verlet)
    errors_by_precision[label] = errors

    print(f"[{label}] trajectory shape:", trajectory.shape)
    print(f"[{label}] mean symplectic error:", errors.mean().item())
    print(f"[{label}] max symplectic error:", errors.max().item())

# Same initial condition, same integrator, same step count -- the only
# difference is float32 vs float64 rounding. This tracks how long it takes
# that rounding noise to visibly separate the two trajectories.
divergence = (trajectories["float32"].double() - trajectories["float64"]).norm(dim=-1)
divergence_time = torch.arange(len(divergence)) * dt

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(divergence_time, divergence)
ax.set_yscale("log")
ax.set(
    xlabel="Time",
    ylabel="|| state_fp32 - state_fp64 ||",
    title="fp32 vs fp64 divergence (same IC, same integrator)",
)

# Configuration-space paths, one subplot per precision -- six overlapping
# lines on one axes would hide exactly the divergence this script is after.
fig2, axes = plt.subplots(1, 2, figsize=(11, 5.5))
for axis, label in zip(axes, ["float32", "float64"]):
    trajectory = trajectories[label]
    for body in range(3):
        axis.plot(trajectory[:, 2 * body], trajectory[:, 2 * body + 1], label=f"body {body}")
    axis.set_title(label)
    axis.set_aspect("equal", adjustable="datalim")
axes[0].legend()

plot_symplectic_error(errors_by_precision, dt=dt)

plt.show()
