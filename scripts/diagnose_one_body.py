import matplotlib.pyplot as plt
import torch

from symplectic_mlp.data.trajectory import TrajectoryGenerator
from symplectic_mlp.integrators.velocity_verlet import VelocityVerlet
from symplectic_mlp.losses.symplectic_loss import symplectic_error
from symplectic_mlp.systems.one_body import OneBody
from symplectic_mlp.visualization.plots import plot_configuration_space, plot_symplectic_error

torch.set_default_dtype(torch.float64)

system = OneBody(mass=1.0, mu=1.0)
dt = 0.001

verlet = VelocityVerlet(system, dt=dt)

z0 = torch.tensor([0.5, 0.0, 0.0, 1.0], dtype=torch.float64)
n_steps = 10000

generator = TrajectoryGenerator(integrator=verlet, n_steps=n_steps)
trajectory = generator.generate(z0)

print("Trajectory shape:", trajectory.shape)

errors = symplectic_error(
    map_fn=verlet,
    z=trajectory[:-1],
    q_dim=system.q_dim
)

print("mean symplectic error:", errors.mean().item())
print("max symplectic error:", errors.max().item())

plot_configuration_space(trajectory)
plot_symplectic_error({"Velocity Verlet": errors}, dt=dt)

plt.show()