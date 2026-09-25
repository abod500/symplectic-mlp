import matplotlib.pyplot as plt
import torch

from symplectic_mlp.data.trajectory import TrajectoryGenerator
from symplectic_mlp.integrators.velocity_verlet import VelocityVerlet
from symplectic_mlp.metrics.symplectic import symplectic_error
from symplectic_mlp.metrics.jacobian import map_jacobian
from symplectic_mlp.systems.three_body import ThreeBody
from symplectic_mlp.visualization.plots import plot_configuration_space, plot_symplectic_error

torch.set_default_dtype(torch.float64)

system = ThreeBody(g=1.0, masses=[1.0,1.0,1.0])
dt = 0.0001

verlet = VelocityVerlet(system, dt=dt)

z0 = torch.tensor([
    0.5773502692,  0.0,
    -0.2886751346,  0.5,
    -0.2886751346, -0.5,

     0.0,           1.2247448714,
    -1.0606601718, -0.6123724357,
     1.0606601718, -0.6123724357,
], dtype=torch.float64)

n_steps = 500000

generator = TrajectoryGenerator(integrator=verlet, n_steps=n_steps)
trajectory = generator.generate(z0)

print("Trajectory shape:", trajectory.shape)

jac = map_jacobian(
    verlet, 
    z=trajectory[:-1]
)

errors = symplectic_error(
    jac=jac,
    q_dim=system.q_dim
)

print("mean symplectic error:", errors.mean().item())
print("max symplectic error:", errors.max().item())

# plot_configuration_space(trajectory)
import matplotlib.pyplot as plt
plt.plot(trajectory[:,0], trajectory[:,1], label='1')
plt.plot(trajectory[:,2], trajectory[:,3], label='2')
plt.plot(trajectory[:,4], trajectory[:,5], label='3')
plot_symplectic_error({"Velocity Verlet": errors}, dt=dt)

plt.show()