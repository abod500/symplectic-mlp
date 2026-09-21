import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from symplectic_mlp.data.trajectory import TrajectoryGenerator
from symplectic_mlp.data.trajectory_dataset import TrajectoryDataset
from symplectic_mlp.integrators.velocity_verlet import VelocityVerlet
from symplectic_mlp.losses.symplectic_loss import symplectic_error
from symplectic_mlp.systems.harmonic_oscillator import HarmonicOscillator
from symplectic_mlp.visualization.plots import (
    plot_coordinate_time_series,
    plot_symplectic_error
)

torch.set_default_dtype(torch.float64)
device = torch.device('cpu')

system = HarmonicOscillator(
    mass=1.,
    spring_constant=1.
)

integrator = VelocityVerlet()
dt = 0.001
n_steps = 10000

z0 = torch.tensor([1., 0.], device=device)

generator = TrajectoryGenerator(
    system=system,
    integrator=integrator,
    dt=dt,
    n_steps=n_steps
)

trajectory = generator.generate(z0)
print('Trajectory: ', trajectory.shape)

stride = 1
batch_size = 256

dataset = TrajectoryDataset(
    trajectory=trajectory,
    stride=stride
)

loader = DataLoader(
    dataset,
    batch_size=batch_size,
    shuffle=False
)

print('dataset lenght: ', len(dataset))
x_batch, y_batch = next(iter(loader))

print('x_batch: ', x_batch.shape)
print('y_batch: ', y_batch.shape)

def vv_map(z):
    return integrator(
        system,
        z,
        dt
    )

errors = symplectic_error(
    map_fn=vv_map,
    z=x_batch,
    q_dim=system.q_dim
)

print('symplectic error mean: ', errors.mean().item())
print('symplectic error max: ', errors.max().item())

plot_coordinate_time_series(
    trajecotry=trajectory,
    dt=dt
)

plot_symplectic_error(
    errors=errors,
    dt=dt
)

plt.show()