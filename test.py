import torch

from src.symplectic_mlp.systems.harmonic_oscillator import HarmonicOscillator
from src.symplectic_mlp.integrators.velocity_verlet import VelocityVerlet

system = HarmonicOscillator()
integrator = VelocityVerlet()

z = torch.tensor([1.0, 0.0])

z_next = integrator.step(system, z, 0.1)

print(z_next)