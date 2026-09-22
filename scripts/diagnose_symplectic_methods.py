import hydra
import torch
import matplotlib.pyplot as plt

from hydra.utils import instantiate
from omegaconf import DictConfig

from symplectic_mlp.data.trajectory import TrajectoryGenerator
from symplectic_mlp.integrators.velocity_verlet import VelocityVerlet
from symplectic_mlp.metrics.jacobian import map_jacobian
from symplectic_mlp.metrics.symplectic import symplectic_error
from symplectic_mlp.metrics.symplectic_estimation import symplectic_estimation_error

@hydra.main(
    version_base=None,
    config_path="../configs",
    config_name="harmonic_oscillator"
)
def main(cfg: DictConfig):
    torch.set_default_dtype(torch.float64)

    system = instantiate(cfg.system)
    integrator = VelocityVerlet(system, dt=cfg.trajectory.dt)
    z0 = torch.tensor(list(cfg.trajectory.z0))
    generator = TrajectoryGenerator(integrator, cfg.trajectory.n_steps)
    trajectory = generator.generate(z0)

    jac = map_jacobian(integrator, trajectory[:-1])

    exact = symplectic_error(jac, q_dim=system.q_dim)
    probe_counts = [1,5,10,15,20]

    fig, ax = plt.subplots()

    time = torch.arange(len(trajectory) - 1) * cfg.trajectory.dt

    ax.plot(time, exact, label="exact")

    for n_probes in probe_counts:
        estimated = symplectic_estimation_error(
            integrator,
            z=trajectory[:-1],
            q_dim=system.q_dim,
            n_probes=n_probes,
            distribution='gaussian'
        )

        ax.plot(time, estimated, label=f'n_probes={n_probes}')

    ax.set_xlabel('time')
    ax.set_ylabel('symplectic error')
    ax.legend()
    ax.grid()

    fig.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()

