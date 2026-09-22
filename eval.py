import hydra
import matplotlib.pyplot as plt
import torch

from omegaconf import DictConfig

from symplectic_mlp.data.trajectory import TrajectoryGenerator
from symplectic_mlp.metrics.jacobian import map_jacobian
from symplectic_mlp.metrics.symplectic import symplectic_error
from factory import load_experiment
from symplectic_mlp.visualization.plots import plot_rollout_time_series, plot_symplectic_error, plot_energy_time_series

@hydra.main(
    version_base=None,
    config_path="configs",
    config_name="eval"
)
def main(cfg: DictConfig):
    device = torch.device(cfg.device)

    loaded = {}
    for run_name in cfg.runs:
        run_cfg, experiment = load_experiment(
            run_name=run_name,
            outputs_dir=cfg.outputs_dir,
            checkpoint_name=cfg.checkpoint
        )

        experiment.model.to(device)
        experiment.model.eval()

        loaded[run_name] = (run_cfg, experiment)

    first_name = cfg.runs[0]
    reference_cfg, reference_experiment = loaded[first_name]

    z0 = torch.tensor(list(reference_cfg.trajectory.z0), dtype=torch.float32)
    reference_generator = TrajectoryGenerator(
        integrator=reference_experiment.integrator,
        n_steps=cfg.rollout.n_steps
    )

    with torch.no_grad():
        dense_reference = reference_generator.generate(z0)

    stride = reference_cfg.trajectory.stride
    reference_rollout = dense_reference[::stride]
    model_dt = reference_cfg.trajectory.dt * stride

    rollouts = {}
    symplectic_errors = {}

    for run_name, (cfg, experiment) in loaded.items():
        model = experiment.model
        rollout_z0 = reference_rollout[0].to(device)
        generator = TrajectoryGenerator(model, n_steps=len(reference_rollout) -1)

        with torch.no_grad():
            rollout = generator.generate(rollout_z0)

        rollouts[run_name] = rollout

        symp_inputs = reference_rollout[:-1].to(device)
        errors = symplectic_error(
            map_jacobian(
                map_fn=model,
                z=symp_inputs,
            ),
            q_dim=reference_experiment.system.q_dim
        )

        print(f"symplectic error for {run_name} min,max: ", errors.min().item(), errors.max().item())

        symplectic_errors[run_name] = errors.detach().cpu()


    plot_rollout_time_series(
        reference=reference_rollout,
        predictions=rollouts,
        dt=model_dt,
        q_dim=reference_experiment.system.q_dim
    )

    plot_symplectic_error(
        errors=symplectic_errors,
        dt=model_dt
    )

    plot_energy_time_series(
        reference=reference_rollout,
        trajectories=rollouts,
        dt=model_dt,
        mass=reference_experiment.system.mass,
        potential_energy_fn=reference_experiment.system.potential_energy,
        q_dim=reference_experiment.system.q_dim
    )
    plt.show()

if __name__ == "__main__":
    main()