from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import get_original_cwd
import torch

from omegaconf import DictConfig, OmegaConf

from symplectic_mlp.data.trajectory import TrajectoryGenerator
from symplectic_mlp.experiments.registry import RunRegistry
from symplectic_mlp.experiments.labels import label_runs
from symplectic_mlp.metrics.jacobian import map_jacobian
from symplectic_mlp.metrics.symplectic import symplectic_error
from factory import load_experiment
from symplectic_mlp.visualization.plots import (
    plot_rollout_time_series,
    plot_symplectic_error,
    plot_energy_time_series,
    plot_all_energies_time_series,
    plot_phase_space_gif
)


def _selection_slug(select_filters: dict) -> str:
    if not select_filters:
        return "all"
    return "__".join(f"{key.rsplit('.', 1)[-1]}-{value}" for key, value in select_filters.items())


@hydra.main(
    version_base=None,
    config_path="configs",
    config_name="eval"
)
def main(cfg: DictConfig):
    device = torch.device(cfg.device)

    outputs_root = Path(get_original_cwd()) / cfg.outputs_dir
    select_filters = OmegaConf.to_container(cfg.select, resolve=True) if cfg.get("select") else {}

    registry = RunRegistry.discover(outputs_root)
    runs = sorted(registry.select(**select_filters), key=lambda run: str(run.run_dir))

    if not runs:
        raise RuntimeError(f"No runs under {outputs_root} matched selection: {select_filters}")

    label_ignore = OmegaConf.to_container(cfg.label_ignore, resolve=True) if cfg.get("label_ignore") else []
    labels = label_runs(runs, ignore=set(label_ignore))

    # Hydra already gives this invocation its own timestamped directory
    # (see hydra.run.dir in configs/eval.yaml) -- plots live alongside it, so
    # every eval run gets a fresh, non-overwriting destination automatically.
    slug = _selection_slug(select_filters)
    plots_dir = Path(HydraConfig.get().runtime.output_dir) / "plots" / slug
    plots_dir.mkdir(parents=True, exist_ok=True)

    loaded = {}
    for run, label in zip(runs, labels):
        run_cfg, experiment = load_experiment(
            run_dir=run.run_dir,
            checkpoint_name=cfg.checkpoint
        )

        experiment.model.to(device)
        experiment.model.eval()

        loaded[label] = (run_cfg, experiment)

    reference_label = labels[0]
    reference_cfg, reference_experiment = loaded[reference_label]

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

    for label, (run_cfg, experiment) in loaded.items():
        model = experiment.model
        rollout_z0 = reference_rollout[0].to(device)
        generator = TrajectoryGenerator(model, n_steps=len(reference_rollout) - 1)

        with torch.no_grad():
            rollout = generator.generate(rollout_z0)

        rollouts[label] = rollout

        symp_inputs = reference_rollout[:-1].to(device)
        errors = symplectic_error(
            map_jacobian(
                map_fn=model,
                z=symp_inputs,
            ),
            q_dim=reference_experiment.system.q_dim
        )

        print(f"symplectic error for {label} min,max: ", errors.min().item(), errors.max().item())

        symplectic_errors[label] = errors.detach().cpu()


    fig, _ = plot_rollout_time_series(
        reference=reference_rollout,
        predictions=rollouts,
        dt=model_dt,
        q_dim=reference_experiment.system.q_dim
    )

    fig.savefig(plots_dir / "rollout_time_series.png", dpi=300, bbox_inches="tight")


    fig, _ = plot_symplectic_error(
        errors=symplectic_errors,
        dt=model_dt
    )
    fig.savefig(plots_dir / "symplectic_error.png", dpi=300, bbox_inches="tight")

    fig, _ = plot_energy_time_series(
        reference=reference_rollout,
        trajectories=rollouts,
        dt=model_dt,
        mass=reference_experiment.system.mass,
        potential_energy_fn=reference_experiment.system.potential_energy,
        q_dim=reference_experiment.system.q_dim
    )
    fig.savefig(plots_dir / "energy_time_series.png", dpi=300, bbox_inches="tight")

    fig, _ = plot_all_energies_time_series(
        reference=reference_rollout,
        trajectories=rollouts,
        dt=model_dt,
        mass=reference_experiment.system.mass,
        potential_energy_fn=reference_experiment.system.potential_energy,
        q_dim=reference_experiment.system.q_dim
    )
    fig.savefig(plots_dir / "all_energy_time_series.png", dpi=300, bbox_inches="tight")

    if reference_experiment.system.q_dim == 1:
        gif_path = plots_dir / "phase_space.gif"

        plot_phase_space_gif(
            reference=reference_rollout,
            predictions=rollouts,
            save_path=gif_path,
            fps=100,
            trail=True,
            skip_frames=10
        )

if __name__ == "__main__":
    main()
