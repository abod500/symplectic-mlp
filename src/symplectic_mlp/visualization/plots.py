import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import seaborn as sns
import torch
from torch import Tensor
from pathlib import Path


def _configure_plot() -> None:
    sns.set_theme(style="whitegrid", context="notebook", palette="colorblind")
    plt.rcParams.update({
        "axes.titleweight": "bold",
        "axes.labelweight": "bold",
        "grid.alpha": 0.25,
        "legend.frameon": True,
        "figure.dpi": 120,
    })


def _as_numpy(values: Tensor):
    return values.detach().cpu().numpy()


_configure_plot()


def plot_coordinate_time_series(
        trajecotry: Tensor,
        dt: float,
        stride: int | None = None,
):
    traj = trajecotry.detach().cpu()
    n_steps = len(traj)
    time = _as_numpy(torch.arange(n_steps) * dt)

    q = _as_numpy(traj[:, 0])
    p = _as_numpy(traj[:, 1])

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.lineplot(x=time, y=q, ax=ax, label="q(t)", linewidth=2)
    sns.lineplot(x=time, y=p, ax=ax, label="p(t)", linewidth=2)

    if stride is not None:
        sns.scatterplot(
            x=time[::stride], y=q[::stride], ax=ax,
            label=f"q samples (every {stride})", s=35, zorder=3,
        )

    ax.set(xlabel="Time", ylabel="State", title="Coordinate and momentum")
    fig.tight_layout()
    return fig, ax


def plot_symplectic_error(
        errors: dict[str, Tensor],
        dt: float,
):
    fig, ax = plt.subplots(figsize=(8, 4.5))

    for name, error in errors.items():
        error = _as_numpy(error)
        time = _as_numpy(torch.arange(len(error)) * dt)

        sns.lineplot(x=time, y=error, ax=ax, label=name, linewidth=2)

    ax.set(xlabel="Time", ylabel="Symplectic error", title="Symplectic error over time")
    ax.legend(title="Method")

    fig.tight_layout()

    return fig, ax

def plot_rollout_time_series(
        reference: Tensor,
        predictions: dict[str, Tensor],
        dt: float, 
        q_dim: int
):
    reference = reference.detach().cpu()

    if q_dim < 2:
        time = torch.arange(len(reference)) * dt
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.lineplot(x=time, y=_as_numpy(reference[:, 0]), ax=ax, label="Reference", linewidth=2.5)
        for name, prediction in predictions.items():
            prediction = prediction.detach().cpu()
            sns.lineplot(x=time, y=_as_numpy(prediction[:, 0]), ax=ax, label=name, linewidth=2)

        ax.set(xlabel="Time", ylabel="q", title="Rollout comparison")
        ax.legend(title="Trajectory")

        fig.tight_layout()

    else:
        fig, ax = plt.subplots(figsize=(6, 6))
        sns.lineplot(x=_as_numpy(reference[:, 0]), y=_as_numpy(reference[:, 1]),
                     ax=ax, label="Reference", linewidth=2.5)
        for name, prediction in predictions.items():
            prediction = prediction.detach().cpu()
            sns.lineplot(x=_as_numpy(prediction[:, 0]), y=_as_numpy(prediction[:, 1]),
                         ax=ax, label=name, linewidth=2)

        ax.set(xlabel="q1", ylabel="q2", title="Configuration-space rollout")
        ax.legend(title="Trajectory")
        ax.set_aspect("equal", adjustable="datalim")

        fig.tight_layout()

    return fig, ax

def plot_configuration_space(trajectory: Tensor):
    trajectory = trajectory.detach().cpu()

    q = trajectory[:, :2]

    fig, ax = plt.subplots(figsize=(6, 6))
    sns.lineplot(x=_as_numpy(q[:, 0]), y=_as_numpy(q[:, 1]), ax=ax,
                 label="Trajectory", linewidth=2)
    sns.scatterplot(x=[q[0, 0].item()], y=[q[0, 1].item()], ax=ax,
                    color="tab:green", label="Start", s=70, zorder=3)

    ax.set(xlabel="q1", ylabel="q2", title="Configuration space")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(title="Path")

    fig.tight_layout()

    return fig, ax

def plot_all_energies_time_series(
        reference: Tensor,
        trajectories: dict[str, Tensor],
        dt: float,
        mass: float,
        potential_energy_fn: callable,
        q_dim: int
):
    
    number_of_trajs = 1 + len(trajectories)

    fig, axes = plt.subplots(
        number_of_trajs, 1, figsize=(9, 3.2 * number_of_trajs), squeeze=False,
        sharex=True,
    )
    axes = axes[:, 0]

    reference = reference.detach().cpu()
    n_steps = len(reference)
    time = _as_numpy(torch.arange(n_steps) * dt)

    kinetic_energy_fn = lambda p: (0.5 * p ** 2 / mass).sum(dim=-1)
    total_energy_fn = lambda q, p: potential_energy_fn(q).sum(dim=-1) + kinetic_energy_fn(p)

    reference_total_energy = total_energy_fn(reference[:, :q_dim], reference[:, q_dim:])
    reference_potential_energy = potential_energy_fn(reference[:, :q_dim]).sum(dim=-1)
    reference_kinetic_energy = kinetic_energy_fn(reference[:, q_dim:])
    energy_components = [
        _as_numpy(reference_total_energy),
        _as_numpy(reference_potential_energy),
        _as_numpy(reference_kinetic_energy),
    ]

    sns.lineplot(x=time, y=energy_components[0], ax=axes[0], label="Total", linewidth=2.5)
    sns.lineplot(x=time, y=energy_components[1], ax=axes[0], label="Potential", linewidth=1.8)
    sns.lineplot(x=time, y=energy_components[2], ax=axes[0], label="Kinetic", linewidth=1.8)
    axes[0].set_title("Reference")
    axes[0].legend(title="Energy")

    for axis, (name, trajectory) in zip(axes[1:], trajectories.items()):
        trajectory = trajectory.detach().cpu()

        total_energy = total_energy_fn(trajectory[:, :q_dim], trajectory[:, q_dim:])

        sns.lineplot(x=time, y=_as_numpy(total_energy), ax=axis, label="Total", linewidth=2.5)
        sns.lineplot(
            x=time, y=_as_numpy(potential_energy_fn(trajectory[:, :q_dim]).sum(dim=-1)),
            ax=axis, label="Potential", linewidth=1.8,
        )
        sns.lineplot(
            x=time, y=_as_numpy(kinetic_energy_fn(trajectory[:, q_dim:])),
            ax=axis, label="Kinetic", linewidth=1.8,
        )
        axis.set_title(name)
        axis.legend(title="Energy")

    energy_min = min(component.min() for component in energy_components)
    energy_max = max(component.max() for component in energy_components)
    padding = max((energy_max - energy_min) * 0.05, 1e-6)
    for axis in axes:
        axis.set_ylabel("Energy")
        axis.set_ylim(energy_min - padding, energy_max + padding)
        axis.grid(True, alpha=0.25)
    axes[-1].set_xlabel("Time")
    fig.tight_layout()

    return fig, axes

def plot_energy_time_series(
        reference: Tensor,
        trajectories: dict[str, Tensor],
        dt: float,
        mass: float,
        potential_energy_fn: callable,
        q_dim: int
):

    fig, ax = plt.subplots(figsize=(9, 4.8))
    reference = reference.detach().cpu()
    n_steps = len(reference)
    time = _as_numpy(torch.arange(n_steps) * dt)

    kinetic_energy_fn = lambda p: (0.5 * p ** 2 / mass).sum(dim=-1)
    total_energy_fn = lambda q, p: potential_energy_fn(q).sum(dim=-1) + kinetic_energy_fn(p)

    reference_total_energy = total_energy_fn(reference[:, :q_dim], reference[:, q_dim:])
    sns.lineplot(
        x=time, y=_as_numpy(reference_total_energy), ax=ax,
        label="Reference", linewidth=2.5,
    )
    for name, trajectory in trajectories.items():
        trajectory = trajectory.detach().cpu()

        total_energy = total_energy_fn(trajectory[:, :q_dim], trajectory[:, q_dim:])

        sns.lineplot(x=time, y=_as_numpy(total_energy), ax=ax, label=name, linewidth=2)

    ax.set(xlabel="Time", ylabel="Total energy", title="Total energy over time")
    ax.legend(title="Trajectory")
    fig.tight_layout()

    return fig, ax


def plot_phase_space_gif(
    reference: Tensor,
    predictions: dict[str, Tensor],
    save_path: str | Path,
    fps: int = 30,
    trail: bool = True,
    skip_frames: int=0,
    max_frames: int | None = None,
):
  
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    reference = reference.detach().cpu()

    predictions = {
        name: traj.detach().cpu()
        for name, traj in predictions.items()
    }
    if skip_frames > 0:
        reference = reference[::skip_frames]
        predictions = {
            name: traj[::skip_frames]
            for name, traj in predictions.items()
        }
    T = len(reference)


    # Compute global plot bounds
    all_trajs = [reference] + list(predictions.values())
    all_points = torch.cat(all_trajs, dim=0)

    q_min, p_min = all_points.min(dim=0).values
    q_max, p_max = all_points.max(dim=0).values

    q_pad = 0.05 * (q_max - q_min + 1e-12)
    p_pad = 0.05 * (p_max - p_min + 1e-12)

    fig, ax = plt.subplots()

    ax.set_xlim((q_min - q_pad).item(), (q_max + q_pad).item())
    ax.set_ylim((p_min - p_pad).item(), (p_max + p_pad).item())
    ax.set_xlabel("q")
    ax.set_ylabel("p")
    ax.set_title("Phase-space rollout")
    ax.legend().remove() if ax.get_legend() is not None else None

    # Reference artists
    if trail:
        ref_line, = ax.plot([], [], linewidth=2.2, label="VV reference")
    else:
        ref_line, = ax.plot(
            reference[:, 0],
            reference[:, 1],
            alpha=0.25,
            linewidth=2.2,
            label="VV reference path",
        )

    ref_point, = ax.plot(
        [], [], marker="o", linestyle="None", color=ref_line.get_color(),
        markersize=6, label="VV reference",
    )

    # Prediction artists
    pred_lines = {}
    pred_points = {}

    for name in predictions:
        if trail:
            line, = ax.plot([], [], linewidth=1.1, label=name)
        else:
            line, = ax.plot(
                predictions[name][:, 0],
                predictions[name][:, 1],
                alpha=0.25,
                linewidth=1.1,
                label=f"{name} path",
            )

        point, = ax.plot(
            [], [], marker="o", linestyle="None", color=line.get_color(),
            markersize=3.5, label=f"{name} current",
        )

        pred_lines[name] = line
        pred_points[name] = point

    ax.legend(
        fontsize=7,
        handlelength=1.2,
        handletextpad=0.35,
        labelspacing=0.2,
        borderpad=0.25,
        borderaxespad=0.35,
        markerscale=0.75,
    )
    fig.tight_layout()

    def init():
        if trail:
            ref_line.set_data([], [])
            for line in pred_lines.values():
                line.set_data([], [])

        ref_point.set_data([], [])

        for point in pred_points.values():
            point.set_data([], [])

        artists = [ref_line, ref_point]
        artists.extend(pred_lines.values())
        artists.extend(pred_points.values())

        return artists

    def update(frame_idx):
        if trail:
            ref_line.set_data(
                reference[: frame_idx + 1, 0],
                reference[: frame_idx + 1, 1],
            )

        ref_point.set_data(
            [reference[frame_idx, 0]],
            [reference[frame_idx, 1]],
        )

        for name, traj in predictions.items():
            if trail:
                pred_lines[name].set_data(
                    traj[: frame_idx + 1, 0],
                    traj[: frame_idx + 1, 1],
                )

            pred_points[name].set_data(
                [traj[frame_idx, 0]],
                [traj[frame_idx, 1]],
            )

        artists = [ref_line, ref_point]
        artists.extend(pred_lines.values())
        artists.extend(pred_points.values())

        return artists

    animation = FuncAnimation(
        fig,
        update,
        frames=T,
        init_func=init,
        blit=False,
        interval=1000 / fps,
    )

    animation.save(
        save_path,
        writer=PillowWriter(fps=fps),
    )

    plt.close(fig)