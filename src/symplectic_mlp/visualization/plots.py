import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
import seaborn as sns
import torch
from torch import Tensor
from pathlib import Path

# Cycled by body index (not by source) so the same shape always means the same
# body across the reference and every prediction, independent of how many
# sources are being compared.
MARKER_CYCLE = ["o", "^", "s", "D", "v", "P", "X", "*"]

# Validated colorblind-safe categorical palette (fixed hue order -- never cycled
# past its assigned slot). See dataviz skill references/palette.md.
CATEGORICAL_COLORS = [
    "#2a78d6",  # blue
    "#eb6834",  # orange
    "#1baf7a",  # aqua
    "#eda100",  # yellow
    "#e87ba4",  # magenta
    "#008300",  # green
    "#4a3aa7",  # violet
    "#e34948",  # red
]


def _hue_ramp(base_hex: str, n: int) -> list[str]:
    """`n` light->dark steps of a single hue, ending at `base_hex` itself."""
    if n == 1:
        return [base_hex]
    # light_palette blends near-white -> base_hex; drop the palest couple of
    # steps so even the lightest shade still reads against the chart surface.
    ramp = sns.light_palette(base_hex, n_colors=n + 2)
    return [to_hex(c) for c in ramp[2:]]


def sweep_colors(hue_values: list, shade_values: list) -> list[str]:
    """Hex color per series, aligned by index, from two independent sweep
    dimensions instead of one flat 8-color cycle.

    `hue_values[i]` is nominal identity -- which fixed-order hue family a
    series belongs to (e.g. loss type). `shade_values[i]` is ordinal position
    within that family, light->dark (e.g. stride). So a pair like
    (loss, stride) gets both a hue and a gradient, each carrying one variable.
    """
    unique_hues = sorted(set(hue_values), key=str)
    # A run without this sweep dimension at all (e.g. n_probes on a
    # symplectic_loss run) reports it as None, which plain sorted() can't
    # compare against an int/float/str shade value -- order those first
    # instead of raising.
    unique_shades = sorted(set(shade_values), key=lambda v: (v is None, v if v is not None else ""))

    ramps = {
        hue: _hue_ramp(CATEGORICAL_COLORS[i % len(CATEGORICAL_COLORS)], len(unique_shades))
        for i, hue in enumerate(unique_hues)
    }
    shade_index = {value: i for i, value in enumerate(unique_shades)}

    return [ramps[hue][shade_index[shade]] for hue, shade in zip(hue_values, shade_values)]

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"

# The ground-truth reference trajectory is never part of any hue/shade sweep
# family (see sweep_colors) -- it gets this one fixed neutral color instead of
# a slot from CATEGORICAL_COLORS, so it can never collide with a model series
# no matter how many hue families are being compared.
REFERENCE_COLOR = "#2b2b2b"


def _configure_plot() -> None:
    sns.set_theme(style="white", context="notebook")
    sns.set_palette(CATEGORICAL_COLORS)
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": BASELINE,
        "axes.labelcolor": TEXT_PRIMARY,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "axes.labelweight": "normal",
        "text.color": TEXT_PRIMARY,
        "xtick.color": TEXT_MUTED,
        "ytick.color": TEXT_MUTED,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRIDLINE,
        "grid.linewidth": 0.8,
        "grid.alpha": 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 2,
        "figure.dpi": 120,
    })


def _as_numpy(values: Tensor):
    return values.detach().cpu().numpy()


def _place_legend(ax, ncol: int = 1):
    """Legend outside the axes so long run labels never cover the data."""
    return ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0,
        handlelength=1.4,
        labelspacing=0.4,
        ncol=ncol,
    )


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
        colors: dict[str, str] | None = None,
):
    fig, ax = plt.subplots(figsize=(8, 4.5))

    for name, error in errors.items():
        error = _as_numpy(error)
        time = _as_numpy(torch.arange(len(error)) * dt)

        color = colors[name] if colors else None
        sns.lineplot(x=time, y=error, ax=ax, label=name, linewidth=2, color=color).set_yscale('log')

    ax.set(xlabel="Time", ylabel="Symplectic error", title="Symplectic error over time")
    _place_legend(ax)

    fig.tight_layout()

    return fig, ax

def plot_rollout_time_series(
        reference: Tensor,
        predictions: dict[str, Tensor],
        dt: float,
        q_dim: int,
        n_bodies: int | None = None,
        prediction_dt: float | dict[str, float] | None = None,
        colors: dict[str, str] | None = None,
):
    """`n_bodies` should come from the system (e.g. `system.n_bodies`) when it has
    one; systems without that attribute default to one 2D body per `q_dim // 2`.

    `dt` is the reference's own step; `prediction_dt` lets each prediction carry
    its own step (a scalar for all of them, or a dict keyed by their label) so
    rollouts from runs trained at different strides can be overlaid correctly.

    `colors` optionally fixes each prediction's color by label (e.g. from
    `sweep_colors`); omitted, predictions fall back to the ambient palette cycle.
    """
    reference = reference.detach().cpu()

    def series_dt(name: str) -> float:
        if prediction_dt is None:
            return dt
        if isinstance(prediction_dt, dict):
            return prediction_dt[name]
        return prediction_dt

    if q_dim < 2:
        ref_time = _as_numpy(torch.arange(len(reference)) * dt)
        ref_q = _as_numpy(reference[:, 0])

        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.lineplot(x=ref_time, y=ref_q, ax=ax, label="Reference", linewidth=2.5, color=REFERENCE_COLOR)
        for name, prediction in predictions.items():
            prediction = prediction.detach().cpu()
            time = _as_numpy(torch.arange(len(prediction)) * series_dt(name))
            color = colors[name] if colors else None
            sns.lineplot(x=time, y=_as_numpy(prediction[:, 0]), ax=ax, label=name, linewidth=2, color=color)

        ax.set(xlabel="Time", ylabel="q", title="Rollout comparison")
        _place_legend(ax)

        # Bound the y-axis by the reference alone -- a diverging prediction
        # shouldn't be able to zoom the reference out into a flat line.
        pad = 0.05 * (ref_q.max() - ref_q.min() + 1e-12)
        ax.set_ylim(ref_q.min() - pad, ref_q.max() + pad)

        fig.tight_layout()

        return fig, ax

    n_bodies = n_bodies if n_bodies is not None else q_dim // 2

    # Fixed color per series, held across every body panel -- reference keeps the
    # palette's first color (matching its previous single-body hue); predictions
    # use the caller's mapping when given, else take the rest of the cycle in order.
    body_colors = {"Reference": REFERENCE_COLOR}
    body_colors.update(colors if colors else {
        name: CATEGORICAL_COLORS[(i + 1) % len(CATEGORICAL_COLORS)]
        for i, name in enumerate(predictions)
    })

    fig, axes = plt.subplots(1, n_bodies, figsize=(6 * n_bodies, 6), squeeze=False)
    axes = axes[0]

    for body, ax in enumerate(axes):
        ref_qx = _as_numpy(reference[:, 2 * body])
        ref_qy = _as_numpy(reference[:, 2 * body + 1])

        ax.plot(ref_qx, ref_qy, color=body_colors["Reference"], linewidth=2.5, label="Reference")
        for name, prediction in predictions.items():
            prediction = prediction.detach().cpu()
            ax.plot(
                _as_numpy(prediction[:, 2 * body]), _as_numpy(prediction[:, 2 * body + 1]),
                color=body_colors[name], linewidth=2, label=name,
            )

        title = f"Body {body}" if n_bodies > 1 else "Configuration-space rollout"
        ax.set(xlabel="q1", ylabel="q2", title=title)
        ax.set_aspect("equal", adjustable="datalim")

        # Bound each panel by its own body's reference trace alone -- a
        # diverging prediction shouldn't be able to zoom it out into a speck.
        x_pad = 0.05 * (ref_qx.max() - ref_qx.min() + 1e-12)
        y_pad = 0.05 * (ref_qy.max() - ref_qy.min() + 1e-12)
        ax.set_xlim(ref_qx.min() - x_pad, ref_qx.max() + x_pad)
        ax.set_ylim(ref_qy.min() - y_pad, ref_qy.max() + y_pad)

    _place_legend(axes[-1])
    fig.tight_layout()

    return fig, axes

def plot_rollout_time_histogram(
        rates: dict[str, float],
        x_values: dict[str, str],
        hue_values: dict[str, str],
        xlabel: str = "",
        x_order: list[str] | None = None,
):
    """Grouped bar chart of rollout throughput (steps/sec), one bar per run.

    All three dicts are keyed by the same run label. `hue_values` is the
    dimension being compared (e.g. module: action vs symplectic_loss) and
    `x_values` is whatever other config dimension actually varies across
    those runs (e.g. trajectory.stride) -- built by the caller, since which
    keys count as "the other varying dimension" depends on the selection.

    `x_order` fixes the left-to-right category order (e.g. numeric stride
    order); without it, categories fall back to string-sorted, which puts
    "50" after "400".
    """
    labels = list(rates.keys())
    df = pd.DataFrame({
        "x": [x_values[label] for label in labels],
        "hue": [hue_values[label] for label in labels],
        "rate": [rates[label] for label in labels],
    })

    unique_hues = sorted(df["hue"].unique(), key=str)
    palette = {hue: CATEGORICAL_COLORS[i % len(CATEGORICAL_COLORS)] for i, hue in enumerate(unique_hues)}

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=df, x="x", y="rate", hue="hue", ax=ax, palette=palette, order=x_order).set_yscale('log')

    ax.set(xlabel=xlabel, ylabel="Throughput (it/s)", title="Rollout generation throughput")
    _place_legend(ax)

    fig.tight_layout()

    return fig, ax


def plot_configuration_space(trajectory: Tensor, q_dim: int | None = None):
    """2D position-space plot, one line per body.

    `trajectory` holds [q, p] concatenated along the last dim; `q_dim` defaults
    to half of it (true for every system here, since state_dim == 2 * q_dim).
    q itself is treated as `n_bodies` stacked (x, y) pairs.
    """
    trajectory = trajectory.detach().cpu()

    if q_dim is None:
        q_dim = trajectory.shape[-1] // 2

    q = trajectory[:, :q_dim]
    n_bodies = q_dim // 2

    fig, ax = plt.subplots(figsize=(6, 6))

    for body in range(n_bodies):
        qx = _as_numpy(q[:, 2 * body])
        qy = _as_numpy(q[:, 2 * body + 1])
        label = f"Body {body}" if n_bodies > 1 else "Trajectory"

        line = sns.lineplot(x=qx, y=qy, ax=ax, label=label, linewidth=2)
        color = line.get_lines()[-1].get_color()

        ax.scatter(
            qx[0], qy[0], color=color, s=60, zorder=3,
            edgecolor=SURFACE, linewidth=0.8, label="_nolegend_",
        )

    ax.set(xlabel="q1", ylabel="q2", title="Configuration space")
    ax.set_aspect("equal", adjustable="datalim")

    if n_bodies > 1:
        _place_legend(ax)
    else:
        ax.get_legend().remove()

    fig.tight_layout()

    return fig, ax

def plot_all_energies_time_series(
        reference: Tensor,
        trajectories: dict[str, Tensor],
        dt: float,
        mass: float,
        potential_energy_fn: callable,
        q_dim: int,
        prediction_dt: float | dict[str, float] | None = None,
):

    def series_dt(name: str) -> float:
        if prediction_dt is None:
            return dt
        if isinstance(prediction_dt, dict):
            return prediction_dt[name]
        return prediction_dt

    number_of_trajs = 1 + len(trajectories)

    fig, axes = plt.subplots(
        number_of_trajs, 1, figsize=(9, 3.2 * number_of_trajs), squeeze=False,
        sharex=False,
    )
    axes = axes[:, 0]

    reference = reference.detach().cpu()
    n_steps = len(reference)
    ref_time = _as_numpy(torch.arange(n_steps) * dt)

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

    sns.lineplot(x=ref_time, y=energy_components[0], ax=axes[0], label="Total", linewidth=2.5)
    sns.lineplot(x=ref_time, y=energy_components[1], ax=axes[0], label="Potential", linewidth=1.8)
    sns.lineplot(x=ref_time, y=energy_components[2], ax=axes[0], label="Kinetic", linewidth=1.8)
    axes[0].set_title("Reference")
    axes[0].legend()

    for axis, (name, trajectory) in zip(axes[1:], trajectories.items()):
        trajectory = trajectory.detach().cpu()
        time = _as_numpy(torch.arange(len(trajectory)) * series_dt(name))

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
        axis.legend()

    energy_min = min(component.min() for component in energy_components)
    energy_max = max(component.max() for component in energy_components)
    padding = 0.2
    for axis in axes:
        axis.set_ylabel("Energy")
        axis.set_ylim(energy_min - padding, energy_max + padding)
    axes[-1].set_xlabel("Time")
    fig.tight_layout()

    return fig, axes

def plot_energy_time_series(
        reference: Tensor,
        trajectories: dict[str, Tensor],
        dt: float,
        mass: float,
        potential_energy_fn: callable,
        q_dim: int,
        prediction_dt: float | dict[str, float] | None = None,
        colors: dict[str, str] | None = None,
):

    def series_dt(name: str) -> float:
        if prediction_dt is None:
            return dt
        if isinstance(prediction_dt, dict):
            return prediction_dt[name]
        return prediction_dt

    fig, ax = plt.subplots(figsize=(9, 4.8))
    reference = reference.detach().cpu()
    n_steps = len(reference)
    ref_time = _as_numpy(torch.arange(n_steps) * dt)

    kinetic_energy_fn = lambda p: (0.5 * p ** 2 / mass).sum(dim=-1)
    total_energy_fn = lambda q, p: potential_energy_fn(q).sum(dim=-1) + kinetic_energy_fn(p)

    reference_total_energy = _as_numpy(total_energy_fn(reference[:, :q_dim], reference[:, q_dim:]))
    sns.lineplot(
        x=ref_time, y=reference_total_energy, ax=ax,
        label="Reference", linewidth=2.5, color=REFERENCE_COLOR
    )
    for name, trajectory in trajectories.items():
        trajectory = trajectory.detach().cpu()
        time = _as_numpy(torch.arange(len(trajectory)) * series_dt(name))

        total_energy = total_energy_fn(trajectory[:, :q_dim], trajectory[:, q_dim:])

        color = colors[name] if colors else None
        sns.lineplot(x=time, y=_as_numpy(total_energy), ax=ax, label=name, linewidth=2, color=color)

    ax.set(xlabel="Time", ylabel="Total energy", title="Total energy over time")
    _place_legend(ax)

    # Bound the y-axis by the reference alone -- a diverging prediction
    # shouldn't be able to zoom the reference out into a flat line.
    energy_min, energy_max = reference_total_energy.min(), reference_total_energy.max()
    padding = 0.2
    ax.set_ylim(energy_min - padding, energy_max + padding)

    fig.tight_layout()

    return fig, ax


def plot_phase_space_gif(
    reference: Tensor,
    predictions: dict[str, Tensor],
    save_path: str | Path,
    dt: float,
    q_dim: int = 1,
    n_bodies: int | None = None,
    fps: int = 30,
    trail: bool = True,
    skip_frames: int = 0,
    max_frames: int | None = None,
    colors: dict[str, str] | None = None,
    dpi: int = 150,
):
    """Animated rollout comparison: (q, p) phase space for a single dof
    (`q_dim <= 1`), or (q1, q2) configuration space per body otherwise.

    Every source (reference + each prediction) is drawn on the *same* axes.
    Color (a light->dark ramp per source, built from `colors`/the reference's
    fixed neutral) identifies the source; marker shape (`MARKER_CYCLE`,
    cycled by body index) identifies the body, so the same shape means the
    same body across every source regardless of how many are compared.

    All series must already share one frame timeline (same dt, same length)
    -- this function indexes them directly with no time-resampling, so the
    caller is responsible for only comparing runs with matching
    `trajectory.stride`/`dt` (see eval.py) before calling this.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    reference = reference.detach().cpu()
    predictions = {
        name: traj.detach().cpu()
        for name, traj in predictions.items()
    }

    phase_space = q_dim <= 1
    n_bodies = 1 if phase_space else (n_bodies if n_bodies is not None else max(1, q_dim // 2))

    frame_stride = max(skip_frames, 1)
    frame_indices = torch.arange(0, len(reference), frame_stride)
    if max_frames is not None:
        frame_indices = frame_indices[:max_frames]

    reference = reference[frame_indices]
    predictions = {
        name: traj[frame_indices.clamp(max=len(traj) - 1)]
        for name, traj in predictions.items()
    }
    T = len(reference)

    def body_xy(traj: Tensor, body: int):
        if phase_space:
            return traj[:, 0], traj[:, 1]
        return traj[:, 2 * body], traj[:, 2 * body + 1]

    def source_traj(source: str) -> Tensor:
        return reference if source == "Reference" else predictions[source]

    # Fixed base hue per source -- reference keeps its neutral, predictions use
    # the caller's mapping when given, else the rest of the categorical cycle
    # in order. Each source's hue is then ramped light->dark across bodies, so
    # body 0 is always the lightest shade of that source's color.
    source_base = {"Reference": REFERENCE_COLOR}
    source_base.update(colors if colors else {
        name: CATEGORICAL_COLORS[(i + 1) % len(CATEGORICAL_COLORS)]
        for i, name in enumerate(predictions)
    })
    source_shades = {source: _hue_ramp(base, n_bodies) for source, base in source_base.items()}
    body_markers = [MARKER_CYCLE[body % len(MARKER_CYCLE)] for body in range(n_bodies)]

    # Bound the frame by the reference alone, across all its bodies -- a
    # diverging prediction shouldn't be able to zoom the reference out into a
    # speck.
    ref_x = torch.cat([body_xy(reference, body)[0] for body in range(n_bodies)])
    ref_y = torch.cat([body_xy(reference, body)[1] for body in range(n_bodies)])
    x_min, x_max = ref_x.min(), ref_x.max()
    y_min, y_max = ref_y.min(), ref_y.max()
    x_pad = 0.05 * (x_max - x_min + 1e-12)
    y_pad = 0.05 * (y_max - y_min + 1e-12)

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    # Reserve the right margin up front so the outside legend(s) have a fixed
    # spot in every frame -- animation.save can't recompute a tight bbox per frame.
    fig.subplots_adjust(right=0.72)

    ax.set_xlim((x_min - x_pad).item(), (x_max + x_pad).item())
    ax.set_ylim((y_min - y_pad).item(), (y_max + y_pad).item())
    if phase_space:
        ax.set_xlabel("q")
        ax.set_ylabel("p")
        ax.set_title("Phase-space rollout")
    else:
        ax.set_xlabel("q1")
        ax.set_ylabel("q2")
        ax.set_title("Configuration-space rollout")
        ax.set_aspect("equal", adjustable="datalim")

    lines: dict[tuple[str, int], Line2D] = {}
    points: dict[tuple[str, int], Line2D] = {}

    for source in source_base:
        traj = source_traj(source)
        is_reference = source == "Reference"
        linewidth = 2.2 if is_reference else 1.4
        markersize = 7 if is_reference else 5

        for body in range(n_bodies):
            color = source_shades[source][body]
            marker = body_markers[body]

            if trail:
                line, = ax.plot([], [], linewidth=linewidth, color=color, alpha=0.9)
            else:
                x, y = body_xy(traj, body)
                line, = ax.plot(x, y, linewidth=linewidth, color=color, alpha=0.25)

            point, = ax.plot(
                [], [], marker=marker, linestyle="None", color=color,
                markersize=markersize, markeredgecolor=SURFACE, markeredgewidth=0.6,
            )

            lines[(source, body)] = line
            points[(source, body)] = point

    # Two legends stacked in the reserved margin: color -> source, marker shape
    # -> body. The body legend is only meaningful (and only drawn) when there's
    # more than one body to tell apart.
    source_handles = [
        Line2D([0], [0], color=source_shades[source][-1], linewidth=2.2, label=source)
        for source in source_base
    ]
    source_legend = ax.legend(
        handles=source_handles, title="Source",
        loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=7,
        handlelength=1.2, handletextpad=0.35, labelspacing=0.3, borderaxespad=0.0,
    )

    if n_bodies > 1:
        ax.add_artist(source_legend)
        body_handles = [
            Line2D(
                [0], [0], color=TEXT_MUTED, marker=body_markers[body], linestyle="None",
                markersize=6, label=f"Body {body}",
            )
            for body in range(n_bodies)
        ]
        ax.legend(
            handles=body_handles, title="Body",
            loc="upper left", bbox_to_anchor=(1.02, 1.0 - 0.045 * (len(source_handles) + 2)),
            fontsize=7, handlelength=1.2, handletextpad=0.35, labelspacing=0.3, borderaxespad=0.0,
        )

    def all_artists() -> list[Line2D]:
        return list(lines.values()) + list(points.values())

    def init() -> list[Line2D]:
        for line in lines.values():
            if trail:
                line.set_data([], [])
        for point in points.values():
            point.set_data([], [])
        return all_artists()

    def update(frame_idx) -> list[Line2D]:
        for source in source_base:
            traj = source_traj(source)
            for body in range(n_bodies):
                x, y = body_xy(traj, body)
                if trail:
                    lines[(source, body)].set_data(x[: frame_idx + 1], y[: frame_idx + 1])
                points[(source, body)].set_data([x[frame_idx]], [y[frame_idx]])
        return all_artists()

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
        dpi=dpi,
    )

    plt.close(fig)