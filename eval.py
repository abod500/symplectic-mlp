import hashlib
import time
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import get_original_cwd
import torch

from omegaconf import DictConfig, OmegaConf

from symplectic_mlp.data.trajectory import TrajectoryGenerator
from symplectic_mlp.data.trajectory_cache import load_or_generate_trajectory
from symplectic_mlp.experiments.registry import RunRegistry
from symplectic_mlp.experiments.labels import label_runs, varying_keys, short_label, format_value, KEY_ALIASES
from symplectic_mlp.metrics.jacobian import map_jacobian
from symplectic_mlp.metrics.symplectic import symplectic_error
from symplectic_mlp.factory import load_experiment
from symplectic_mlp.visualization.plots import (
    plot_rollout_time_series,
    plot_symplectic_error,
    plot_energy_time_series,
    plot_all_energies_time_series,
    plot_phase_space_gif,
    plot_rollout_time_histogram,
    sweep_colors
)

# Only these two modules are ever compared for rollout-generation time -- the
# whole point is contrasting ActionMLP's fixed-point solve cost against a
# plain forward pass, so the histogram is only built when both are present.
ROLLOUT_TIME_HIST_MODULES = {"action", "symplectic_loss"}


def _selection_slug(select_filters: dict, ignore: set = frozenset()) -> str:
    parts = []
    for key, value in select_filters.items():
        if key in ignore:
            continue
        text = str(value)
        # A filter value can be a long/nested list (e.g. trajectory.z0) whose
        # str() would blow past filesystem filename limits -- fall back to a
        # short hash of it instead of the literal text.
        if len(text) > 40:
            text = hashlib.sha1(text.encode()).hexdigest()[:8]
        short_key = key.rsplit(".", 1)[-1]
        short_key = KEY_ALIASES.get(short_key, short_key)
        parts.append(f"{short_key}-{text}")
    return "__".join(parts) if parts else "all"


@hydra.main(
    version_base=None,
    config_path="configs",
    config_name="eval"
)
def main(cfg: DictConfig):
    device = torch.device(cfg.device)

    outputs_root = Path(get_original_cwd()) / cfg.outputs_dir
    select_filters = OmegaConf.to_container(cfg.select, resolve=True) if cfg.get("select") else {}

    # Only the select filters given as a list are actually being compared (e.g.
    # loss/trajectory.stride) -- a scalar filter like system/model just narrows the
    # selection, so it shouldn't also show up in every legend entry.
    sweep_keys = [key for key, value in select_filters.items() if isinstance(value, list)]

    def sort_key(run):
        # Sort by the swept values themselves (already typed ints/floats/strings
        # from the config), not the run_dir path string -- "10" < "2" as text
        # would otherwise put stride 10 before stride 2. A run whose config
        # doesn't have a given sweep key at all (e.g. n_probes on a
        # symplectic_loss run) sorts before runs that do, instead of raising
        # when None is compared against an int.
        if sweep_keys:
            return tuple(
                (value is None, value if value is not None else "")
                for value in (run.get(key) for key in sweep_keys)
            )
        return str(run.run_dir)

    registry = RunRegistry.discover(outputs_root)
    runs = sorted(registry.select(**select_filters), key=sort_key)

    if not runs:
        raise RuntimeError(f"No runs under {outputs_root} matched selection: {select_filters}")

    label_ignore = OmegaConf.to_container(cfg.label_ignore, resolve=True) if cfg.get("label_ignore") else []

    # A sweep key still selects/generates its runs as normal -- ignoring it
    # here only means leaving it out of the legend text, not out of the
    # selection.
    legend_keys = [key for key in sweep_keys if key not in label_ignore]
    labels = label_runs(runs, ignore=set(label_ignore), keys=legend_keys or None)

    # With two or more swept dimensions, give hue and shade their own visual
    # channel instead of one flat 8-color cycle: `module` (when it's one of the
    # swept keys) is always the hue -- every run of the same module shares one
    # color family regardless of how many other dimensions are being compared
    # -- and every *other* swept key combines into a single ordinal shade
    # position (light->dark) within that hue. Falls back to the first sweep
    # key as hue when module isn't one of them.
    series_colors = None
    if len(sweep_keys) >= 2:
        hue_key = "module" if "module" in sweep_keys else sweep_keys[0]
        shade_keys = [key for key in sweep_keys if key != hue_key]

        def _hashable(value):
            # A shade key's value may itself be a list (e.g. trajectory.z0
            # selected as a single vector) -- freeze it into a tuple so the
            # combo below can go into a set/dict key.
            if isinstance(value, list):
                return tuple(_hashable(v) for v in value)
            return value

        def shade_sort_key(run):
            return tuple(
                (value is None, _hashable(value) if value is not None else "")
                for value in (run.get(key) for key in shade_keys)
            )

        unique_shade_combos = sorted({shade_sort_key(run) for run in runs})
        shade_rank = {combo: rank for rank, combo in enumerate(unique_shade_combos)}

        hue_values = [run.get(hue_key) for run in runs]
        shade_values = [shade_rank[shade_sort_key(run)] for run in runs]
        series_colors = dict(zip(labels, sweep_colors(hue_values, shade_values)))

    # Hydra already gives this invocation its own timestamped directory
    # (see hydra.run.dir in configs/eval.yaml) -- plots live alongside it, so
    # every eval run gets a fresh, non-overwriting destination automatically.
    slug = _selection_slug(select_filters, ignore=set(label_ignore))
    plots_dir = Path(HydraConfig.get().runtime.output_dir) / "plots" / slug
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Optionally warm-start ActionMLP's fixed-point solve with another trained
    # model's prediction instead of the default y0 = z guess.
    initial_guess_model = None
    if cfg.rollout.get("initial_guess_run"):
        guess_run_dir = Path(get_original_cwd()) / cfg.rollout.initial_guess_run
        _, guess_experiment = load_experiment(run_dir=guess_run_dir, checkpoint_name=cfg.checkpoint)

        guess_experiment.model.to(device)
        guess_experiment.model.eval()
        initial_guess_model = guess_experiment.model

    loaded = {}
    for run, label in zip(runs, labels):
        run_cfg, experiment = load_experiment(
            run_dir=run.run_dir,
            checkpoint_name=cfg.checkpoint
        )

        experiment.model.to(device)
        experiment.model.eval()

        for attr in ("n_fixed_point_iters", "fixed_point_mixing", "fixed_point_tol"):
            override = cfg.rollout.get(attr)
            if override is not None and hasattr(experiment.model, attr):
                setattr(experiment.model, attr, override)

        if initial_guess_model is not None and hasattr(experiment.model, "initial_guess_model"):
            experiment.model.initial_guess_model = initial_guess_model

        loaded[label] = (run_cfg, experiment)

    reference_label = labels[0]
    reference_cfg, reference_experiment = loaded[reference_label]

    # The reference comes straight from the true integrator, never through the
    # (float32) model, so it isn't bound to the model's training precision --
    # always generate it in float64 for the most accurate ground truth available.
    # cfg.rollout.z0 lets an eval run override the initial condition the
    # reference run was trained on (e.g. to check generalization to an unseen
    # z0); null falls back to that run's own trajectory.z0.
    z0_source = cfg.rollout.z0 if cfg.rollout.get("z0") is not None else reference_cfg.trajectory.z0
    z0 = torch.tensor(list(z0_source), dtype=torch.float64)
    reference_generator = TrajectoryGenerator(
        integrator=reference_experiment.integrator,
        n_steps=cfg.rollout.n_steps
    )

    cache_dir = Path(get_original_cwd()) / "data" / "trajectories"

    with torch.no_grad():
        dense_reference = load_or_generate_trajectory(
            cache_dir,
            lambda: reference_generator.generate(z0),
            system=reference_experiment.system,
            dt=reference_cfg.trajectory.dt,
            n_steps=cfg.rollout.n_steps,
            z0=z0,
            # Not physically meaningful on its own, but keeps a precision change
            # from silently reusing a cache entry generated at the old precision.
            dtype=str(z0.dtype),
        )

    stride = reference_cfg.trajectory.stride
    reference_rollout = dense_reference[::stride]
    model_dt = reference_cfg.trajectory.dt * stride

    # Each run may have trained at its own stride, so its rollout advances by its
    # own dt per step -- track that per-label so time axes overlay correctly.
    prediction_dt = {
        label: run_cfg.trajectory.dt * run_cfg.trajectory.stride
        for label, (run_cfg, _) in loaded.items()
    }

    n_bodies = getattr(reference_experiment.system, "n_bodies", None)

    # The reference spans this much physical time; each model's own step is
    # dt*stride, so a fixed step *count* across models (as opposed to a fixed
    # elapsed *time*) would let large-stride runs sail far past the reference's
    # horizon -- match the covered time span instead, not the number of calls.
    reference_duration = (len(reference_rollout) - 1) * model_dt

    rollouts = {}
    symplectic_errors = {}
    rollout_rates = {}

    for label, (run_cfg, experiment) in loaded.items():
        model = experiment.model
        # The reference is float64; the model isn't, so anything handed to it
        # needs to come back down to the model's own dtype first.
        model_dtype = next(model.parameters()).dtype
        rollout_z0 = reference_rollout[0].to(device=device, dtype=model_dtype)
        n_model_steps = max(1, round(reference_duration / prediction_dt[label]))
        generator = TrajectoryGenerator(model, n_steps=n_model_steps)

        if device.type == "cuda":
            torch.cuda.synchronize()
        start_time = time.perf_counter()

        with torch.no_grad():
            rollout = generator.generate(rollout_z0)

        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start_time
        rollout_rates[label] = n_model_steps / elapsed

        rollouts[label] = rollout

        # jacrev(model) differentiates through ActionMLP.forward's fixed-point
        # loop, which for a batch this size (up to n_steps reference states)
        # blows up memory -- it has taken the whole machine down via the OOM
        # killer before. Skip it for these models; the rollout above is still
        # cheap (plain forward calls, no jacobian).
        if hasattr(model, "n_fixed_point_iters"):
            print(f"skipping symplectic error for {label}: fixed-point model")
            continue

        symp_inputs = reference_rollout[:-1].to(device=device, dtype=model_dtype)
        z_batches = [symp_inputs[:-1][i:i+10000] for i in range(0, len(symp_inputs) - 1, 10000)]
        errors = []
        for z_batch in z_batches:
            jac = map_jacobian(
                model,
                z=z_batch,
            )

            error = symplectic_error(
                jac=jac,
                q_dim=reference_experiment.system.q_dim,
            )
            errors.append(error)

        errors = torch.cat(errors)

        print(f"symplectic error for {label} min,max: ", errors.min().item(), errors.max().item())

        symplectic_errors[label] = errors.detach().cpu()


    fig, _ = plot_rollout_time_series(
        reference=reference_rollout,
        predictions=rollouts,
        dt=model_dt,
        q_dim=reference_experiment.system.q_dim,
        n_bodies=n_bodies,
        prediction_dt=prediction_dt,
        colors=series_colors
    )

    fig.savefig(plots_dir / "rollout_time_series.png", dpi=300, bbox_inches="tight")


    fig, _ = plot_symplectic_error(
        errors=symplectic_errors,
        dt=model_dt,
        colors=series_colors
    )
    fig.savefig(plots_dir / "symplectic_error.png", dpi=300, bbox_inches="tight")

    # Rollout throughput comparison (steps/sec): action's per-step fixed-point
    # solve vs. symplectic_loss's plain forward pass. Only built when both
    # modules are actually present in the current selection; the x-axis is
    # whatever other config key varies between just those two modules' runs
    # (e.g. trajectory.stride), auto-detected the same way legend labels are,
    # excluding label_ignore and module itself (module is the hue here).
    run_by_label = dict(zip(labels, runs))
    present_modules = {run.get("module") for run in runs}

    if ROLLOUT_TIME_HIST_MODULES <= present_modules:
        hist_labels = [
            label for label in labels
            if run_by_label[label].get("module") in ROLLOUT_TIME_HIST_MODULES
        ]
        hist_runs = [run_by_label[label] for label in hist_labels]

        # The x-axis dimension is whatever varies *within both* modules' own
        # runs (e.g. trajectory.stride) -- not a plain varying_keys() over the
        # combined set, which would also surface differences that are just
        # inherent to being a different module (model architecture, loss,
        # metrics names, ...) rather than an actual swept comparison axis.
        per_module_varying = [
            set(varying_keys(
                [run for run in hist_runs if run.get("module") == module_name],
                ignore=set(label_ignore) | {"module"},
            ))
            for module_name in ROLLOUT_TIME_HIST_MODULES
        ]
        x_keys = sorted(set.intersection(*per_module_varying))

        x_values = {label: short_label(run_by_label[label], x_keys) for label in hist_labels}
        hue_values = {
            label: format_value(run_by_label[label].get("module"))
            for label in hist_labels
        }

        # Order x categories by their underlying typed values (e.g. stride as
        # an int), not string-sorted -- "50" would otherwise land after "400".
        x_sort_key = {}
        for label in hist_labels:
            run = run_by_label[label]
            x_sort_key.setdefault(
                x_values[label],
                tuple(
                    (value is None, value if value is not None else "")
                    for value in (run.get(key) for key in x_keys)
                ),
            )
        x_order = sorted(x_sort_key, key=x_sort_key.get)

        fig, _ = plot_rollout_time_histogram(
            rates={label: rollout_rates[label] for label in hist_labels},
            x_values=x_values,
            hue_values=hue_values,
            xlabel=", ".join(key.rsplit(".", 1)[-1] for key in x_keys),
            x_order=x_order,
        )
        fig.savefig(plots_dir / "rollout_time_histogram.png", dpi=300, bbox_inches="tight")
    else:
        print(
            f"skipping rollout time histogram: need both {ROLLOUT_TIME_HIST_MODULES} "
            f"in the selection, got {present_modules}"
        )

    fig, _ = plot_energy_time_series(
        reference=reference_rollout,
        trajectories=rollouts,
        dt=model_dt,
        mass=reference_experiment.system.mass,
        potential_energy_fn=reference_experiment.system.potential_energy,
        q_dim=reference_experiment.system.q_dim,
        prediction_dt=prediction_dt,
        colors=series_colors
    )
    fig.savefig(plots_dir / "energy_time_series.png", dpi=300, bbox_inches="tight")

    fig, _ = plot_all_energies_time_series(
        reference=reference_rollout,
        trajectories=rollouts,
        dt=model_dt,
        mass=reference_experiment.system.mass,
        potential_energy_fn=reference_experiment.system.potential_energy,
        q_dim=reference_experiment.system.q_dim,
        prediction_dt=prediction_dt
    )
    fig.savefig(plots_dir / "all_energy_time_series.png", dpi=300, bbox_inches="tight")

    if reference_experiment.system.q_dim == 1:
        gif_path = plots_dir / "phase_space.gif"

        plot_phase_space_gif(
            reference=reference_rollout,
            predictions=rollouts,
            save_path=gif_path,
            dt=model_dt,
            prediction_dt=prediction_dt,
            colors=series_colors,
            fps=100,
            trail=True,
            skip_frames=10
        )

if __name__ == "__main__":
    main()
