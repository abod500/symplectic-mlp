from symplectic_mlp.experiments.registry import RunRecord

DEFAULT_IGNORE = {"run_name", "seed"}

# Shorten common long key/value tokens in legend labels. Extend freely as new
# sweep dimensions or config values show up.
KEY_ALIASES = {
    "regularizer": "reg",
    "weight": "w",
    "learning_rate": "lr",
    "hidden_dim": "hidden",
    "n_hidden_layers": "layers",
    "n_steps": "steps",
    "batch_size": "bs",
    "augmentation": "aug",
}

VALUE_ALIASES = {
    "symplectic_estimation": "sym-est",
    "symplectic_mse": "sym-mse",
    "harmonic_oscillator": "harm-osc",
    "residual_mlp": "res-mlp",
    "symplectic_estimation_loss": "symp_est",
    "symplectic_loss": "symp_full",
    "default": "mse",
}


def format_value(value) -> str:
    return VALUE_ALIASES.get(str(value), str(value))


def varying_keys(runs: list[RunRecord], ignore: set[str] | None = None) -> list[str]:
    """Config keys whose value differs across the given runs, excluding always-noisy ones."""
    ignore = DEFAULT_IGNORE if ignore is None else DEFAULT_IGNORE | set(ignore)

    all_keys: set[str] = set()
    for run in runs:
        all_keys.update(run.config.keys())

    varying = []
    for key in sorted(all_keys):
        if key in ignore:
            continue

        values = {repr(run.config.get(key)) for run in runs}
        if len(values) > 1:
            varying.append(key)

    return varying


def short_label(run: RunRecord, keys: list[str]) -> str:
    if not keys:
        return run.run_dir.name or str(run.run_dir)

    short_names = {key: key.rsplit(".", 1)[-1] for key in keys}

    by_short_name: dict[str, list[str]] = {}
    for key, short in short_names.items():
        by_short_name.setdefault(short, []).append(key)

    for short, keys_sharing_it in by_short_name.items():
        if len(keys_sharing_it) > 1:
            for key in keys_sharing_it:
                short_names[key] = key

    for key, short in short_names.items():
        short_names[key] = KEY_ALIASES.get(short, short)

    return ", ".join(f"{short_names[key]}={format_value(run.config.get(key))}" for key in keys)


def label_runs(
    runs: list[RunRecord],
    ignore: set[str] | None = None,
    keys: list[str] | None = None,
) -> list[str]:
    """Short, human-readable labels for `runs`.

    By default, built only from config keys that vary between `runs`. Pass `keys`
    to label on an explicit set of keys instead (e.g. the select filters being
    compared), ignoring any other incidental differences between the runs.
    """
    if keys is None:
        keys = varying_keys(runs, ignore=ignore)
    labels = [short_label(run, keys) for run in runs]

    counts: dict[str, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1

    if any(count > 1 for count in counts.values()):
        seen: dict[str, int] = {}
        for i, label in enumerate(labels):
            if counts[label] > 1:
                seen[label] = seen.get(label, 0) + 1
                labels[i] = f"{label} (#{seen[label]})"

    return labels
