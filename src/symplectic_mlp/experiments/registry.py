from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf


def _flatten(node: Any, prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}

    if isinstance(node, dict):
        for key, value in node.items():
            dotted = f"{prefix}.{key}" if prefix else str(key)
            flat.update(_flatten(value, dotted))
    else:
        flat[prefix] = node

    return flat


def _parse_overrides(overrides_path: Path) -> dict[str, str]:
    if not overrides_path.exists():
        return {}

    parsed: dict[str, str] = {}
    for item in OmegaConf.load(overrides_path):
        item = str(item).lstrip("+~")
        if "=" not in item:
            continue
        key, value = item.split("=", 1)
        parsed[key] = value

    return parsed


@dataclass
class RunRecord:
    run_dir: Path
    config: dict[str, Any]
    overrides: dict[str, str] = field(default_factory=dict)

    @property
    def system(self) -> str | None:
        return self.config.get("system")

    @property
    def model(self) -> str | None:
        return self.config.get("model")

    @property
    def metrics_path(self) -> Path:
        return self.run_dir / "logs" / "metrics.csv"

    def metrics(self):
        import pandas as pd
        return pd.read_csv(self.metrics_path)

    def get(self, key: str, default=None):
        return self.config.get(key, default)


def discover_runs(root: str | Path = "outputs") -> list[RunRecord]:
    root = Path(root)
    records = []

    for hydra_dir in sorted(root.rglob(".hydra")):
        config_path = hydra_dir / "config.yaml"
        if not config_path.exists():
            continue

        run_dir = hydra_dir.parent
        raw_config = OmegaConf.load(config_path)
        # `run_name` interpolates via the `hydra:` resolver, only available inside a live
        # hydra job, so it can't be resolved here and isn't needed for selection/labeling.
        if "run_name" in raw_config:
            del raw_config["run_name"]
        flat_config = _flatten(OmegaConf.to_container(raw_config, resolve=True))

        hydra_yaml_path = hydra_dir / "hydra.yaml"
        if hydra_yaml_path.exists():
            choices = OmegaConf.load(hydra_yaml_path).hydra.runtime.choices
            flat_config["system"] = choices.get("system")
            flat_config["model"] = choices.get("model")

        overrides = _parse_overrides(hydra_dir / "overrides.yaml")

        records.append(RunRecord(run_dir=run_dir, config=flat_config, overrides=overrides))

    return records


class RunRegistry:
    """Runs discovered from a config tree on disk (outputs/<system>/<model>/<key=value>/...)."""

    def __init__(self, runs: list[RunRecord]):
        self.runs = runs

    @classmethod
    def discover(cls, root: str | Path = "outputs") -> "RunRegistry":
        return cls(discover_runs(root))

    def select(self, **filters: Any) -> list[RunRecord]:
        return [
            run for run in self.runs
            if all(run.config.get(key) == value for key, value in filters.items())
        ]

    def tree(self) -> dict:
        """Nest runs by system -> model -> sorted override key=value, mirroring the on-disk layout."""
        root: dict = {}

        for run in self.runs:
            node = root.setdefault(run.system or "?", {})
            node = node.setdefault(run.model or "?", {})

            for key in sorted(run.overrides):
                node = node.setdefault(f"{key}={run.overrides[key]}", {})

            node.setdefault("_runs", []).append(run)

        return root

    def __repr__(self) -> str:
        return f"RunRegistry({len(self.runs)} runs)"
