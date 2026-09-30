from __future__ import annotations

import hashlib
import json
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, Callable

import torch
from omegaconf import OmegaConf
from torch import Tensor


def _to_jsonable(value: Any) -> Any:
    if OmegaConf.is_config(value):
        return _to_jsonable(OmegaConf.to_container(value, resolve=True))
    if is_dataclass(value) and not isinstance(value, type):
        return {
            "__class__": type(value).__name__,
            **{f.name: _to_jsonable(getattr(value, f.name)) for f in fields(value)},
        }
    if isinstance(value, Tensor):
        return value.tolist()
    if isinstance(value, dict):
        return {k: _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    return value


def load_or_generate_trajectory(
    cache_dir: str | Path,
    generate: Callable[[], Tensor],
    **params: Any,
) -> Tensor:
    """Reuse the cached rollout under `cache_dir` when its recorded params match `params`;
    otherwise generate a fresh one with `generate` and cache it there."""
    cache_dir = Path(cache_dir)
    key = {name: _to_jsonable(value) for name, value in params.items()}
    digest = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()
    cache_path = cache_dir / f"{digest}.pt"

    if cache_path.exists():
        cached = torch.load(cache_path, weights_only=False)
        if cached["params"] == key:
            print(f"[trajectory_cache] cache hit ({cache_path.name}) -- reusing cached trajectory")
            return cached["trajectory"]

    print(f"[trajectory_cache] cache miss ({cache_path.name}) -- generating new trajectory")
    trajectory = generate()

    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"params": key, "trajectory": trajectory}, cache_path)

    return trajectory
