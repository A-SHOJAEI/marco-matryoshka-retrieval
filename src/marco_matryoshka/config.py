from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ProjectConfig:
    raw: dict[str, Any]
    path: Path

    @property
    def paths(self) -> dict[str, Any]:
        return self.raw["paths"]

    @property
    def data(self) -> dict[str, Any]:
        return self.raw["data"]

    @property
    def training(self) -> dict[str, Any]:
        return self.raw["training"]

    @property
    def evaluation(self) -> dict[str, Any]:
        return self.raw["evaluation"]

    @property
    def experiments(self) -> dict[str, Any]:
        return self.raw["experiments"]


def load_config(path: str | Path) -> ProjectConfig:
    cfg_path = Path(path).resolve()
    with cfg_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"Config {cfg_path} did not parse to a dictionary.")
    return ProjectConfig(raw=raw, path=cfg_path)


def resolve_path(cfg: ProjectConfig, *parts: str) -> Path:
    root = cfg.path.parent.parent.resolve()
    out = root
    for part in parts:
        out = out / part
    return out
