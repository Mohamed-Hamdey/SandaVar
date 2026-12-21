"""Thin shell: read YAML from disk and validate into PipelineConfig."""

from __future__ import annotations

from pathlib import Path

import yaml

from sandavar.config import PipelineConfig


def load_config(path: str | Path) -> PipelineConfig:
    """Load and validate pipeline.yaml. Raises on any invalid config."""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"config root must be a mapping, got {type(data).__name__}")
    return PipelineConfig.model_validate(data)
