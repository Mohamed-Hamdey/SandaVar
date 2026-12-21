from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError
from sandavar.config import PipelineConfig
from sandavar.io.config_io import load_config

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "pipeline.yaml"


def _valid_dict() -> dict[str, Any]:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_valid_config_loads() -> None:
    cfg = load_config(CONFIG_PATH)
    assert cfg.smoothing.beta == 0.05
    assert cfg.cooldown_sec == 0.4


def test_null_fails() -> None:
    data = _valid_dict()
    data["smoothing"]["beta"] = None
    with pytest.raises(ValidationError):
        PipelineConfig.model_validate(data)


def test_negative_fails() -> None:
    data = _valid_dict()
    data["closing"]["h_min"] = -1.0
    with pytest.raises(ValidationError):
        PipelineConfig.model_validate(data)


def test_missing_key_fails() -> None:
    data = _valid_dict()
    del data["cooldown_sec"]
    with pytest.raises(ValidationError):
        PipelineConfig.model_validate(data)


def test_extra_key_fails() -> None:
    data = _valid_dict()
    data["unknown"] = 1
    with pytest.raises(ValidationError):
        PipelineConfig.model_validate(data)
