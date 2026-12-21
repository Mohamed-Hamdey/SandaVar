"""Validated pipeline configuration (pure: no I/O). Every threshold lives here.

Fail fast: a null, a negative number, a missing key, or an unknown key raises
at load time. Sections are frozen so config cannot be mutated at runtime.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

_STRICT = ConfigDict(extra="forbid", frozen=True)


class ModelCfg(BaseModel):
    model_config = _STRICT
    name: str = Field(min_length=1)
    imgsz: int = Field(gt=0)
    half: bool


class SmoothingCfg(BaseModel):
    model_config = _STRICT
    min_cutoff: float = Field(gt=0)
    beta: float = Field(ge=0)
    d_cutoff: float = Field(gt=0)
    kp_conf_min: float = Field(ge=0, le=1)
    gap_fill_sec: float = Field(ge=0)


class ZonesCfg(BaseModel):
    model_config = _STRICT
    head_u_min: float = Field(ge=0)
    head_u_max: float = Field(gt=0)
    head_v_max: float = Field(ge=0)
    torso_u_min: float
    torso_u_max: float
    torso_v_max: float = Field(ge=0)
    thigh_v_max: float = Field(ge=0)

    @model_validator(mode="after")
    def _check_order(self) -> ZonesCfg:
        if self.head_u_max <= self.head_u_min:
            raise ValueError("head_u_max must exceed head_u_min")
        if self.torso_u_max <= self.torso_u_min:
            raise ValueError("torso_u_max must exceed torso_u_min")
        return self


class ClosingCfg(BaseModel):
    model_config = _STRICT
    h_min: float = Field(gt=0)
    p_min: float = Field(gt=0)
    distance_sec: float = Field(gt=0)


class GatesCfg(BaseModel):
    model_config = _STRICT
    extension_min: float = Field(ge=0, le=1)
    proximity_max: float = Field(gt=0)
    approach_cos_min: float = Field(ge=-1, le=1)
    valid_frac_min: float = Field(ge=0, le=1)
    prox_pre_sec: float = Field(ge=0)
    prox_post_sec: float = Field(ge=0)
    contact_pre_sec: float = Field(ge=0)
    contact_post_sec: float = Field(ge=0)
    cooldown_sec: float = 0.5


class ClinchCfg(BaseModel):
    model_config = _STRICT
    hip_dist_max_l: float = Field(gt=0)
    min_dur_sec: float = Field(gt=0)
    wrist_torso_dist_l: float = Field(gt=0)


class RingoutCfg(BaseModel):
    model_config = _STRICT
    margin_m: float = Field(ge=0)
    min_dur_sec: float = Field(gt=0)
    ankle_speed_max_l: float = Field(gt=0)
    simult_sec: float = Field(ge=0)


class FallsCfg(BaseModel):
    model_config = _STRICT
    baseline_sec: float = Field(gt=0)
    drop_l: float = Field(gt=0)
    drop_window_sec: float = Field(gt=0)
    low_hold_sec: float = Field(gt=0)
    takedown_window_sec: float = Field(gt=0)
    standing_tol_l: float = Field(ge=0)
    both_fall_sec: float = Field(gt=0)


class WindowCfg(BaseModel):
    model_config = _STRICT
    pre_sec: float = Field(gt=0)
    post_sec: float = Field(gt=0)


class PipelineConfig(BaseModel):
    model_config = _STRICT
    model: ModelCfg
    smoothing: SmoothingCfg
    zones: ZonesCfg
    closing: ClosingCfg
    gates: GatesCfg
    clinch: ClinchCfg
    ringout: RingoutCfg
    falls: FallsCfg
    window: WindowCfg
    cooldown_sec: float = Field(gt=0)
