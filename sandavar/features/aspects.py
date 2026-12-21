"""Feature registry and aspect-based feature computation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np

from sandavar.core.types import FeatureSpec, Window

# Type aliases for groups
AspectGroup = Literal["attack", "defense", "displacement", "context"]


class FeatureRegistry:
    """Manages feature functions grouped by aspect."""

    def __init__(self):
        self._specs: dict[AspectGroup, list[FeatureSpec]] = {
            "attack": [],
            "defense": [],
            "displacement": [],
            "context": [],
        }

    def register(self, spec: FeatureSpec) -> None:
        self._specs[spec.group].append(spec)

    def compute_all(self, window: Window) -> dict[str, float]:
        """Compute all registered features for a given window."""
        features = {}
        for _group, specs in self._specs.items():
            for spec in specs:
                try:
                    val = spec.fn(window)
                    features[spec.name] = val if not np.isnan(val) else 0.0
                except Exception:
                    features[spec.name] = 0.0
        return features


# --- Initialize Global Registry ---
REGISTRY = FeatureRegistry()


def _register(name: str, group: AspectGroup, fn: Callable[[Window], float]):
    REGISTRY.register(FeatureSpec(name=name, group=group, fn=fn))


# --- ATTACK FEATURES ---
def _peak_closing(w: Window) -> float:
    # Simplified: max speed of limb endpoint
    kp_idx = {"l_wrist": 9, "r_wrist": 10, "l_ankle": 15, "r_ankle": 16}[w.limb]
    speeds = np.linalg.norm(np.gradient(w.att[:, kp_idx, :2], axis=0), axis=1)
    return float(np.nanmax(speeds) / w.l_att) if w.l_att > 0 else 0.0


def _extension_contact(w: Window) -> float:
    kp_idx = {"l_wrist": 9, "r_wrist": 10, "l_ankle": 15, "r_ankle": 16}[w.limb]
    root_idx = {"l_wrist": 5, "r_wrist": 6, "l_ankle": 11, "r_ankle": 12}[w.limb]
    dist = np.linalg.norm(w.att[w.i_contact, kp_idx, :2] - w.att[w.i_contact, root_idx, :2])
    return float(dist / w.l_att) if w.l_att > 0 else 0.0


_register("peak_closing", "attack", _peak_closing)
_register("extension_contact", "attack", _extension_contact)


# --- DEFENSE FEATURES ---
def _guard_dist(w: Window) -> float:
    # Min distance from opponent wrists to attacker limb at contact
    opp_wrists = w.deff[w.i_contact, [9, 10], :2]
    kp_idx = {"l_wrist": 9, "r_wrist": 10, "l_ankle": 15, "r_ankle": 16}[w.limb]
    att_pt = w.att[w.i_contact, kp_idx, :2]
    dists = np.linalg.norm(opp_wrists - att_pt, axis=1)
    return float(np.min(dists) / w.l_def) if w.l_def > 0 else 0.0


_register("guard_dist", "defense", _guard_dist)


# --- DISPLACEMENT FEATURES ---
def _opp_hip_drop(w: Window) -> float:
    # Drop in opponent hip height after contact
    hip_y_pre = np.nanmean(w.deff[w.i_contact - 3 : w.i_contact, [11, 12], 1])
    hip_y_post = np.nanmean(w.deff[w.i_contact : w.i_contact + 3, [11, 12], 1])
    # y grows downward, so drop = post - pre
    return float((hip_y_post - hip_y_pre) / w.l_def) if w.l_def > 0 else 0.0


_register("opp_hip_drop", "displacement", _opp_hip_drop)


# --- CONTEXT FEATURES ---
def _fighter_dist(w: Window) -> float:
    # Distance between fighter centers at contact
    att_center = np.nanmean(w.att[w.i_contact, [11, 12], :2], axis=0)
    def_center = np.nanmean(w.deff[w.i_contact, [11, 12], :2], axis=0)
    return float(np.linalg.norm(att_center - def_center) / w.l_att) if w.l_att > 0 else 0.0


_register("fighter_dist", "context", _fighter_dist)
