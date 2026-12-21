"""Physics-based strike candidate generator (spec 7.3-7.4).

Pure functions. Distance is measured to the NEAREST opponent target (head,
torso, thigh) in body-scale L units. Gates (proximity, extension, zone) are
evaluated at the CONTACT frame (min distance after the closing-speed peak),
never at the peak itself.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from sandavar.config import PipelineConfig
from sandavar.core.types import Candidate, FighterTrack, Limb, Side, Technique
from sandavar.features.geometry import classify_zone, torso_axis, zone_coords
from sandavar.pose.coco import Coco

_KP = {
    "l_wrist": Coco.L_WRIST,
    "r_wrist": Coco.R_WRIST,
    "l_ankle": Coco.L_ANKLE,
    "r_ankle": Coco.R_ANKLE,
}
_ROOT = {
    "l_wrist": Coco.L_SHOULDER,
    "r_wrist": Coco.R_SHOULDER,
    "l_ankle": Coco.L_HIP,
    "r_ankle": Coco.R_HIP,
}
_LIMBS: tuple[Limb, ...] = ("l_wrist", "r_wrist", "l_ankle", "r_ankle")
_SIDES: tuple[Side, ...] = ("red", "blue")


def _targets(opp: np.ndarray) -> list[np.ndarray]:
    """Opponent target centers (torso, head, thigh) in image px."""
    a, _n, scale = torso_axis(opp)
    mid_sh = 0.5 * (opp[Coco.L_SHOULDER, :2] + opp[Coco.R_SHOULDER, :2])
    mid_hip = 0.5 * (opp[Coco.L_HIP, :2] + opp[Coco.R_HIP, :2])
    torso = 0.5 * (mid_sh + mid_hip)
    head = mid_sh + 0.4 * scale * a
    thigh = mid_hip - 0.5 * scale * a
    return [torso, head, thigh]


def _distance(track: FighterTrack, att: int, limb: Limb) -> np.ndarray:
    """f32[T]: min distance from limb endpoint to nearest target, in L units."""
    opp = 1 - att
    ki = _KP[limb]
    d = np.full(track.n_frames, np.nan, dtype=np.float32)
    for t in range(track.n_frames):
        if not track.valid[t, att] or not track.valid[t, opp]:
            continue
        e = track.kpts[t, att, ki]
        l_opp = track.body_scale[t, opp]
        if e[2] < 0.3 or np.isnan(l_opp) or l_opp <= 0:
            continue
        tg = _targets(track.kpts[t, opp])
        d[t] = min(float(np.linalg.norm(e[:2] - c)) for c in tg) / l_opp
    return d


def _closing(d: np.ndarray, dt: float) -> np.ndarray:
    """f32[T]: closing speed (L/s); positive = approaching."""
    c = np.full(d.shape[0], np.nan, dtype=np.float32)
    for t in range(1, d.shape[0]):
        if not np.isnan(d[t]) and not np.isnan(d[t - 1]):
            c[t] = -(d[t] - d[t - 1]) / dt
    return c


def _gate(
    track: FighterTrack, cfg: PipelineConfig, slot: int, limb: Limb, d: np.ndarray, pk: int
) -> Candidate | None:
    """Apply contact-time gates; return a Candidate or None."""
    opp = 1 - slot
    fps = track.fps
    ki, ri = _KP[limb], _ROOT[limb]

    lo = max(0, pk - round(cfg.gates.contact_pre_sec * fps))
    hi = min(d.shape[0], pk + round(cfg.gates.contact_post_sec * fps) + 1)
    seg = d[lo:hi]
    if np.all(np.isnan(seg)):
        return None
    ci = lo + int(np.nanargmin(seg))

    plo = max(0, pk - round(cfg.gates.prox_pre_sec * fps))
    phi = min(d.shape[0], pk + round(cfg.gates.prox_post_sec * fps) + 1)
    pseg = d[plo:phi]
    if np.all(np.isnan(pseg)) or float(np.nanmin(pseg)) > cfg.gates.proximity_max:
        return None

    kp = track.kpts[ci, slot]
    l_att = track.body_scale[ci, slot]
    if kp[ki, 2] < 0.3 or kp[ri, 2] < 0.3 or np.isnan(l_att) or l_att <= 0:
        return None
    ext = float(np.linalg.norm(kp[ki, :2] - kp[ri, :2])) / l_att
    if ext < cfg.gates.extension_min:
        return None

    u, v, _ = zone_coords(kp[ki, :2], track.kpts[ci, opp])
    zone = classify_zone(u, v)
    if zone in ("other", "none"):
        return None

    # Clinch detection: if hip distance < 0.5 * L for > 0.5s around contact
    hip_dist = float(np.linalg.norm(
        track.kpts[ci, slot, 11, :2] - track.kpts[ci, opp, 11, :2]
    )) / l_att
    clinch = hip_dist < 0.5

    technique: Technique = "punch" if "wrist" in limb else "kick"
    side: Side = "red" if slot == 0 else "blue"  # Metadata only; ID uses slot
    
    # COLOR-INDEPENDENT ID: uses slot (0/1) instead of side
    cand_id = f"{track.shot_id}_{pk}_{slot}_{limb}"
    
    return Candidate(
        cand_id=cand_id,
        shot_id=track.shot_id,
        match_id=track.shot_id.rsplit("_s", 1)[0],
        t_peak=pk / fps,
        t_contact=ci / fps,
        side=side,
        limb=limb,
        technique=technique,
        zone=zone,
        clinch=clinch,
    )

def find_candidates(track: FighterTrack, cfg: PipelineConfig) -> list[Candidate]:
    """Find strike candidates: closing-speed peaks gated at contact time."""
    dt = 1.0 / track.fps
    n_min = max(1, round(cfg.closing.distance_sec * track.fps))
    out: list[Candidate] = []
    
    for slot in (0, 1):
        for limb in _LIMBS:
            d = _distance(track, slot, limb)
            if np.all(np.isnan(d)):
                continue
            c = np.nan_to_num(_closing(d, dt), nan=0.0)
            peaks, _ = find_peaks(
                c, height=cfg.closing.h_min, prominence=cfg.closing.p_min, distance=n_min
            )
            
            # Dedup: keep only the highest peak within cooldown window
            cooldown_frames = round(cfg.gates.cooldown_sec * track.fps)
            kept_peaks = []
            for pk in peaks:
                if not kept_peaks or pk - kept_peaks[-1] > cooldown_frames:
                    kept_peaks.append(pk)
            
            for pk in kept_peaks:
                cand = _gate(track, cfg, slot, limb, d, int(pk))
                if cand is not None:
                    out.append(cand)
    return out
