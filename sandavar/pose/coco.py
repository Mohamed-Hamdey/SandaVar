"""COCO-17 keypoint constants. Single source of truth for joint indices."""

from __future__ import annotations

from enum import IntEnum


class Coco(IntEnum):
    NOSE = 0
    L_EYE = 1
    R_EYE = 2
    L_EAR = 3
    R_EAR = 4
    L_SHOULDER = 5
    R_SHOULDER = 6
    L_ELBOW = 7
    R_ELBOW = 8
    L_WRIST = 9
    R_WRIST = 10
    L_HIP = 11
    R_HIP = 12
    L_KNEE = 13
    R_KNEE = 14
    L_ANKLE = 15
    R_ANKLE = 16


N_KEYPOINTS: int = 17

TORSO: tuple[Coco, ...] = (Coco.L_SHOULDER, Coco.R_SHOULDER, Coco.L_HIP, Coco.R_HIP)
HEAD: tuple[Coco, ...] = (Coco.NOSE, Coco.L_EYE, Coco.R_EYE, Coco.L_EAR, Coco.R_EAR)
SHOULDERS: tuple[Coco, Coco] = (Coco.L_SHOULDER, Coco.R_SHOULDER)
HIPS: tuple[Coco, Coco] = (Coco.L_HIP, Coco.R_HIP)
KNEES: tuple[Coco, Coco] = (Coco.L_KNEE, Coco.R_KNEE)
ANKLES: tuple[Coco, Coco] = (Coco.L_ANKLE, Coco.R_ANKLE)

# Attacking endpoints (hitboxes).
LIMB_ENDPOINTS: tuple[Coco, ...] = (
    Coco.L_WRIST,
    Coco.R_WRIST,
    Coco.L_ANKLE,
    Coco.R_ANKLE,
)

# (root, mid, tip) chains for extension ratios.
ARM_CHAINS: tuple[tuple[Coco, Coco, Coco], ...] = (
    (Coco.L_SHOULDER, Coco.L_ELBOW, Coco.L_WRIST),
    (Coco.R_SHOULDER, Coco.R_ELBOW, Coco.R_WRIST),
)
LEG_CHAINS: tuple[tuple[Coco, Coco, Coco], ...] = (
    (Coco.L_HIP, Coco.L_KNEE, Coco.L_ANKLE),
    (Coco.R_HIP, Coco.R_KNEE, Coco.R_ANKLE),
)

SKELETON_EDGES: tuple[tuple[Coco, Coco], ...] = (
    (Coco.L_SHOULDER, Coco.R_SHOULDER),
    (Coco.L_SHOULDER, Coco.L_HIP),
    (Coco.R_SHOULDER, Coco.R_HIP),
    (Coco.L_HIP, Coco.R_HIP),
    (Coco.L_SHOULDER, Coco.L_ELBOW),
    (Coco.L_ELBOW, Coco.L_WRIST),
    (Coco.R_SHOULDER, Coco.R_ELBOW),
    (Coco.R_ELBOW, Coco.R_WRIST),
    (Coco.L_HIP, Coco.L_KNEE),
    (Coco.L_KNEE, Coco.L_ANKLE),
    (Coco.R_HIP, Coco.R_KNEE),
    (Coco.R_KNEE, Coco.R_ANKLE),
    (Coco.NOSE, Coco.L_SHOULDER),
    (Coco.NOSE, Coco.R_SHOULDER),
)
