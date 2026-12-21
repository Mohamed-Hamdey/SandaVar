"""G0 identity gate: measure red/blue assignment error on real footage.

Pass criteria: separated <= 3%, overlap <= 15%, referee/spectator picks == 0.
Keys: Y correct | N swapped | X wrong-person | Q quit.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sandavar.features.geometry import body_scale
from sandavar.pose.coco import SKELETON_EDGES
from sandavar.scene.fighters import select_fighters
from sandavar.scene.tracker import FighterTracker

POSES = Path("data/poses")
VIDEOS = Path("data/raw_videos")
RINGS = Path("configs/rings")
REG_DIR = Path("data/identity_regression")
TEST_MATCHES = ("mo1.f137", "mo3.f399", "mo8.f399")
SHOTS_PER_MATCH = 3
N_SEP, N_OVL = 100, 50
SEP_L, OVL_L = 1.5, 0.9
SEED = 0
PASS_SEP, PASS_OVL = 0.03, 0.15
DISPLAY_W = 960


def _hips_l(kpts: np.ndarray) -> tuple[np.ndarray, float]:
    return 0.5 * (kpts[11, :2] + kpts[12, :2]), body_scale(kpts)


def _iter_frames(cap: cv2.VideoCapture, frames: np.ndarray):
    """Yield (i, frame) reading sequentially; re-seek only when indices jump."""
    expected = -1
    for i, raw in enumerate(frames):
        fidx = int(raw)
        if fidx != expected:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ret, frame = cap.read()
        expected = fidx + 1
        if ret:
            yield i, frame


def _scan_shot(sp: Path, match: str, poly: np.ndarray | None) -> list[dict[str, Any]]:
    data = np.load(sp)
    frames = data["frames"]
    cap = cv2.VideoCapture(str(VIDEOS / f"{match}.mp4"))
    if not cap.isOpened():
        print(f"  ! cannot open video for {match}", flush=True)
        return []
    tracker = FighterTracker()
    out: list[dict[str, Any]] = []
    for i, frame in _iter_frames(cap, frames):
        sel = select_fighters(data["boxes"][i], data["kpts"][i], frame, ring_polygon=poly)
        tr = tracker.update(sel)
        r, b = tr.get("red"), tr.get("blue")
        if r is None or b is None:
            continue
        hr, lr = _hips_l(r["kpts"])
        hb, lb = _hips_l(b["kpts"])
        if np.isnan(lr) or np.isnan(lb):
            continue
        lm = 0.5 * (lr + lb)
        d = float(np.linalg.norm(hr - hb))
        group = "overlap" if d < OVL_L * lm else ("separated" if d > SEP_L * lm else None)
        if group is None:
            continue
        out.append(
            {
                "shot_id": sp.stem,
                "match": match,
                "frame": int(frames[i]),
                "group": group,
                "rk": r["kpts"],
                "bk": b["kpts"],
                "rb": r["box"],
                "bb": b["box"],
                "carried": (sel.get("red") is None or sel.get("blue") is None),
            }
        )
    cap.release()
    return out


def collect_frames() -> list[dict[str, Any]]:
    rng = random.Random(SEED)
    pool: list[dict[str, Any]] = []
    for match in TEST_MATCHES:
        shots = sorted(POSES.glob(f"{match}_s*.npz"))
        if not shots:
            print(f"[{match}] no poses found", flush=True)
            continue
        picks = [shots[i] for i in rng.sample(range(len(shots)), min(SHOTS_PER_MATCH, len(shots)))]
        ring_path = RINGS / f"{match}.json"
        poly = None
        if ring_path.exists():
            with open(ring_path, encoding="utf-8") as f:
                poly = np.array(json.load(f)["source_points_px"], dtype=np.float32)

            if poly is None:
                print(f"[{match}] ⚠️ WARNING: Ring polygon MISSING! Gate is OFF.", flush=True)
            else:
                print(f"[{match}] Ring polygon loaded: {poly.shape}", flush=True)
        for sp in picks:
            print(f"[{match}] scanning {sp.stem} ...", flush=True)
            rows = _scan_shot(sp, match, poly)
            pool.extend(rows)
            print(f"[{match}] {sp.stem}: {len(rows)} usable frames", flush=True)
    return pool


def draw(rec: dict[str, Any], frame: np.ndarray, i: int, total: int) -> np.ndarray:
    frame = frame.copy()
    for kpts, box, color, tag in (
        (rec["rk"], rec["rb"], (0, 0, 255), "RED"),
        (rec["bk"], rec["bb"], (255, 0, 0), "BLUE"),
    ):
        for a, b in SKELETON_EDGES:
            if kpts[a, 2] > 0.3 and kpts[b, 2] > 0.3:
                cv2.line(
                    frame, tuple(kpts[a, :2].astype(int)), tuple(kpts[b, :2].astype(int)), color, 2
                )
        cv2.putText(
            frame, tag, (int(box[0]), int(box[1]) - 12), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3
        )
    h, w = frame.shape[:2]
    frame = cv2.resize(frame, (DISPLAY_W, int(h * DISPLAY_W / w)))
    cv2.putText(
        frame,
        f"{i + 1}/{total}  [{rec['group']}]  {rec['shot_id']} f{rec['frame']}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        "Y correct | N swapped | X wrong-person | Q quit",
        (10, frame.shape[0] - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
    )
    return frame


def _preload(sample: list[dict[str, Any]]) -> list[np.ndarray | None]:
    """Decode each needed frame once (sequential per shot) so keys feel instant."""
    want: dict[tuple[str, str], dict[int, list[int]]] = {}
    for idx, rec in enumerate(sample):
        want.setdefault((rec["match"], rec["shot_id"]), {}).setdefault(rec["frame"], []).append(idx)
    images: list[np.ndarray | None] = [None] * len(sample)
    done = 0
    for (match, shot_id), fmap in want.items():
        cap = cv2.VideoCapture(str(VIDEOS / f"{match}.mp4"))
        lo, hi = min(fmap), max(fmap)
        cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
        fidx = lo
        while fidx <= hi:
            ret, frame = cap.read()
            if not ret:
                break
            for idx in fmap.get(fidx, []):
                images[idx] = draw(sample[idx], frame, idx, len(sample))
                done += 1
            fidx += 1
        cap.release()
        print(f"  preloaded {shot_id}  ({done}/{len(sample)})", flush=True)
    return images


def main() -> None:
    REG_DIR.mkdir(parents=True, exist_ok=True)
    print("G0: scanning shots (progress below)...", flush=True)
    pool = collect_frames()
    rng = random.Random(SEED)
    sep = [p for p in pool if p["group"] == "separated"]
    ovl = [p for p in pool if p["group"] == "overlap"]
    sample = rng.sample(sep, min(N_SEP, len(sep))) + rng.sample(ovl, min(N_OVL, len(ovl)))
    rng.shuffle(sample)
    print(
        f"Collected {len(sep)} separated / {len(ovl)} overlap; auditing {len(sample)}", flush=True
    )
    if not sample:
        print("No usable frames. Check data/poses, data/raw_videos, configs/rings.")
        return
    print("Pre-loading audit frames...", flush=True)
    images = _preload(sample)

    counts = {"separated": {"n": 0, "err": 0}, "overlap": {"n": 0, "err": 0}}
    referee = 0
    wp = {"carried": 0, "fresh": 0}
    with open(REG_DIR / "manifest.jsonl", "a", encoding="utf-8") as manifest:
        for i, rec in enumerate(sample):
            vis = images[i]
            if vis is None:
                continue
            cv2.imshow("G0 identity audit", vis)
            k = cv2.waitKey(0) & 0xFF
            if k == ord("q"):
                break
            verdict = {ord("y"): "correct", ord("n"): "swapped", ord("x"): "wrong_person"}.get(k)
            if verdict is None:
                continue
            g = rec["group"]
            counts[g]["n"] += 1
            if verdict != "correct":
                counts[g]["err"] += 1
            if verdict == "wrong_person":
                referee += 1
                wp["carried" if rec.get("carried") else "fresh"] += 1
            path = REG_DIR / f"{rec['shot_id']}_f{rec['frame']}_{g}.jpg"
            cv2.imwrite(str(path), vis)
            manifest.write(
                json.dumps(
                    {
                        "path": str(path),
                        "shot_id": rec["shot_id"],
                        "frame": rec["frame"],
                        "group": g,
                        "verdict": verdict,
                        "carried": bool(rec.get("carried")),
                    }
                )
                + "\n"
            )
            manifest.flush()
    cv2.destroyAllWindows()

    print("\n=== G0 RESULTS ===")
    for g in ("separated", "overlap"):
        n, e = counts[g]["n"], counts[g]["err"]
        rate = e / n if n else 0.0
        limit = PASS_SEP if g == "separated" else PASS_OVL
        print(
            f"{g:10s}: {e}/{n} = {rate:.1%}  (pass <= {limit:.0%})  "
            f"{'PASS' if rate <= limit else 'FAIL'}"
        )
    print(f"referee/spectator picks: {referee}  (pass == 0)  {'PASS' if referee == 0 else 'FAIL'}")
    print(f"wrong-person breakdown: carried={wp['carried']}  fresh={wp['fresh']}")
    with open(REG_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump({"counts": counts, "referee": referee, "wrong_person": wp}, f, indent=2)


if __name__ == "__main__":
    main()
