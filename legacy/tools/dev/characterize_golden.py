"""Characterize golden shots: hash track arrays + candidate lists (D1b).

Run BEFORE migration and AFTER; hashes must be identical.
Do NOT regenerate tracks or candidates between the two runs.

Usage:
  python tools/dev/characterize_golden.py --out tests/regression/golden
  python tools/dev/characterize_golden.py --compare tests/regression/golden
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

GOLDEN_SHOTS = ("mo1.f137_s007", "mo1.f137_s002", "mo1.f137_s029")
TRACKS = Path("data/tracks")
CANDIDATES = Path("data/candidates.json")


def _hash_array(a: np.ndarray) -> str:
    c = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(f"{c.shape}|{c.dtype.str}".encode())
    h.update(c.tobytes())
    return h.hexdigest()


def characterize(shot_id: str, cands: list[dict[str, Any]]) -> dict[str, Any]:
    with np.load(TRACKS / f"{shot_id}.npz") as z:
        arrays = {k: _hash_array(z[k]) for k in sorted(z.files)}
    mine = sorted(
        (c for c in cands if c["shot_id"] == shot_id),
        key=lambda c: c["cand_id"],
    )
    blob = json.dumps(mine, sort_keys=True, separators=(",", ":"))
    return {
        "shot_id": shot_id,
        "n_candidates": len(mine),
        "arrays": arrays,
        "candidates_sha256": hashlib.sha256(blob.encode()).hexdigest(),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("tests/regression/golden"))
    p.add_argument("--compare", type=Path, default=None)
    args = p.parse_args()

    cands = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    now = {s: characterize(s, cands) for s in GOLDEN_SHOTS}

    if args.compare is None:
        args.out.mkdir(parents=True, exist_ok=True)
        for s, rec in now.items():
            (args.out / f"{s}.json").write_text(
                json.dumps(rec, indent=2, sort_keys=True), encoding="utf-8"
            )
            print(f"{s}: {rec['n_candidates']} candidates, {len(rec['arrays'])} arrays hashed")
        print(f"wrote {len(now)} golden records to {args.out}")
        return

    bad: list[str] = []
    for s, rec in now.items():
        old = json.loads((args.compare / f"{s}.json").read_text(encoding="utf-8"))
        if old != rec:
            bad.append(s)
            print(f"MISMATCH {s}\n  before={old}\n  after ={rec}")
    if bad:
        raise SystemExit(f"golden mismatch: {bad}")
    print(f"OK: {len(now)} golden shots byte-identical")


if __name__ == "__main__":
    main()
