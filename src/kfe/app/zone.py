"""Zone-pass GUI: assign target zones to landed strikes by keyboard.

Usage:
    python -m kfe.app.zone <match_id>
    python -m kfe.app.zone <match_id> --clip 10

Keys:
    H / T / G / N   assign head / torso / thigh / other, then next strike
    SPACE           play a short clip around the strike to judge contact
    ,  /  .         step one frame back / forward
    S or Esc        skip this strike (leave zone null)
    Q               quit (all progress already saved)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

from kfe.data.zones import assign_zone, zone_summary, zones_needed_indices

_ZONE_KEYS = {"h": "head", "t": "torso", "g": "thigh", "n": "other"}
_CANON = Path("data/annotations/canonical")
_PROXIES = Path("data/proxies")
_WIN = "Zone Pass"


def read_rows(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _overlay(frame, match_id: str, n: int, total: int, F: int, cur: int, row: dict) -> None:
    w = frame.shape[1]
    cv2.rectangle(frame, (0, 0), (w, 64), (0, 0, 0), -1)
    cv2.putText(
        frame,
        f"{match_id} [{n + 1}/{total}] strike F={F} view F={cur} {row['cls']} {row['side']}",
        (10, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
    )
    cv2.putText(
        frame,
        "H/T/G/N assign  SPACE play  ,/. step  S skip  Q quit",
        (10, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
    )


def _play_clip(cap, start: int, end: int, fps_delay: int = 40) -> int:
    """Play frames start..end; return the key that interrupted, or -1."""
    for pf in range(max(0, start), end + 1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, pf)
        ok, fr = cap.read()
        if not ok:
            break
        cv2.putText(
            fr, f"playing F={pf}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2
        )
        cv2.imshow(_WIN, fr)
        k = cv2.waitKey(fps_delay) & 0xFF
        if k != 255:
            return k
    return -1


def _report(rows: list[dict], assigned: int, skipped: int) -> None:
    s = zone_summary(rows)
    print(f"\nAssigned this session: {assigned}")
    print(f"Skipped this session:  {skipped}")
    print(
        f"Match zone totals: head={s['head']} torso={s['torso']} "
        f"thigh={s['thigh']} other={s['other']} still-none={s['none']}"
    )


def run_zone_pass(match_id: str, canon: Path, proxies: Path, clip: int) -> None:
    label_path = canon / f"{match_id}.jsonl"
    if not label_path.exists():
        print(f"ERROR: {label_path} not found")
        sys.exit(1)

    rows = read_rows(label_path)
    pending = zones_needed_indices(rows)
    if not pending:
        print(f"{match_id}: no landed strikes need zones")
        return
    print(f"{match_id}: {len(pending)} landed strikes need zones")

    proxy = proxies / f"{match_id}.mp4"
    cap = cv2.VideoCapture(str(proxy))
    if not cap.isOpened():
        print(f"ERROR: cannot open {proxy}")
        sys.exit(1)

    cv2.namedWindow(_WIN, cv2.WINDOW_NORMAL)
    assigned = 0
    skipped = 0

    for n, idx in enumerate(pending):
        row = rows[idx]
        F = row["frame"]
        cur = F
        done = False
        while not done:
            cap.set(cv2.CAP_PROP_POS_FRAMES, cur)
            ok, frame = cap.read()
            if not ok:
                print(f"  WARN: cannot read frame {cur}; skipping")
                skipped += 1
                break
            _overlay(frame, match_id, n, len(pending), F, cur, row)
            cv2.imshow(_WIN, frame)
            key = cv2.waitKey(0) & 0xFF
            ch = chr(key).lower() if 0 <= key < 256 else ""

            if ch in _ZONE_KEYS:
                assign_zone(rows, idx, _ZONE_KEYS[ch])
                assigned += 1
                write_rows(label_path, rows)
                print(f"  [{n + 1}/{len(pending)}] F={F} {row['cls']} -> {_ZONE_KEYS[ch]}")
                done = True
            elif ch == " ":
                k = _play_clip(cap, F - clip, F + clip)
                if k != -1:
                    c2 = chr(k).lower() if 0 <= k < 256 else ""
                    if c2 in _ZONE_KEYS:
                        assign_zone(rows, idx, _ZONE_KEYS[c2])
                        assigned += 1
                        write_rows(label_path, rows)
                        print(f"  [{n + 1}/{len(pending)}] F={F} {row['cls']} -> {_ZONE_KEYS[c2]}")
                        done = True
            elif ch == ",":
                cur = max(0, cur - 1)
            elif ch == ".":
                cur += 1
            elif ch == "s" or key == 27:
                skipped += 1
                print(f"  [{n + 1}/{len(pending)}] F={F} {row['cls']} -> SKIPPED")
                done = True
            elif ch == "q":
                print("\nQuit requested. Progress saved.")
                cap.release()
                cv2.destroyAllWindows()
                _report(rows, assigned, skipped)
                return

    cap.release()
    cv2.destroyAllWindows()
    _report(rows, assigned, skipped)


def main() -> None:
    ap = argparse.ArgumentParser(description="Zone pass for landed strikes")
    ap.add_argument("match_id", help="e.g. mo1.f137")
    ap.add_argument("--clip", type=int, default=8, help="frames around strike for SPACE playback")
    ap.add_argument("--canon", default=str(_CANON))
    ap.add_argument("--proxies", default=str(_PROXIES))
    args = ap.parse_args()
    run_zone_pass(args.match_id, Path(args.canon), Path(args.proxies), args.clip)


if __name__ == "__main__":
    main()
