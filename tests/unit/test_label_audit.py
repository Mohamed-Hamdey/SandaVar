"""Label audit tests. Hermetic: tiny JSONL and CSV fixtures."""

from __future__ import annotations

from collections import Counter

from kfe.data.label_audit import (
    count_class_per_match,
    duplicates,
    outcome_split,
    pose_coverage,
    validate_rows,
)


def _row(frame: int, cls: str = "kick_landed", side: str = "red", fps: float = 25.0) -> dict:
    return {
        "event_id": f"v_{frame:06d}_{cls}_{side}",
        "video_id": "v",
        "cls": cls,
        "side": side,
        "t": frame / fps,
        "frame": frame,
        "fps": fps,
        "zone": None,
        "start_t": None,
        "end_t": None,
        "source": "manual",
        "tool": "t",
        "ontology_version": 1,
        "note": None,
    }


def test_validate_accepts_good_rows() -> None:
    assert validate_rows([_row(10), _row(20)], "v") == []


def test_validate_flags_time_mismatch() -> None:
    row = _row(10)
    row["t"] = 99.0
    assert any("t != frame/fps" in e for e in validate_rows([row], "v"))


def test_validate_flags_duplicate_event_id() -> None:
    errors = validate_rows([_row(10), _row(10)], "v")
    assert any("duplicate event_id" in e for e in errors)


def test_validate_flags_missing_key() -> None:
    row = _row(10)
    del row["zone"]
    assert any("missing" in e for e in validate_rows([row], "v"))


def test_outcome_split() -> None:
    counts = Counter({"kick_landed": 3, "punch_landed": 2, "punch_blocked": 4, "kick_missed": 1})
    assert outcome_split(counts) == (5, 4, 1)


def test_duplicates_exact_and_near() -> None:
    rows = [_row(100), _row(100), _row(104)]
    exact, near = duplicates(rows, window_s=0.4)
    assert len(exact) == 1
    assert near


def test_duplicates_ignores_different_side() -> None:
    exact, near = duplicates([_row(100, side="red"), _row(102, side="blue")])
    assert exact == []
    assert near == []


def test_pose_coverage_three_cases() -> None:
    shots = [
        {"shot_id": "v_s001", "start_sec": "0.0", "end_sec": "4.0"},
        {"shot_id": "v_s002", "start_sec": "4.0", "end_sec": "6.0"},
    ]
    rows = [_row(25), _row(125), _row(500)]
    cov = pose_coverage(rows, shots, {"v_s001"})
    assert cov["ok"] == 1
    assert cov["no_pose"] == 1
    assert cov["no_shot"] == 1


def test_pose_coverage_flags_shot_without_poses() -> None:
    shots = [{"shot_id": "v_s002", "start_sec": "0.0", "end_sec": "4.0"}]
    cov = pose_coverage([_row(25)], shots, {"v_s001"})
    assert cov["no_pose"] == 1


def test_count_class_per_match() -> None:
    rows_by_match = {
        "a": [_row(1, cls="fall"), _row(2, cls="fall"), _row(3)],
        "b": [_row(1, cls="fall")],
        "c": [],
    }
    assert count_class_per_match(rows_by_match, "fall") == {"a": 2, "b": 1, "c": 0}
