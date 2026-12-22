"""Parser tests. No ffmpeg required: payloads are fixtures."""

from __future__ import annotations

import pytest

from kfe.media.probe import (
    frame_count_status,
    measured_frames,
    parse_count,
    parse_probe,
    to_markdown,
    with_counts,
)


def _payload(codec: str = "h264", **video: object) -> dict:
    stream = {
        "codec_type": "video",
        "codec_name": codec,
        "width": 1920,
        "height": 1080,
        "pix_fmt": "yuv420p",
        "r_frame_rate": "30/1",
        "avg_frame_rate": "30/1",
        "nb_frames": "20130",
        "duration": "671.000000",
        "start_time": "0.000000",
    }
    stream.update(video)
    return {"streams": [stream], "format": {"duration": "671.000000"}}


def test_parses_h264() -> None:
    probe = parse_probe("mo1.f137", "x.mp4", _payload())
    assert probe.codec == "h264"
    assert probe.fps == 30.0
    assert probe.nb_frames == 20130
    assert probe.expected_frames == 20130
    assert probe.frame_delta == 0
    assert probe.rate_mismatch is False
    assert probe.has_audio is False


def test_ntsc_rate_and_av1() -> None:
    payload = _payload("av1", r_frame_rate="30000/1001", avg_frame_rate="30000/1001")
    probe = parse_probe("mo3.f399", "x.mp4", payload)
    assert probe.codec == "av1"
    assert probe.fps == pytest.approx(29.97, abs=0.01)


def test_rate_mismatch_flagged() -> None:
    probe = parse_probe("v", "x.mp4", _payload(r_frame_rate="60/1"))
    assert probe.rate_mismatch is True


def test_absent_frame_count_is_not_invented() -> None:
    payload = _payload()
    del payload["streams"][0]["nb_frames"]
    probe = parse_probe("v", "x.mp4", payload)
    assert probe.nb_frames is None
    assert probe.frame_delta is None


def test_audio_stream_detected() -> None:
    payload = _payload()
    payload["streams"].append({"codec_type": "audio", "codec_name": "opus"})
    assert parse_probe("v", "x.mp4", payload).has_audio is True


def test_no_video_stream_raises() -> None:
    with pytest.raises(ValueError, match="no video stream"):
        parse_probe("v", "x.mp4", {"streams": [{"codec_type": "audio"}]})


def test_zero_rate_raises() -> None:
    with pytest.raises(ValueError, match="frame rate"):
        parse_probe("v", "x.mp4", _payload(r_frame_rate="0/0", avg_frame_rate="0/0"))


def test_markdown_has_row() -> None:
    probe = parse_probe("mo1.f137", "x.mp4", _payload())
    assert "mo1.f137" in to_markdown([probe])

def test_parse_count_packets_only() -> None:
    payload = {"streams": [{"nb_read_packets": "16774"}]}
    assert parse_count(payload) == (16774, None)


def test_parse_count_both() -> None:
    payload = {"streams": [{"nb_read_packets": "16774", "nb_read_frames": "16774"}]}
    assert parse_count(payload) == (16774, 16774)


def test_parse_count_empty() -> None:
    assert parse_count({"streams": []}) == (None, None)


def test_status_unmeasured() -> None:
    probe = parse_probe("v", "x.mp4", _payload())
    assert frame_count_status(probe) == "unmeasured"
    assert measured_frames(probe) is None


def test_status_ok_when_measured_matches() -> None:
    probe = with_counts(parse_probe("v", "x.mp4", _payload()), 20130, None)
    assert frame_count_status(probe) == "ok"
    assert measured_frames(probe) == 20130


def test_status_reports_drift() -> None:
    probe = with_counts(parse_probe("v", "x.mp4", _payload()), 20140, None)
    assert frame_count_status(probe) == "drift +10 vs duration*fps"


def test_status_flags_packet_frame_mismatch() -> None:
    probe = with_counts(parse_probe("v", "x.mp4", _payload()), 20130, 20100)
    assert "MISMATCH" in frame_count_status(probe)


def test_decoded_frames_preferred_over_packets() -> None:
    probe = with_counts(parse_probe("v", "x.mp4", _payload()), 20130, 20128)
    assert measured_frames(probe) == 20128