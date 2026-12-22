"""ffprobe inventory (Plan C sec.6.1).

Parsing is pure and tested without ffmpeg. The shell call is isolated in
run_ffprobe so the rest of the module stays testable.

Honesty note: r_frame_rate vs avg_frame_rate disagreement is a *signal* of
variable frame rate, not proof. Definitive VFR detection needs a packet scan,
which R1.3 does when building proxies.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

_STRICT = ConfigDict(extra="forbid", frozen=True)


class VideoProbe(BaseModel):
    """One row of the media inventory."""

    model_config = _STRICT

    video_id: str
    path: str
    codec: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    pix_fmt: str
    r_frame_rate: str
    avg_frame_rate: str
    fps: float = Field(gt=0)
    duration: float = Field(gt=0)
    start_time: float
    nb_frames: int | None
    expected_frames: int
    frame_delta: int | None
    rate_mismatch: bool
    has_audio: bool
    nb_read_packets: int | None = None
    nb_read_frames: int | None = None


def _rate(value: str) -> float:
    """Evaluate an ffprobe rational like '30000/1001'. Return 0.0 if unusable."""
    if not value or value in {"N/A", "0/0"}:
        return 0.0
    if "/" not in value:
        try:
            return float(value)
        except ValueError:
            return 0.0
    num, _, den = value.partition("/")
    try:
        n, d = float(num), float(den)
    except ValueError:
        return 0.0
    return n / d if d else 0.0


def _num(value: object) -> float | None:
    if value is None or value == "N/A":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int(value: object) -> int | None:
    number = _num(value)
    return int(number) if number is not None else None


def parse_probe(video_id: str, path: str, payload: dict) -> VideoProbe:
    """Turn ffprobe JSON into a validated record. Raises on unusable input."""
    streams = payload.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise ValueError(f"{video_id}: no video stream")

    fmt = payload.get("format") or {}
    r_rate = str(video.get("r_frame_rate", "0/0"))
    avg_rate = str(video.get("avg_frame_rate", "0/0"))
    fps = _rate(avg_rate) or _rate(r_rate)
    if fps <= 0:
        raise ValueError(f"{video_id}: cannot determine frame rate")

    duration = _num(video.get("duration")) or _num(fmt.get("duration"))
    if duration is None or duration <= 0:
        raise ValueError(f"{video_id}: cannot determine duration")

    nb_frames = _int(video.get("nb_frames"))
    expected = round(duration * fps)
    start = _num(video.get("start_time")) or 0.0

    return VideoProbe(
        video_id=video_id,
        path=path,
        codec=str(video.get("codec_name", "unknown")),
        width=int(video["width"]),
        height=int(video["height"]),
        pix_fmt=str(video.get("pix_fmt", "unknown")),
        r_frame_rate=r_rate,
        avg_frame_rate=avg_rate,
        fps=fps,
        duration=duration,
        start_time=start,
        nb_frames=nb_frames,
        expected_frames=expected,
        frame_delta=(nb_frames - expected) if nb_frames is not None else None,
        rate_mismatch=r_rate != avg_rate,
        has_audio=any(s.get("codec_type") == "audio" for s in streams),
    )


def run_ffprobe(path: Path) -> dict:
    """The only shell call in this module."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-print_format", "json",
            "-show_format", "-show_streams",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path.name}: {result.stderr.strip()}")
    return json.loads(result.stdout)


def probe_video(path: Path) -> VideoProbe:
    return parse_probe(path.stem, str(path), run_ffprobe(path))


def parse_count(payload: dict) -> tuple[int | None, int | None]:
    """Read measured counts from ffprobe -count_packets / -count_frames."""
    streams = payload.get("streams") or []
    if not streams:
        return None, None
    stream = streams[0]
    return _int(stream.get("nb_read_packets")), _int(stream.get("nb_read_frames"))


def run_count(path: Path, *, decode: bool) -> dict:
    """Measured counts. Packets are container-level (fast); frames require decode."""
    flag = "-count_frames" if decode else "-count_packets"
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            flag,
            "-show_entries", "stream=nb_read_packets,nb_read_frames",
            "-print_format", "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe count failed for {path.name}: {result.stderr.strip()}")
    return json.loads(result.stdout)


def with_counts(probe: VideoProbe, packets: int | None, frames: int | None) -> VideoProbe:
    return probe.model_copy(update={"nb_read_packets": packets, "nb_read_frames": frames})


def measured_frames(probe: VideoProbe) -> int | None:
    """Prefer decoded frames; fall back to packets (equal for CFR video-only)."""
    return probe.nb_read_frames if probe.nb_read_frames is not None else probe.nb_read_packets


def frame_count_status(probe: VideoProbe) -> str:
    if (
        probe.nb_read_frames is not None
        and probe.nb_read_packets is not None
        and probe.nb_read_frames != probe.nb_read_packets
    ):
        return "PACKET/FRAME MISMATCH (VFR suspect)"
    measured = measured_frames(probe)
    if measured is None:
        return "unmeasured"
    drift = measured - probe.expected_frames
    return "ok" if drift == 0 else f"drift {drift:+d} vs duration*fps"


def to_markdown(probes: list[VideoProbe]) -> str:
    header = (
        "| video_id | codec | res | fps | duration_s | packets | frames | expected |"
        " status | audio |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
    )
    rows = [
        f"| {p.video_id} | {p.codec} | {p.width}x{p.height} | {p.fps:.3f} |"
        f" {p.duration:.2f} | {p.nb_read_packets} | {p.nb_read_frames} |"
        f" {p.expected_frames} | {frame_count_status(p)} | {p.has_audio} |"
        for p in sorted(probes, key=lambda x: x.video_id)
    ]
    return header + "\n".join(rows) + "\n"