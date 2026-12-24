"""Typer CLI (Plan C sec.8): every tool is a command, not a script."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Annotated

import typer

from kfe.core.types import Event
from kfe.data.label_audit import build_audit, count_class_per_match, read_jsonl
from kfe.media.probe import (
    frame_count_status,
    parse_count,
    probe_video,
    run_count,
    to_markdown,
    with_counts,
)
from kfe.perception.align import (
    alignment_deltas,
    convention_histogram,
    read_shots,
    unmatched_ids,
)
from kfe.perception.audit import (
    audit_file,
    covered_seconds,
    cross_check,
    match_summary,
    persons_histogram,
)
from kfe.rules.scoring import RulesEngine

app = typer.Typer(help="KungfuEyes", no_args_is_help=True)
media = typer.Typer(help="Media foundation", no_args_is_help=True)
app.add_typer(media, name="media")
perception = typer.Typer(help="Perception cache", no_args_is_help=True)
app.add_typer(perception, name="perception")
data = typer.Typer(help="Canonical labels", no_args_is_help=True)
app.add_typer(data, name="data")

_DEFAULT_CANON = Path("data/annotations/canonical")
_DEFAULT_PROBE_CSV = Path("data/media/probe.csv")

_DEFAULT_POSES = Path("data/poses")
_DEFAULT_PERCEPTION_OUT = Path("data/perception")
_DEFAULT_SHOTS = Path("data/shots.csv")

_DEFAULT_VIDEOS = Path("data/raw_videos")
_DEFAULT_OUT = Path("data/media")


@media.command("probe")
def media_probe(
    videos: Annotated[Path, typer.Option(help="Source video directory")] = _DEFAULT_VIDEOS,
    out: Annotated[Path, typer.Option(help="Output directory")] = _DEFAULT_OUT,
    count: Annotated[bool, typer.Option("--count/--no-count", help="Count packets")] = True,
    decode: Annotated[
        bool, typer.Option("--decode/--no-decode", help="Decode frame count")
    ] = False,
) -> None:
    """Probe every video and write the measured media inventory."""
    paths = sorted(videos.glob("*.mp4"))
    if not paths:
        typer.echo(f"no .mp4 found in {videos}")
        raise typer.Exit(code=1)

    probes = []
    for path in paths:
        try:
            probe = probe_video(path)
            if count or decode:
                packets, frames = parse_count(run_count(path, decode=decode))
                probe = with_counts(probe, packets, frames)
            probes.append(probe)
        except (RuntimeError, ValueError) as exc:
            typer.echo(f"FAIL {path.name}: {exc}")

    if not probes:
        raise typer.Exit(code=1)

    out.mkdir(parents=True, exist_ok=True)
    fields = list(probes[0].model_dump().keys())
    with (out / "probe.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for probe in probes:
            writer.writerow(probe.model_dump())
    (out / "probe.md").write_text(to_markdown(probes), encoding="utf-8")

    typer.echo(to_markdown(probes))
    total = sum(p.duration for p in probes)
    typer.echo(f"probed {len(probes)}/{len(paths)} -> {out}")
    typer.echo(f"total duration: {total:.2f}s = {total / 60:.2f} min")
    typer.echo(f"codecs: {sorted({p.codec for p in probes})}")
    typer.echo(f"frame rates: {sorted({round(p.fps, 3) for p in probes})}")
    typer.echo(f"resolutions: {sorted({f'{p.width}x{p.height}' for p in probes})}")
    for probe in sorted(probes, key=lambda x: x.video_id):
        status = frame_count_status(probe)
        if status != "ok":
            typer.echo(f"  {probe.video_id}: {status}")


@perception.command("audit")
def perception_audit(
    poses: Annotated[Path, typer.Option(help="Pose cache directory")] = _DEFAULT_POSES,
    videos: Annotated[Path, typer.Option(help="Source video directory")] = _DEFAULT_VIDEOS,
    out: Annotated[Path, typer.Option(help="Output directory")] = _DEFAULT_PERCEPTION_OUT,
) -> None:
    """Audit every pose file and cross-check against the measured video."""
    paths = sorted(poses.glob("*.npz"))
    if not paths:
        typer.echo(f"no .npz found in {poses}")
        raise typer.Exit(code=1)

    probes = {}
    for path in sorted(videos.glob("*.mp4")):
        probe = probe_video(path)
        packets, frames = parse_count(run_count(path, decode=False))
        probes[probe.video_id] = with_counts(probe, packets, frames)

    audits = [audit_file(path) for path in paths]
    out.mkdir(parents=True, exist_ok=True)
    fields = list(audits[0].model_dump().keys())
    with (out / "pose_audit.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for audit in audits:
            writer.writerow(audit.model_dump())

    summary = match_summary(audits, probes)
    (out / "pose_audit.md").write_text(summary, encoding="utf-8")
    typer.echo(summary)

    combos = sorted({(a.pose_backend, a.imgsz) for a in audits})
    typer.echo(f"files: {len(audits)}  (backend, imgsz) combos: {combos}")
    typer.echo(f"persons histogram: {persons_histogram(audits)}")
    thin = [a.shot_id for a in audits if a.persons < 2]
    typer.echo(f"files with <2 person slots: {len(thin)} -> {thin[:20]}")
    typer.echo(f"files with >8 person slots: {sum(1 for a in audits if a.persons > 8)}")
    seconds = covered_seconds(audits, probes)
    typer.echo(f"pose-covered footage: {seconds:.1f}s = {seconds / 60:.2f} min")
    typer.echo(f"persons histogram: {persons_histogram(audits)}")
    thin = [a.shot_id for a in audits if a.persons < 2]
    typer.echo(f"files with <2 person slots: {len(thin)} -> {thin[:20]}")
    typer.echo(f"files with >8 person slots: {sum(1 for a in audits if a.persons > 8)}")
    seconds = covered_seconds(audits, probes)
    typer.echo(f"pose-covered footage: {seconds:.1f}s = {seconds / 60:.2f} min")
    typer.echo(f"dtypes: {sorted({a.kpts_dtype for a in audits})}")
    typer.echo(f"persons dim: {sorted({a.persons for a in audits})}")
    missing = sorted(set(probes) - {a.match_id for a in audits})
    typer.echo(f"matches with video but NO poses: {missing}")

    bad = [
        (a.shot_id, cross_check(a, probes[a.match_id]))
        for a in audits
        if a.match_id in probes and cross_check(a, probes[a.match_id])
    ]
    typer.echo(f"files with cross-check issues: {len(bad)}")
    for shot_id, issues in bad[:15]:
        typer.echo(f"  {shot_id}: {'; '.join(issues)}")


@perception.command("align")
def perception_align(
    poses: Annotated[Path, typer.Option(help="Pose cache directory")] = _DEFAULT_POSES,
    videos: Annotated[Path, typer.Option(help="Source video directory")] = _DEFAULT_VIDEOS,
    shots_csv: Annotated[Path, typer.Option(help="Shot index CSV")] = _DEFAULT_SHOTS,
    out: Annotated[Path, typer.Option(help="Output directory")] = _DEFAULT_PERCEPTION_OUT,
) -> None:
    """Determine the pose/shot boundary convention and report misalignment."""
    shots = read_shots(shots_csv)
    audits = [audit_file(p) for p in sorted(poses.glob("*.npz"))]
    fps_by_match = {}
    for path in sorted(videos.glob("*.mp4")):
        probe = probe_video(path)
        fps_by_match[probe.video_id] = probe.fps

    rows = []
    deltas = []
    for audit in audits:
        shot = shots.get(audit.shot_id)
        fps = fps_by_match.get(audit.match_id)
        if shot is None or fps is None:
            continue
        start_delta, end_delta = alignment_deltas(audit, shot, fps)
        deltas.append((start_delta, end_delta))
        rows.append(
            {
                "shot_id": audit.shot_id,
                "persons": audit.persons,
                "n_frames": audit.n_frames,
                "frame_min": audit.frame_min,
                "frame_max": audit.frame_max,
                "start_sec": shot.start_sec,
                "end_sec": shot.end_sec,
                "start_delta": start_delta,
                "end_delta": end_delta,
            }
        )

    out.mkdir(parents=True, exist_ok=True)
    with (out / "alignment.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    typer.echo(f"joined {len(rows)} of {len(audits)} pose files to shots.csv")
    typer.echo(f"convention histogram: {convention_histogram(deltas)}")
    poses_only, shots_only = unmatched_ids(audits, shots)
    typer.echo(f"pose files with no shot record: {len(poses_only)} -> {poses_only[:10]}")
    typer.echo(f"shots with no pose file: {len(shots_only)}")

    typer.echo("P<2 files with their shot times:")
    for audit in audits:
        shot = shots.get(audit.shot_id)
        if audit.persons < 2 and shot is not None:
            typer.echo(
                f"  {audit.shot_id}: {shot.start_sec:.2f}-{shot.end_sec:.2f}s"
                f" dur={shot.duration_sec:.2f}s frames={audit.n_frames}"
            )


@data.command("audit")
def data_audit(
    canon: Annotated[Path, typer.Option(help="Canonical JSONL directory")] = _DEFAULT_CANON,
    shots: Annotated[Path, typer.Option(help="Shot index CSV")] = _DEFAULT_SHOTS,
    poses: Annotated[Path, typer.Option(help="Pose directory")] = _DEFAULT_POSES,
    probe: Annotated[Path, typer.Option(help="Measured probe CSV")] = _DEFAULT_PROBE_CSV,
) -> None:
    """Audit canonical labels: counts, coverage, duplicates, schema, scoring."""
    from kfe.data.label_audit import to_markdown

    report = build_audit(canon, shots, poses, probe)
    text = to_markdown(report)
    typer.echo(text)
    canon.parent.mkdir(parents=True, exist_ok=True)
    (canon.parent / "label_audit.md").write_text(text, encoding="utf-8")

    engine = RulesEngine()
    typer.echo("\n## Physics scoring (strikes unscored until zone pass)\n")
    typer.echo("| match | red | blue | fall | takedown | ring_out |")
    typer.echo("| --- | --- | --- | --- | --- | --- |")
    grand = {"red": 0, "blue": 0}
    for path in sorted(canon.glob("*.jsonl")):
        events = [
            Event(
                event_id=r["event_id"],
                video_id=r["video_id"],
                cls=r["cls"],
                side=r["side"],
                t=r["t"],
                frame=r["frame"],
                zone=r["zone"],
                start_t=r["start_t"],
                end_t=r["end_t"],
                start_frame=None,
                end_frame=None,
                source=r["source"],
                annotator=r.get("tool", ""),
                session="r3",
                ontology_version=r["ontology_version"],
                ontology_hash="r3",
            )
            for r in read_jsonl(path)
        ]
        totals = engine.score_events(events)
        contrib = {"fall": 0, "takedown": 0, "ring_out": 0}
        for event in events:
            delta = engine.score_event(event)
            if delta is not None and event.cls in contrib:
                contrib[event.cls] += delta.points
        grand["red"] += totals["red"]
        grand["blue"] += totals["blue"]
        typer.echo(
            f"| {path.stem} | {totals['red']} | {totals['blue']} |"
            f" {contrib['fall']} | {contrib['takedown']} | {contrib['ring_out']} |"
        )
    typer.echo(f"\nGRAND red={grand['red']} blue={grand['blue']}")
    typer.echo("NOTE: strikes contribute 0 while zone is null. Not fight scores.")


@data.command("review")
def data_review(
    cls: Annotated[str, typer.Option(help="Event class to review")] = "fall",
    canon: Annotated[Path, typer.Option(help="Canonical JSONL dir")] = _DEFAULT_CANON,
    proxies: Annotated[Path, typer.Option(help="Proxy video dir")] = Path("data/proxies"),
    out: Annotated[Path, typer.Option(help="Output image dir")] = Path("data/review"),
    context: Annotated[int, typer.Option(help="Frames of context")] = 15,
) -> None:
    """One contact sheet per event of a class, for visual QA."""
    import cv2
    import numpy as np

    out_dir = out / cls
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_by_match = {q.stem: read_jsonl(q) for q in sorted(canon.glob("*.jsonl"))}
    per_match = count_class_per_match(rows_by_match, cls)

    total = 0
    for vid in sorted(per_match):
        events = [r for r in rows_by_match[vid] if r["cls"] == cls]
        if not events:
            continue
        proxy = proxies / f"{vid}.mp4"
        if not proxy.exists():
            typer.echo(f"WARN no proxy: {proxy}")
            continue
        cap = cv2.VideoCapture(str(proxy))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for ev in sorted(events, key=lambda r: r["frame"]):
            F, side, fps = ev["frame"], ev["side"], float(ev["fps"])
            strip = []
            for off in (-context, 0, context, 2 * context):
                idx = max(0, min(n_frames - 1, F + off))
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, img = cap.read()
                if not ok:
                    img = np.zeros((270, 480, 3), np.uint8)
                img = cv2.resize(img, (480, 270))
                cv2.putText(
                    img, f"{off:+d}", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2
                )
                strip.append(img)
            sheet = np.hstack(strip)
            head = np.zeros((52, sheet.shape[1], 3), np.uint8)
            cv2.putText(
                head,
                f"{total:02d} {vid} F={F} t={F / fps:.2f}s side={side.upper()}",
                (8, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
            cv2.imwrite(
                str(out_dir / f"{total:03d}_{vid}_{F}_{side}.jpg"), np.vstack([head, sheet])
            )
            total += 1
        cap.release()

    typer.echo(f"wrote {total} contact sheets -> {out_dir}")
    typer.echo("")
    typer.echo(f"| match | {cls} |")
    typer.echo("| --- | --- |")
    for vid in sorted(per_match):
        typer.echo(f"| {vid} | {per_match[vid]} |")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
