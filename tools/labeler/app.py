"""FastAPI backend for the KungfuEyes annotation tool."""

from __future__ import annotations

import json
from pathlib import Path

import orjson
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

app = FastAPI()

DATA_DIR = Path("data")
CLIPS_DIR = DATA_DIR / "clips"
LABELS_FILE = DATA_DIR / "labels.jsonl"
CANDIDATES_FILE = DATA_DIR / "candidates.json"

CLIPS_DIR.mkdir(parents=True, exist_ok=True)


class LabelPayload(BaseModel):
    cand_id: str
    effective: bool
    side: str
    technique: str
    zone: str
    reason: str | None = None
    skipped: bool = False


def _load_candidates() -> list[dict]:
    if not CANDIDATES_FILE.exists():
        return []
    with open(CANDIDATES_FILE) as f:
        return json.load(f)


def _load_labeled_ids() -> set[str]:
    if not LABELS_FILE.exists():
        return set()
    labeled = set()
    with open(LABELS_FILE, "rb") as f:
        for line in f:
            if line.strip():
                rec = orjson.loads(line)
                if not rec.get("skipped", False) and not rec.get("undone", False):
                    labeled.add(rec["cand_id"])
    return labeled


@app.get("/next")
def get_next(mode: str = "review"):
    cands = _load_candidates()
    labeled = _load_labeled_ids()
    unlabeled = [c for c in cands if c["cand_id"] not in labeled]
    if not unlabeled:
        return {"done": True}

    curr = unlabeled[0]
    preloads = [c["cand_id"] for c in unlabeled[1:6]]

    return {
        "done": False,
        "cand_id": curr["cand_id"],
        "clip_url": f"/clips/{curr['cand_id']}.mp4",
        "prefill": {
            "side": curr["side"],
            "technique": curr["technique"],
            "zone": curr["zone"],
        },
        "preloads": [f"/clips/{cid}.mp4" for cid in preloads],
    }


@app.post("/label")
def post_label(payload: LabelPayload):
    rec = payload.model_dump()
    with open(LABELS_FILE, "ab") as f:
        f.write(orjson.dumps(rec) + b"\n")
    return {"ok": True}


@app.post("/undo")
def post_undo():
    return {"ok": True}


@app.get("/stats")
def get_stats():
    cands = _load_candidates()
    labeled = _load_labeled_ids()
    return {"total": len(cands), "labeled": len(labeled), "remaining": len(cands) - len(labeled)}


app.mount("/clips", StaticFiles(directory=str(CLIPS_DIR)), name="clips")
app.mount("/static", StaticFiles(directory=str(Path(__file__).parent / "static")), name="static")


@app.get("/")
def root():
    return FileResponse(Path(__file__).parent / "static" / "index.html")
