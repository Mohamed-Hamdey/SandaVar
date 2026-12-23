"""Minimal frame-accurate event annotator (v1).

Run from the repository root with `python -m kfe.app.annotate`.
The tool reads proxy video only; it intentionally never loads poses, ghosts, or draws overlays.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import yaml
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QColor, QImage, QKeySequence, QPixmap, QShortcut
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)


def find_project_root() -> Path:
    """Find the project root by looking for 'configs/ontology/v1.yaml'."""
    rel_target = Path("configs") / "ontology" / "v1.yaml"

    # Strategy 0: Explicit environment variable override
    env_root = os.environ.get("KFE_ROOT")
    if env_root and (Path(env_root) / rel_target).exists():
        return Path(env_root).resolve()

    # Strategy 1: Search upwards from current working directory
    cwd = Path.cwd().resolve()
    for candidate in (cwd, *cwd.parents):
        if (candidate / rel_target).exists():
            return candidate

    # Strategy 2: Search upwards from this file's location
    resolved = Path(__file__).resolve()
    for parent in resolved.parents:
        if (parent / rel_target).exists():
            return parent

    raise FileNotFoundError(
        "Could not find project root containing 'configs/ontology/v1.yaml'. "
        "Run from the repository root or set KFE_ROOT=E:\\Desktop\\SandaVar."
    )


ROOT = find_project_root()
ONTOLOGY_PATH = ROOT / "configs" / "ontology" / "v1.yaml"
PROXY_DIR = ROOT / "data" / "proxies"
DRAFT_DIR = ROOT / "data" / "annotations" / "drafts"
EXPORT_DIR = ROOT / "data" / "annotations" / "canonical"
SIDE_COLORS = {"red": "#e34b4b", "blue": "#4b82e3"}


def load_hotkeys(path: Path = ONTOLOGY_PATH) -> tuple[dict[str, tuple[str, str]], dict[str, str]]:
    """Return class -> (red, blue) hotkeys and event metadata from ontology."""
    if not path.exists():
        raise FileNotFoundError(f"Ontology file not found: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Ontology YAML must be a mapping")

    event_map: dict[str, tuple[str, str]] = {}
    for name, body in raw.get("instant_events", {}).items():
        pair = body.get("mirror_keys")
        if not pair or set(pair) != {"red", "blue"}:
            raise ValueError(f"{name}: ontology must define mirror_keys.red and mirror_keys.blue")
        event_map[name] = (str(pair["red"]), str(pair["blue"]))

    if not event_map:
        raise ValueError("Ontology contains no events")

    keys = [key.upper() for pair in event_map.values() for key in pair]
    if len(keys) != len(set(keys)):
        raise ValueError("Ontology mirror hotkeys must be unique")

    if "ontology_version" not in raw:
        raise ValueError("Ontology missing 'ontology_version'")

    return event_map, {"ontology_version": str(raw["ontology_version"])}


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Atomically replace a JSONL file, so interruption cannot truncate a draft."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def validate_canonical_jsonl(path: Path) -> int:
    """Validate the v1 instant-event JSONL contract and return its row count."""
    required = {
        "event_id", "video_id", "cls", "side", "t", "frame", "fps", "zone",
        "start_t", "end_t", "source", "tool", "ontology_version", "note",
    }
    count = 0
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {line_no}: invalid JSON: {exc}") from exc
            missing = required - row.keys()
            if missing:
                raise ValueError(f"line {line_no}: missing {sorted(missing)}")
            if row["side"] not in ("red", "blue"):
                raise ValueError(f"line {line_no}: invalid side {row['side']!r}")
            if not isinstance(row["frame"], int) or row["frame"] < 0:
                raise ValueError(f"line {line_no}: frame must be a non-negative integer")
            if float(row["fps"]) <= 0 or abs(float(row["t"]) - row["frame"] / float(row["fps"])) > 1e-6:
                raise ValueError(f"line {line_no}: t must equal frame/fps in seconds")
            count += 1
    return count


class AnnotatorWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("SandaVar Annotator v1")
        self.resize(1440, 900)

        try:
            self.event_keys, self.ontology_meta = load_hotkeys()
        except Exception as e:
            QMessageBox.critical(self, "Configuration Error", str(e))
            sys.exit(1)

        self.video_path: Path | None = None
        self.cap: cv2.VideoCapture | None = None
        self.cap_pos = -1  # Tracks OpenCV's internal next-frame pointer
        self.current_frame = 0
        self.total_frames = 0
        self.fps = 0.0
        self.last_pixmap: QPixmap | None = None
        self.labels: list[dict[str, Any]] = []
        self.playing = False
        self.playback_speed = 1.0

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.advance_playback)

        self._build_ui()
        self._shortcuts()

    def _build_ui(self) -> None:
        root = QWidget(self)
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)

        self.view = QLabel("Open a proxy video from data/proxies")
        self.view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.view.setMinimumHeight(480)
        self.view.setStyleSheet("background:#111;color:white;font-size:18px")
        layout.addWidget(self.view, 3)

        box = QGroupBox("Frame controls")
        row = QHBoxLayout(box)

        self.open_btn = QPushButton("Open proxy")
        self.open_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.open_btn.clicked.connect(self.open_dialog)
        row.addWidget(self.open_btn)

        self.play_btn = QPushButton("Play / pause (Space)")
        self.play_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.play_btn.clicked.connect(self.toggle_play)
        row.addWidget(self.play_btn)

        for title, delta in (("-5", -5), ("-1", -1), ("+1", 1), ("+5", 5)):
            button = QPushButton(title)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.clicked.connect(lambda _=False, d=delta: self.step(d))
            row.addWidget(button)

        self.speed_btn = QPushButton("Speed: 1x")
        self.speed_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.speed_btn.clicked.connect(self.toggle_speed)
        row.addWidget(self.speed_btn)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.slider.valueChanged.connect(self.seek)
        row.addWidget(self.slider, 1)

        self.status = QLabel("Frame — | 0.000 s | — fps")
        row.addWidget(self.status)

        layout.addWidget(box)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Legend Table
        legend = QTableWidget(len(self.event_keys), 3)
        legend.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        legend.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        legend.setHorizontalHeaderLabels(["Ontology event", "Red (left)", "Blue (right)"])
        legend.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for i, (name, keys) in enumerate(self.event_keys.items()):
            legend.setItem(i, 0, QTableWidgetItem(name))
            for col, (side, key) in enumerate(zip(("red", "blue"), keys, strict=True), 1):
                item = QTableWidgetItem(key)
                item.setForeground(QColor(SIDE_COLORS[side]))
                legend.setItem(i, col, item)
        legend.setMaximumHeight(260)
        splitter.addWidget(legend)

        # Labels Table
        labels_box = QWidget()
        labels_layout = QVBoxLayout(labels_box)
        self.table = QTableWidget(0, 4)
        self.table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setHorizontalHeaderLabels(["Frame", "Time (s)", "Side", "Class"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        labels_layout.addWidget(self.table)

        export_btn = QPushButton("Export canonical JSONL")
        export_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        export_btn.clicked.connect(self.export)
        labels_layout.addWidget(export_btn)
        splitter.addWidget(labels_box)

        layout.addWidget(splitter, 2)

    def _shortcuts(self) -> None:
        nav = (
            ("Space", self.toggle_play),
            ("Left", lambda: self.step(-1)),
            ("Right", lambda: self.step(1)),
            ("Shift+Left", lambda: self.step(-5)),
            ("Shift+Right", lambda: self.step(5)),
            ("Ctrl+Z", self.undo),
        )
        for key, callback in nav:
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut)
            shortcut.activated.connect(callback)

        for name, keys in self.event_keys.items():
            for side, key in zip(("red", "blue"), keys, strict=True):
                shortcut = QShortcut(QKeySequence(key), self)
                shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut)
                shortcut.activated.connect(lambda s=side, c=name: self.add_label(s, c))

    def open_dialog(self) -> None:
        start_dir = str(PROXY_DIR) if PROXY_DIR.exists() else str(ROOT)
        name, _ = QFileDialog.getOpenFileName(
            self, "Select proxy", start_dir, "Video (*.mp4 *.mkv *.mov *.avi)"
        )
        if name:
            try:
                self.open_video(Path(name))
            except Exception as exc:
                QMessageBox.critical(self, "Failed to open video", str(exc))

    def open_video(self, path: Path) -> None:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            raise OSError(f"Cannot open video: {path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if total_frames <= 0 or fps <= 0:
            cap.release()
            raise ValueError("Video must report positive frame count and FPS")

        if self.playing:
            self.toggle_play()
        if self.cap:
            self.cap.release()

        self.cap = cap
        self.cap_pos = 0
        self.video_path = path
        self.total_frames = total_frames
        self.fps = fps
        self.current_frame = 0

        self.slider.blockSignals(True)
        self.slider.setRange(0, self.total_frames - 1)
        self.slider.setValue(0)
        self.slider.blockSignals(False)

        self.labels = []
        if self.draft_path.exists():
            self.labels = [
                json.loads(line)
                for line in self.draft_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        self.refresh_table()
        self.show_frame()

    @property
    def draft_path(self) -> Path:
        assert self.video_path is not None
        return DRAFT_DIR / f"{self.video_path.stem}.jsonl"

    def show_frame(self) -> None:
        if not self.cap:
            return
        # Only seek if we are not reading the very next sequential frame
        if self.cap_pos != self.current_frame:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame)

        ok, frame = self.cap.read()
        if not ok:
            return
        self.cap_pos = self.current_frame + 1

        h, w, _ = frame.shape
        image = QImage(frame.data, w, h, frame.strides[0], QImage.Format.Format_BGR888).copy()
        self.last_pixmap = QPixmap.fromImage(image)
        self._render_pixmap()

        self.status.setText(
            f"Frame {self.current_frame}/{self.total_frames - 1} | "
            f"{self.current_frame / self.fps:.3f} s | {self.fps:g} fps"
        )

    def _render_pixmap(self) -> None:
        if self.last_pixmap is not None:
            self.view.setPixmap(
                self.last_pixmap.scaled(
                    self.view.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._render_pixmap()

    def step(self, delta: int) -> None:
        if not self.total_frames:
            return
        self.current_frame = max(0, min(self.total_frames - 1, self.current_frame + delta))
        self.slider.blockSignals(True)
        self.slider.setValue(self.current_frame)
        self.slider.blockSignals(False)
        self.show_frame()

    def seek(self, frame: int) -> None:
        self.current_frame = frame
        self.show_frame()

    def toggle_play(self) -> None:
        if not self.cap:
            return
        self.playing = not self.playing
        self.play_btn.setText("Pause (Space)" if self.playing else "Play (Space)")
        if self.playing and self.fps:
            self.timer.start(max(1, round(1000 / (self.fps * self.playback_speed))))
        else:
            self.timer.stop()

    def toggle_speed(self) -> None:
        self.playback_speed = 0.5 if self.playback_speed == 1.0 else 1.0
        self.speed_btn.setText(f"Speed: {self.playback_speed:g}x")
        if self.playing:
            self.timer.start(max(1, round(1000 / (self.fps * self.playback_speed))))

    def advance_playback(self) -> None:
        if self.current_frame >= self.total_frames - 1:
            self.toggle_play()
        else:
            self.step(1)

    def add_label(self, side: str, cls: str) -> None:
        if not self.video_path:
            return
        label = {
            "video_id": self.video_path.stem,
            "frame": self.current_frame,
            "t": self.current_frame / self.fps,
            "side": side,
            "cls": cls,
        }
        self.labels.append(label)
        self._autosave()
        self.refresh_table()

    def undo(self) -> None:
        if self.labels:
            self.labels.pop()
            self._autosave()
            self.refresh_table()

    def _autosave(self) -> None:
        atomic_write_jsonl(self.draft_path, self.labels)

    def refresh_table(self) -> None:
        self.table.setRowCount(len(self.labels))
        for i, row in enumerate(self.labels):
            values = (row["frame"], f'{row["t"]:.4f}', row["side"], row["cls"])
            for col, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if col == 2 and row["side"] in SIDE_COLORS:
                    item.setForeground(QColor(SIDE_COLORS[row["side"]]))
                self.table.setItem(i, col, item)
        self.table.scrollToBottom()

    def export(self) -> None:
        if not self.video_path or not self.labels:
            QMessageBox.information(self, "Export", "Open a video and add at least one event.")
            return
        records = []
        for i, label in enumerate(self.labels):
            records.append({
                "event_id": f'{label["video_id"]}_{label["frame"]:06d}_{i:04d}',
                "video_id": label["video_id"],
                "cls": label["cls"],
                "side": label["side"],
                "t": label["frame"] / self.fps,
                "frame": label["frame"],
                "fps": self.fps,
                "zone": None,
                "start_t": None,
                "end_t": None,
                "source": "manual",
                "tool": "kfe_annotator_v1",
                "ontology_version": int(self.ontology_meta["ontology_version"]),
                "note": None,
            })
        target = EXPORT_DIR / f"{self.video_path.stem}.jsonl"
        try:
            atomic_write_jsonl(target, records)
            count = validate_canonical_jsonl(target)
            QMessageBox.information(self, "Export", f"Validator accepted {count} rows:\n{target}")
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", str(exc))

    def closeEvent(self, event: Any) -> None:
        self.timer.stop()
        if self.cap:
            self.cap.release()
        event.accept()


def main() -> int:
    app = QApplication(sys.argv)
    window = AnnotatorWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())