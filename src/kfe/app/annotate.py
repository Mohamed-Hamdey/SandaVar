"""
KungfuEyes Minimal Annotation Tool (Plan C R2)
Designed for Event Spotting: One marker per event at exact contact frame.
Keyboard Layout: Mirror (Left=Red, Right=Blue)
"""

import sys
import json
import os
import csv
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import yaml
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QPushButton, QSlider, 
                             QSpinBox, QFileDialog, QMessageBox, QTableWidget, 
                             QTableWidgetItem, QHeaderView, QSplitter, QGroupBox)
from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal, QMutex
from PyQt6.QtGui import QImage, QPixmap, QFont, QKeySequence, QShortcut

# --- Configuration & Constants ---
EVENT_CLASSES = [
    ("punch_landed", "Q", "U"),
    ("punch_blocked", "W", "I"),
    ("punch_missed", "E", "O"),
    ("kick_landed", "A", "J"),
    ("kick_blocked", "S", "K"),
    ("kick_missed", "D", "L"),
    ("takedown", "Z", "M"),
    ("fall", "X", ","),
    ("ring_out", "C", ".")
]

SIDES = {"red": "Red (Left)", "blue": "Blue (Right)"}
COLORS = {"red": (0, 0, 255), "blue": (255, 0, 0), "ghost": (0, 255, 255)}

class VideoWorker(QThread):
    """Thread for non-blocking video frame reading."""
    frame_ready = pyqtSignal(np.ndarray, int)
    
    def __init__(self, video_path, start_frame=0):
        super().__init__()
        self.video_path = video_path
        self.current_frame = start_frame
        self.mutex = QMutex()
        self.running = True
        self.fps = 30.0
        
    def run(self):
        cap = cv2.VideoCapture(str(self.video_path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame)
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        
        while self.running:
            self.mutex.lock()
            target = self.current_frame
            self.mutex.unlock()
            
            cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            ret, frame = cap.read()
            if not ret:
                break
            self.frame_ready.emit(frame, target)
            
            # Small sleep to prevent CPU spike if playing fast
            self.msleep(10) 
            
        cap.release()

class AnnotatorWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("KungfuEyes Annotator - Plan C")
        self.setGeometry(100, 100, 1600, 900)
        
        # State
        self.video_path = None
        self.poses = None
        self.ghosts = [] # List of {'frame': int, 'cls': str, 'side': str}
        self.labels = [] # List of {'frame': int, 'cls': str, 'side': str, 't': float}
        self.current_frame = 0
        self.total_frames = 0
        self.fps = 30.0
        self.playing = False
        self.play_timer = QTimer()
        self.play_timer.timeout.connect(self.next_frame)
        
        self.setup_ui()
        self.setup_shortcuts()
        
    def setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        
        # Top: Video Display
        self.video_label = QLabel("Load Video to Start")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumHeight(500)
        self.video_label.setStyleSheet("background-color: #000; color: #fff; font-size: 20px;")
        layout.addWidget(self.video_label)
        
        # Middle: Controls
        ctrl_box = QGroupBox("Controls")
        ctrl_layout = QHBoxLayout()
        
        self.btn_load = QPushButton("Load Video & Poses")
        self.btn_load.clicked.connect(self.load_project)
        
        self.btn_play = QPushButton("Play/Pause (Space)")
        self.btn_play.clicked.connect(self.toggle_play)
        
        self.btn_prev = QPushButton("Prev (-1)")
        self.btn_prev.clicked.connect(lambda: self.step_frame(-1))
        
        self.btn_next = QPushButton("Next (+1)")
        self.btn_next.clicked.connect(lambda: self.step_frame(1))
        
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(self.seek_frame)
        
        self.lbl_frame = QLabel("Frame: 0 / 0")
        self.lbl_time = QLabel("Time: 0.00s")
        
        ctrl_layout.addWidget(self.btn_load)
        ctrl_layout.addWidget(self.btn_prev)
        ctrl_layout.addWidget(self.btn_play)
        ctrl_layout.addWidget(self.btn_next)
        ctrl_layout.addWidget(self.slider)
        ctrl_layout.addWidget(self.lbl_frame)
        ctrl_layout.addWidget(self.lbl_time)
        
        ctrl_box.setLayout(ctrl_layout)
        layout.addWidget(ctrl_box)
        
        # Bottom: Event Table & Legend
        bottom_split = QSplitter(Qt.Orientation.Vertical)
        
        # Legend
        legend_group = QGroupBox("Keyboard Legend (Mirror Layout)")
        legend_layout = QVBoxLayout()
        legend_table = QTableWidget(len(EVENT_CLASSES), 3)
        legend_table.setHorizontalHeaderLabels(["Event Class", "Red Key (Left)", "Blue Key (Right)"])
        legend_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        
        for i, (cls, k_red, k_blue) in enumerate(EVENT_CLASSES):
            legend_table.setItem(i, 0, QTableWidgetItem(cls))
            item_red = QTableWidgetItem(k_red)
            item_red.setFont(QFont("Consolas", 10, QFont.Weight.Bold))
            item_red.setForeground(Qt.GlobalColor.red)
            legend_table.setItem(i, 1, item_red)
            
            item_blue = QTableWidgetItem(k_blue)
            item_blue.setFont(QFont("Consolas", 10, QFont.Weight.Bold))
            item_blue.setForeground(Qt.GlobalColor.blue)
            legend_table.setItem(i, 2, item_blue)
            
        legend_layout.addWidget(legend_table)
        legend_group.setLayout(legend_layout)
        
        # Labels List
        labels_group = QGroupBox("Current Labels (Auto-Saved)")
        labels_layout = QVBoxLayout()
        self.label_table = QTableWidget()
        self.label_table.setColumnCount(4)
        self.label_table.setHorizontalHeaderLabels(["Frame", "Time (s)", "Side", "Class"])
        self.label_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.btn_save = QPushButton("Export JSONL")
        self.btn_save.clicked.connect(self.export_labels)
        labels_layout.addWidget(self.label_table)
        labels_layout.addWidget(self.btn_save)
        labels_group.setLayout(labels_layout)
        
        bottom_split.addWidget(legend_group)
        bottom_split.addWidget(labels_group)
        layout.addWidget(bottom_split)
        
        # Worker Thread
        self.worker = None
        
    def setup_shortcuts(self):
        # Playback
        QShortcut(QKeySequence("Space"), self, self.toggle_play)
        QShortcut(QKeySequence("Left"), self, lambda: self.step_frame(-1))
        QShortcut(QKeySequence("Right"), self, lambda: self.step_frame(1))
        QShortcut(QKeySequence("Shift+Left"), self, lambda: self.step_frame(-5))
        QShortcut(QKeySequence("Shift+Right"), self, lambda: self.step_frame(5))
        
        # Red Side (Left Hand)
        keys_red = [k for _, k, _ in EVENT_CLASSES]
        for i, key in enumerate(keys_red):
            side = "red"
            cls = EVENT_CLASSES[i][0]
            QShortcut(QKeySequence(key.upper()), self, lambda s=side, c=cls: self.add_label(s, c))
            
        # Blue Side (Right Hand)
        keys_blue = [k for _, _, k in EVENT_CLASSES]
        for i, key in enumerate(keys_blue):
            side = "blue"
            cls = EVENT_CLASSES[i][0]
            QShortcut(QKeySequence(key.upper()), self, lambda s=side, c=cls: self.add_label(s, c))
            
        # Undo
        QShortcut(QKeySequence("Ctrl+Z"), self, self.undo_last)

    def load_project(self):
        # Select Video
        video_path, _ = QFileDialog.getOpenFileName(self, "Select Proxy Video", "data/proxies", "*.mp4")
        if not video_path:
            return
            
        self.video_path = Path(video_path)
        match_id = self.video_path.stem
        
        # Load Poses
        pose_path = Path(f"data/poses/{match_id}.npz")
        if not pose_path.exists():
            QMessageBox.warning(self, "Error", f"Pose file not found: {pose_path}")
            return
            
        try:
            data = np.load(pose_path)
            self.poses = {
                'kpts': data['kpts'], # [T, P, 17, 3]
                'boxes': data.get('boxes', None),
                'valid': data.get('valid', None),
                'fps': float(data['fps'])
            }
            self.fps = self.poses['fps']
            self.total_frames = self.poses['kpts'].shape[0]
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load poses: {e}")
            return
            
        # Load Ghosts (Physics Candidates) - Optional
        # In a real scenario, you'd load candidates.json here and filter by match_id
        self.ghosts = [] 
        
        # Init Worker
        if self.worker:
            self.worker.running = False
            self.worker.wait()
            
        self.worker = VideoWorker(self.video_path)
        self.worker.frame_ready.connect(self.update_frame)
        self.worker.start()
        
        self.slider.setMaximum(self.total_frames - 1)
        self.video_label.setText("Loading...")
        self.current_frame = 0
        self.update_status()
        print(f"Loaded: {match_id}, Frames: {self.total_frames}, FPS: {self.fps:.2f}")

    def update_frame(self, frame, frame_idx):
        if frame_idx != self.current_frame and not self.playing:
            return # Skip if we seeked elsewhere
            
        # Draw Skeletons
        display_frame = frame.copy()
        if self.poses is not None and frame_idx < self.poses['kpts'].shape[0]:
            kpts = self.poses['kpts'][frame_idx] # [P, 17, 3]
            valid = self.poses['valid'][frame_idx] if self.poses['valid'] is not None else np.ones((kpts.shape[0],), dtype=bool)
            
            for p_idx in range(kpts.shape[0]):
                if not valid[p_idx]: continue
                pts = kpts[p_idx]
                # Draw keypoints
                for kp in pts:
                    if kp[2] > 0.3:
                        cv2.circle(display_frame, (int(kp[0]), int(kp[1])), 3, (0, 255, 0), -1)
                # Draw skeleton limbs (simplified COCO)
                limbs = [(0,1), (0,2), (1,3), (2,4), (5,6), (5,7), (7,9), (6,8), (8,10), (5,11), (6,12), (11,12), (11,13), (13,15), (12,14), (14,16)]
                for i, j in limbs:
                    if pts[i, 2] > 0.3 and pts[j, 2] > 0.3:
                        cv2.line(display_frame, (int(pts[i,0]), int(pts[i,1])), (int(pts[j,0]), int(pts[j,1])), (0, 255, 0), 2)

        # Draw Ghosts
        for g in self.ghosts:
            if g['frame'] == frame_idx:
                color = COLORS['ghost']
                cv2.putText(display_frame, f"GHOST: {g['cls']} ({g['side']})", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        # Draw Current Labels on this frame
        for lbl in self.labels:
            if lbl['frame'] == frame_idx:
                color = COLORS[lbl['side']]
                text = f"{lbl['side'].upper()}: {lbl['cls']}"
                cv2.putText(display_frame, text, (50, 100 + (self.labels.index(lbl)*30)), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
                cv2.circle(display_frame, (display_frame.shape[1]//2, display_frame.shape[0]//2), 20, color, 3)

        # Convert to Qt Image
        h, w, ch = display_frame.shape
        bytes_per_line = ch * w
        qt_img = QImage(display_frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).rgbSwapped()
        pixmap = QPixmap.fromImage(qt_img)
        
        # Scale to fit label
        scaled_pixmap = pixmap.scaled(self.video_label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.FastTransformation)
        self.video_label.setPixmap(scaled_pixmap)
        
        if self.playing:
            self.next_frame()

    def step_frame(self, delta):
        new_frame = min(max(0, self.current_frame + delta), self.total_frames - 1)
        if new_frame != self.current_frame:
            self.current_frame = new_frame
            self.slider.setValue(self.current_frame)
            self.update_status()
            # Force worker to jump
            if self.worker:
                self.worker.mutex.lock()
                self.worker.current_frame = self.current_frame
                self.worker.mutex.unlock()

    def seek_frame(self, value):
        self.current_frame = value
        self.update_status()
        if self.worker:
            self.worker.mutex.lock()
            self.worker.current_frame = self.current_frame
            self.worker.mutex.unlock()

    def next_frame(self):
        self.step_frame(1)

    def toggle_play(self):
        self.playing = not self.playing
        self.btn_play.setText("Pause" if self.playing else "Play")
        if self.playing:
            interval = int(1000 / self.fps)
            self.play_timer.start(interval)
        else:
            self.play_timer.stop()

    def add_label(self, side, cls):
        label = {
            'frame': self.current_frame,
            't': round(self.current_frame / self.fps, 4),
            'side': side,
            'cls': cls,
            'video_id': self.video_path.stem if self.video_path else 'unknown'
        }
        self.labels.append(label)
        self.refresh_label_table()
        print(f"Added: {side} {cls} @ frame {self.current_frame}")

    def undo_last(self):
        if self.labels:
            removed = self.labels.pop()
            self.refresh_label_table()
            print(f"Undid: {removed['side']} {removed['cls']}")

    def refresh_label_table(self):
        self.label_table.setRowCount(len(self.labels))
        for i, lbl in enumerate(self.labels):
            self.label_table.setItem(i, 0, QTableWidgetItem(str(lbl['frame'])))
            self.label_table.setItem(i, 1, QTableWidgetItem(f"{lbl['t']:.4f}"))
            self.label_table.setItem(i, 2, QTableWidgetItem(lbl['side']))
            self.label_table.setItem(i, 3, QTableWidgetItem(lbl['cls']))
        # Scroll to bottom
        self.label_table.scrollToBottom()

    def update_status(self):
        self.lbl_frame.setText(f"Frame: {self.current_frame} / {self.total_frames}")
        self.lbl_time.setText(f"Time: {self.current_frame / self.fps:.2f}s")

    def export_labels(self):
        if not self.labels:
            QMessageBox.information(self, "Info", "No labels to export.")
            return
            
        out_dir = Path("data/annotations/canonical")
        out_dir.mkdir(parents=True, exist_ok=True)
        
        filename = f"{self.video_path.stem}.jsonl"
        filepath = out_dir / filename
        
        with open(filepath, 'w', encoding='utf-8') as f:
            for lbl in self.labels:
                # Canonical format from Plan C
                record = {
                    "event_id": f"{lbl['video_id']}_{lbl['frame']:06d}",
                    "video_id": lbl['video_id'],
                    "cls": lbl['cls'],
                    "side": lbl['side'],
                    "t": lbl['t'],
                    "frame": lbl['frame'],
                    "fps": self.fps,
                    "zone": None, # To be filled in Pass 2
                    "start_t": None,
                    "end_t": None,
                    "source": "manual",
                    "tool": "kfe_minimal_v1",
                    "ontology_version": 1,
                    "note": None
                }
                f.write(json.dumps(record) + "\n")
                
        QMessageBox.information(self, "Success", f"Saved {len(self.labels)} events to:\n{filepath}")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = AnnotatorWindow()
    window.show()
    sys.exit(app.exec())