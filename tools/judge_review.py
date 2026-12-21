"""Contact judge review tool for validating auto-scored strikes."""

import json
from pathlib import Path

import cv2
import numpy as np


def review_shot(shot_id: str, pose_path: str, video_path: str, calib_path: str, events: list):
    """Interactive review interface for a single shot's scored events."""
    data = np.load(pose_path)
    cap = cv2.VideoCapture(video_path)

    with open(calib_path) as f:
        json.load(f)  # Validate calibration exists

    current_event_idx = 0

    while current_event_idx < len(events):
        evt = events[current_event_idx]
        frame_idx = evt["timestamp_frame"]

        # Show ONLY 3 key frames: pre-strike, strike moment, post-strike
        key_offsets = [-3, 0, +3]
        labels = ["PRE", "STRIKE", "POST"]
        context_frames = []

        for offset, label in zip(key_offsets, labels, strict=False):
            fi = frame_idx + offset
            if 0 <= fi < len(data["frames"]):
                cap.set(cv2.CAP_PROP_POS_FRAMES, data["frames"][fi])
                ret, frame = cap.read()
                if ret:
                    # Add timestamp label
                    cv2.putText(
                        frame,
                        f"{label} (F{fi})",
                        (30, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.5,
                        (255, 255, 255),
                        3,
                    )

                    # Highlight strike frame with colored banner
                    if offset == 0:
                        color = (0, 255, 0) if evt.get("approved", False) else (0, 0, 255)
                        cv2.rectangle(frame, (0, 0), (frame.shape[1], 100), color, -1)
                        cv2.putText(
                            frame,
                            f"{evt['fighter'].upper()} {evt['score_type']}",
                            (30, 60),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.5,
                            (255, 255, 255),
                            3,
                        )
                        cv2.putText(
                            frame,
                            f"h={evt['details']['height_m']}m v={evt['details']['velocity_ms']}m/s",
                            (30, 110),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.0,
                            (255, 255, 255),
                            2,
                        )

                    context_frames.append(frame)

        if not context_frames:
            current_event_idx += 1
            continue

        # Stack vertically for better readability on standard monitors
        combined = np.vstack(context_frames)

        # Scale to fit 1080p displays while maintaining aspect ratio
        target_h = 1000
        scale = target_h / combined.shape[0]
        new_w = int(combined.shape[1] * scale)
        combined = cv2.resize(combined, (new_w, target_h), interpolation=cv2.INTER_AREA)

        window_title = f"Review: {shot_id} [{current_event_idx + 1}/{len(events)}]"
        cv2.namedWindow(window_title, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(window_title, new_w, target_h)

        # Print instructions to console so judges know what to press
        print(f"\n📋 Frame {frame_idx}: {evt['fighter'].upper()} {evt['score_type']}")
        print("   [Y] Approve  [N] Reject  [B] Back  [Q] Quit")

        # NON-BLOCKING WAIT LOOP with event pump
        while True:
            cv2.imshow(window_title, combined)
            key = cv2.waitKey(50) & 0xFF  # 50ms non-blocking wait

            if key == ord("y") or key == ord("Y"):
                evt["approved"] = True
                print("  ✅ APPROVED")
                break
            elif key == ord("n") or key == ord("N"):
                evt["approved"] = False
                print("  ❌ REJECTED")
                break
            elif key == ord("b") or key == ord("B"):
                current_event_idx = max(0, current_event_idx - 1)
                print("  ⬅️  Going back...")
                break
            elif key == ord("q") or key == ord("Q") or key == 27:  # Esc
                print("  🛑 Quitting review")
                cap.release()
                cv2.destroyAllWindows()
                return []

        cv2.destroyWindow(window_title)
        current_event_idx += 1

    cap.release()
    cv2.destroyAllWindows()

    # Save reviewed results
    approved_events = [e for e in events if e.get("approved", False)]
    output = {
        "shot_id": shot_id,
        "total_auto_scored": len(events),
        "approved": len(approved_events),
        "rejected": len(events) - len(approved_events),
        "events": events,
    }

    out_path = Path(f"data/reviewed/{shot_id}_review.json")
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n💾 Saved review to {out_path}")
    return approved_events
