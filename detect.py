"""
Real-time hybrid object detection:
  - YOLO11 (pretrained on COCO) for common objects   -> green boxes
  - Our own fine-tuned YOLO11n for custom objects    -> orange boxes
Everything runs locally. Nothing is recorded, saved, or uploaded.
Press 'q' or ESC (or close the window) to quit.
"""

import sys
import time
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO

COCO_MODEL = "yolo11s.pt"
CUSTOM_MODEL = "custom_v1.pt"      # trained by us (see runs/detect/v1)
# Only show these COCO classes (the custom model covers the rest).
COCO_WANTED = {"person", "cup", "cell phone", "book", "mouse",
               "keyboard", "laptop", "chair"}

CAMERA_INDEX = 0
COCO_CONF = 0.60
CUSTOM_CONF = 0.55
COCO_IMGSZ = 320      # must be a multiple of 32
CUSTOM_IMGSZ = 416     # must be a multiple of 32

WINDOW_NAME = "Hybrid YOLO Detection - press q or ESC to quit"
FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN = (0, 255, 0)
ORANGE = (0, 165, 255)


def run_model(model, frame, conf, imgsz, classes=None):
    """Run one model and return a list of (box, name, score)."""
    result = model(frame, conf=conf, imgsz=imgsz, classes=classes,
                   verbose=False)[0]
    detections = []
    for box, cls_id, score in zip(result.boxes.xyxy.tolist(),
                                  result.boxes.cls.tolist(),
                                  result.boxes.conf.tolist()):
        x1, y1, x2, y2 = (int(v) for v in box)
        detections.append(((x1, y1, x2, y2), model.names[int(cls_id)], score))
    return detections


def draw_detections(frame, detections, color):
    """Draw boxes and labels for a list of detections."""
    for (x1, y1, x2, y2), name, score in detections:
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{name} {score:.2f}"
        cv2.putText(frame, label, (x1, max(y1 - 6, 14)), FONT, 0.55,
                    color, 2, cv2.LINE_AA)


def draw_overlay(frame, fps, counts):
    """Draw FPS and per-class object counts in the top-left corner."""
    lines = [f"FPS: {fps:.1f}", f"Objects: {sum(counts.values())}"]
    lines += [f"{name}: {n}" for name, n in sorted(counts.items())]

    line_height = 26
    box_height = 10 + line_height * len(lines)
    cv2.rectangle(frame, (5, 5), (300, 5 + box_height), (0, 0, 0), -1)

    for i, text in enumerate(lines):
        y = 29 + i * line_height
        cv2.putText(frame, text, (12, y), FONT, 0.65, GREEN, 2, cv2.LINE_AA)


def main():
    if not Path(CUSTOM_MODEL).exists():
        print(f"ERROR: {CUSTOM_MODEL} not found. Copy your trained model "
              "(runs/detect/v1/weights/best.pt) into the project folder.")
        return 1

    # Load models first, so the camera isn't held open during any download.
    coco_model = YOLO(COCO_MODEL)
    custom_model = YOLO(CUSTOM_MODEL)
    coco_ids = [i for i, n in coco_model.names.items() if n in COCO_WANTED]

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        print("ERROR: Could not open the camera. Check Windows camera "
              "privacy settings and close other apps that use the camera.")
        return 1

    fps = 0.0
    prev_time = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("ERROR: Failed to read a frame from the camera.")
                break

            coco_dets = run_model(coco_model, frame, COCO_CONF,
                                  COCO_IMGSZ, classes=coco_ids)
            custom_dets = run_model(custom_model, frame, CUSTOM_CONF,
                                    CUSTOM_IMGSZ)

            draw_detections(frame, coco_dets, GREEN)
            draw_detections(frame, custom_dets, ORANGE)

            counts = Counter(name for _, name, _ in coco_dets + custom_dets)

            now = time.perf_counter()
            instant_fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            fps = instant_fps if fps == 0.0 else 0.9 * fps + 0.1 * instant_fps

            draw_overlay(frame, fps, counts)
            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass  # Ctrl+C in the terminal: fall through to cleanup
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())