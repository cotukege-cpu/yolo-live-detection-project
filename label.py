"""
Tiny local labeling tool (OpenCV only). Nothing is uploaded anywhere.
Usage: python label.py wallet
Mouse: drag to draw a box.
Keys:  d = save + next   a = save + back   u = undo box   c = clear boxes
       n = mark "no object" (empty label)   q / ESC = save + quit
"""

import argparse
import sys
from pathlib import Path

import cv2

IMG_EXT = {".jpg", ".jpeg", ".png"}
MAX_W, MAX_H = 1100, 700       # largest size of the labeling window
MIN_BOX = 8                    # ignore accidental tiny boxes (pixels)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def read_boxes(txt_path, w, h):
    """Load existing YOLO labels as pixel boxes (so you can resume)."""
    boxes = []
    if txt_path.exists():
        for line in txt_path.read_text().splitlines():
            parts = line.split()
            if len(parts) == 5:
                cx, cy, bw, bh = (float(v) for v in parts[1:])
                cx, cy, bw, bh = cx * w, cy * h, bw * w, bh * h
                boxes.append((int(cx - bw / 2), int(cy - bh / 2),
                              int(cx + bw / 2), int(cy + bh / 2)))
    return boxes


def write_boxes(txt_path, boxes, cls_id, w, h):
    """Save boxes in YOLO format: class cx cy width height (all 0-1)."""
    lines = []
    for x1, y1, x2, y2 in boxes:
        x1, x2 = max(0, x1), min(w - 1, x2)
        y1, y2 = max(0, y1), min(h - 1, y2)
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    txt_path.write_text("\n".join(lines) + ("\n" if lines else ""))


def on_mouse(event, x, y, flags, state):
    """Mouse callback: drag with the left button to draw a box."""
    px, py = int(x / state["scale"]), int(y / state["scale"])
    if event == cv2.EVENT_LBUTTONDOWN:
        state["start"] = (px, py)
        state["current"] = (px, py)
    elif event == cv2.EVENT_MOUSEMOVE and state["start"] is not None:
        state["current"] = (px, py)
    elif event == cv2.EVENT_LBUTTONUP and state["start"] is not None:
        x1, y1 = state["start"]
        box = (min(x1, px), min(y1, py), max(x1, px), max(y1, py))
        state["start"] = None
        state["current"] = None
        if box[2] - box[0] >= MIN_BOX and box[3] - box[1] >= MIN_BOX:
            state["boxes"].append(box)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("label", help="class name = folder name, e.g. wallet")
    parser.add_argument("--classes", default="classes.txt")
    args = parser.parse_args()

    classes = [c.strip() for c in Path(args.classes).read_text().splitlines()
               if c.strip()]
    if args.label not in classes:
        print(f"ERROR: '{args.label}' is not in {args.classes}: {classes}")
        return 1
    cls_id = classes.index(args.label)

    folder = Path("dataset") / "raw" / args.label
    if not folder.exists():
        print(f"ERROR: folder not found: {folder}")
        return 1
    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT)
    if not images:
        print(f"ERROR: no images in {folder}")
        return 1

    # Start at the first image that has no label file yet.
    idx = next((i for i, p in enumerate(images)
                if not p.with_suffix(".txt").exists()), 0)

    state = {"start": None, "current": None, "boxes": [], "scale": 1.0}
    window = f"Labeling '{args.label}' - d=next a=back u=undo c=clear n=no object q=quit"
    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_mouse, state)

    def load(i):
        image = cv2.imread(str(images[i]))
        h, w = image.shape[:2]
        state["scale"] = min(1.0, MAX_W / w, MAX_H / h)
        state["boxes"] = read_boxes(images[i].with_suffix(".txt"), w, h)
        return image, w, h

    def save(i, w, h, force_empty=False):
        if state["boxes"] or force_empty:
            write_boxes(images[i].with_suffix(".txt"), state["boxes"],
                        cls_id, w, h)

    img, w, h = load(idx)
    try:
        while True:
            s = state["scale"]
            view = cv2.resize(img, None, fx=s, fy=s) if s < 1.0 else img.copy()
            for x1, y1, x2, y2 in state["boxes"]:
                cv2.rectangle(view, (int(x1 * s), int(y1 * s)),
                              (int(x2 * s), int(y2 * s)), (0, 255, 0), 2)
            if state["start"] and state["current"]:
                (a, b), (c, d) = state["start"], state["current"]
                cv2.rectangle(view, (int(a * s), int(b * s)),
                              (int(c * s), int(d * s)), (0, 165, 255), 2)
            status = (f"{args.label} | image {idx + 1}/{len(images)} | "
                      f"boxes: {len(state['boxes'])}")
            cv2.putText(view, status, (10, 26), FONT, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(view, status, (10, 26), FONT, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(window, view)

            key = cv2.waitKey(20) & 0xFF
            closed = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1

            if key == ord("u") and state["boxes"]:
                state["boxes"].pop()
            elif key == ord("c"):
                state["boxes"].clear()
            elif key in (ord("d"), ord("n")):
                save(idx, w, h, force_empty=(key == ord("n")))
                if idx + 1 >= len(images):
                    print("Reached the last image.")
                    break
                idx += 1
                img, w, h = load(idx)
            elif key == ord("a"):
                save(idx, w, h)
                idx = max(0, idx - 1)
                img, w, h = load(idx)
            elif key in (ord("q"), 27) or closed:
                if not closed:
                    save(idx, w, h)
                break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()

    done = sum(1 for p in images if p.with_suffix(".txt").exists())
    print(f"Labeled {done}/{len(images)} images in {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())