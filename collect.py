"""
Collect training photos from the webcam.
Saves a frame ONLY when you press SPACE. Files stay on this computer.
Usage: python collect.py wallet
"""

import argparse
import sys
import time
from pathlib import Path

import cv2

FONT = cv2.FONT_HERSHEY_SIMPLEX


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("label", help="object name, no spaces, e.g. wallet")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    out_dir = Path("dataset") / "raw" / args.label
    out_dir.mkdir(parents=True, exist_ok=True)
    count = len(list(out_dir.glob("*.jpg")))
    window = f"Collecting '{args.label}' - SPACE=save, q/ESC=quit"

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        print("ERROR: Could not open the camera.")
        return 1

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("ERROR: Failed to read a frame.")
                break

            preview = frame.copy()
            cv2.putText(preview, f"{args.label}: {count} saved", (12, 30),
                        FONT, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow(window, preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                name = f"{args.label}_{int(time.time() * 1000)}.jpg"
                cv2.imwrite(str(out_dir / name), frame)
                count += 1
            elif key in (ord("q"), 27):
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())