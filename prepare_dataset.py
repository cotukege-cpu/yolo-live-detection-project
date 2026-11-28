"""
Build a YOLO training folder from dataset/raw (photos + .txt labels).
Splits chronologically: the newest 20% of each class become validation data.
"""

import shutil
import sys
from pathlib import Path

VAL_FRACTION = 0.2
IMG_EXT = {".jpg", ".jpeg", ".png"}
RAW = Path("dataset") / "raw"
OUT = Path("dataset") / "yolo"


def main():
    classes = [c.strip() for c in Path("classes.txt").read_text().splitlines()
               if c.strip()]

    if OUT.exists():
        shutil.rmtree(OUT)  # safe: only the generated folder is rebuilt
    for split in ("train", "val"):
        (OUT / "images" / split).mkdir(parents=True)
        (OUT / "labels" / split).mkdir(parents=True)

    for name in classes:
        folder = RAW / name
        if not folder.exists():
            print(f"WARNING: no folder for '{name}', skipped")
            continue

        # Only images that already have a label file.
        pairs = sorted(p for p in folder.iterdir()
                       if p.suffix.lower() in IMG_EXT
                       and p.with_suffix(".txt").exists())
        if not pairs:
            print(f"WARNING: no labeled images for '{name}'")
            continue

        n_val = max(1, round(len(pairs) * VAL_FRACTION))
        splits = {"train": pairs[:-n_val], "val": pairs[-n_val:]}
        for split, items in splits.items():
            for img in items:
                shutil.copy2(img, OUT / "images" / split / img.name)
                shutil.copy2(img.with_suffix(".txt"),
                             OUT / "labels" / split / (img.stem + ".txt"))

        note = "  <-- few images, results may be weak" if len(pairs) < 40 else ""
        print(f"{name:18s} train={len(splits['train']):4d} "
              f"val={len(splits['val']):3d}{note}")

    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(classes))
    yaml_text = (f"path: {OUT.resolve().as_posix()}\n"
                 f"train: images/train\nval: images/val\nnames:\n{names}\n")
    (OUT / "data.yaml").write_text(yaml_text)
    print(f"\nDone. Config written to {OUT / 'data.yaml'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())