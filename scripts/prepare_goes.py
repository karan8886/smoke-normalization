"""Build the GOES-Smoke array used by the experiments from the public release.

Reads <release>/metadata.csv and the PNG images, orders the rows by `source_row` (the order used in the paper's runs),
takes the split and the class from the image folders (images/<split>/<class>/), and writes one .npz with:
  imgs   uint8 (N, 256, 256, 3)   y      1 smoke / 0 clean          split  0 train / 1 validation / 2 test
  scan   int (GOES scan; label draws take at most one image per scan)  source_row  int

python scripts/prepare_goes.py --release <GOES-Smoke_v1.0 folder> --out goes_smoke.npz
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smoke.common import save_npz  # noqa: E402

SPLIT = {"train": 0, "val": 1, "test": 2}


def rank(values):
    u = {v: i for i, v in enumerate(sorted(set(values)))}
    return np.array([u[v] for v in values], dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.release)
    rows = list(csv.DictReader(open(root / "metadata.csv", newline="", encoding="utf-8")))
    rows.sort(key=lambda r: int(r["source_row"]))
    imgs = np.empty((len(rows), 256, 256, 3), np.uint8)
    for i, r in enumerate(rows):
        imgs[i] = np.asarray(Image.open(root / r["image"]).convert("RGB"))
        if i % 2000 == 0:
            print(f"{i}/{len(rows)}", flush=True)
    parts = [r["image"].split("/") for r in rows]                       # images/<split>/<class>/<file>
    assert all(p[0] == "images" and p[2] in ("smoke", "clean") for p in parts)
    y = np.array([int(p[2] == "smoke") for p in parts])
    split = np.array([SPLIT[p[1]] for p in parts], dtype=np.int8)
    save_npz(a.out, imgs=imgs, y=y, split=split, scan=rank([r["scan_id"] for r in rows]),
             source_row=np.array([int(r["source_row"]) for r in rows]))
    print("wrote", a.out, {k: int((split == v).sum()) for k, v in SPLIT.items()})


if __name__ == "__main__":
    main()
