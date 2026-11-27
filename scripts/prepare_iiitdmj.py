"""Build the IIITDMJ_Smoke image cache used by the experiments.

Each image listed in splits/iiitdmj_split.json is read as RGB and resized with torchvision T.Resize((s, s)) (the same
resize used when evaluating the source models); rows follow the split file.
Output: iiitdmj_u8_224.npy, iiitdmj_u8_256.npy (uint8, N x s x s x 3) and iiitdmj_cache.json.

python scripts/prepare_iiitdmj.py --root <IIITDMJ_Smoke folder> --out <cache dir> [--split splits/iiitdmj_split.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision import transforms as T

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from smoke.common import file_sha  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default=str(REPO / "splits" / "iiitdmj_split.json"))
    ap.add_argument("--sizes", type=int, nargs="+", default=[224, 256])
    a = ap.parse_args()
    paths = json.loads(Path(a.split).read_text())["paths"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rs = {s: T.Resize((s, s)) for s in a.sizes}
    mm = {s: np.lib.format.open_memmap(out / f"iiitdmj_u8_{s}.npy", mode="w+", dtype=np.uint8, shape=(len(paths), s, s, 3))
          for s in a.sizes}
    for i, p in enumerate(paths):
        with Image.open(Path(a.root) / p) as im:
            im = im.convert("RGB")
            for s in a.sizes:
                mm[s][i] = np.asarray(rs[s](im), dtype=np.uint8)
        if i % 2000 == 0:
            print(f"{i}/{len(paths)}", flush=True)
    for s in a.sizes:
        mm[s].flush()
    del mm
    meta = {"paths": paths, "sizes": a.sizes, "sha256": {str(s): file_sha(out / f"iiitdmj_u8_{s}.npy") for s in a.sizes}}
    (out / "iiitdmj_cache.json").write_text(json.dumps(meta))
    print("wrote", out)


if __name__ == "__main__":
    main()
