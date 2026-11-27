"""Data loading for the three datasets.

USTC_SmokeRS: the Hugging Face parquet release (hash-checked), split per seed into 64/16/20 training/validation/test
sets (fixed counts per class; the files of each class are sorted by name and shuffled with random.Random(seed)).

IIITDMJ_Smoke: image cache built by scripts/prepare_iiitdmj.py, in the row order of splits/iiitdmj_split.json. The
split keeps an image, its fog version and other very similar images in the same set ('group').

GOES-Smoke: array built by scripts/prepare_goes.py from the public release, rows in `source_row` order.

Target sets used by the experiments:
  test       evaluation images (never used for adaptation or selection)
  val        learning-rate validation images
  pool       training images that target labels are drawn from
  non_test   all images outside the test set
"""
import hashlib
import io
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

from smoke.common import USTC_CLASSES, file_sha

# ------------------------------------------------------------------ USTC_SmokeRS
USTC_PARQUET_SHA = {  # huggingface.co/datasets/jonathan-roberts1/USTC_SmokeRS
    "fd4fa280e5c981dc332c0b91075513a0165eff6e84618ffa62d5c90edbe36d33",
    "ba7061c4c52382b4cdf66769c85492d2124b73a8e591a5d4808f43e64b9ea9e6",
    "64f819da123ac39887cfd62b4ba3c45543597367294283645a4fe9e7d1c485ed"}
USTC_COUNTS = {"train": [745, 646, 641, 657, 644, 650], "val": [186, 161, 160, 164, 161, 163],
               "test": [233, 202, 201, 206, 202, 203]}
# sha256 prefix of the file names of each set, per seed (guards the split implementation)
USTC_SPLIT_SHA = {42: ("fc021e8d50ff", "0e281eb25016", "e2ce9b85bedb"), 1: ("0569ef2945d7", "7692bfc7529c", "ce42d0e966f6"),
                  7: ("7796a68f2e3e", "2391e124f016", "e0e505d69cd9")}


def load_ustc(d):
    """-> list of (file name, image bytes, class index) for the 6,225 USTC_SmokeRS images."""
    import pyarrow.parquet as pq
    files = sorted(Path(d).glob("*.parquet"))
    shas = {file_sha(f) for f in files}
    assert shas == USTC_PARQUET_SHA, f"USTC_SmokeRS parquet files differ from the expected release: {sorted(shas)}"
    recs = []
    for f in files:
        t = pq.read_table(f)
        for im, lab in zip(t.column("image").to_pylist(), t.column("label").to_pylist()):
            recs.append((im["path"], im["bytes"], lab))
    assert len(recs) == 6225 and len({r[0] for r in recs}) == 6225
    assert all(Path(p).name.split("_")[0].lower() == USTC_CLASSES[l] for p, _, l in recs), "label/name mapping"
    return recs


def ustc_split(recs, seed):
    """-> ({'train'|'val'|'test': [(record, class)]}, sha256 of the file names of each set)."""
    sp = {"train": [], "val": [], "test": []}
    for c in range(6):
        files = sorted([r for r in recs if r[2] == c], key=lambda r: r[0])
        random.Random(seed).shuffle(files)
        ntr, nva, nte = USTC_COUNTS["train"][c], USTC_COUNTS["val"][c], USTC_COUNTS["test"][c]
        assert ntr + nva + nte == len(files)
        sp["train"] += [(r, c) for r in files[:ntr]]
        sp["val"] += [(r, c) for r in files[ntr:ntr + nva]]
        sp["test"] += [(r, c) for r in files[ntr + nva:ntr + nva + nte]]
    sha = {k: hashlib.sha256("\n".join(r[0] for r, _ in v).encode()).hexdigest() for k, v in sp.items()}
    if seed in USTC_SPLIT_SHA:
        assert tuple(sha[k][:12] for k in ("train", "val", "test")) == USTC_SPLIT_SHA[seed], sha
    return sp, sha


def decode(b):
    return Image.open(io.BytesIO(b)).convert("RGB")


# ------------------------------------------------------------------ IIITDMJ_Smoke
def load_iiitdmj_split(split_file):
    s = json.loads(Path(split_file).read_text())
    assert len(s["paths"]) == len(s["y"]) == len(s["fog"]) == len(s["group"]) == 23644
    return s


def load_iiitdmj_cache(cache_dir, split, size):
    """uint8 (23644, size, size, 3) in split-file row order (memory-mapped)."""
    cd = Path(cache_dir)
    meta = json.loads((cd / "iiitdmj_cache.json").read_text())
    assert meta["paths"] == split["paths"], "cache row order differs from the split file"
    return np.load(cd / f"iiitdmj_u8_{size}.npy", mmap_mode="r")


# ------------------------------------------------------------------ targets
class Target:
    """A target dataset on one device. imgs: uint8 (N, s, s, 3) at the model's input size."""

    def __init__(self, dataset, path, size, dev, split_file=None):
        self.dev = dev
        if dataset == "goes":
            z = np.load(path)
            u8 = z["imgs"]
            sp = z["split"]                                   # 0 train, 1 validation, 2 test
            self.y, self.group, self.event = z["y"].astype(int), z["scan"], None
            self.test, self.val, self.pool = (np.where(sp == k)[0] for k in (2, 1, 0))
            self.non_test = np.where(sp != 2)[0]
            self.data_id = file_sha(path)
        else:
            s = load_iiitdmj_split(split_file)
            u8 = load_iiitdmj_cache(path, s, size)
            self.y, self.group = np.array(s["y"]).astype(int), np.array(s["group"])
            self.event = self.group
            fog = np.array(s["fog"])
            test, unl = np.array(sorted(s["test"])), np.array(sorted(s["non_test"]))
            keep = fog == 0                                   # fog-free images only
            self.test, self.non_test = test[keep[test]], unl[keep[unl]]
            excl = set(s["val_excluded_groups"])
            val = np.array(s["val"], dtype=int)                # learning-rate validation (fog-free images)
            self.val = val[keep[val]]
            self.pool = np.array([i for i in self.non_test if int(self.group[i]) not in excl], dtype=int)
            self.data_id = file_sha(split_file)
            size = None                                       # the cache is already at the model size
        assert len(self.y) == len(u8) and not set(self.test) & set(self.non_test)
        assert self.event is None or not set(self.event[self.test]) & set(self.event[self.non_test]), \
            "group overlap between test and the rest"
        assert not set(self.val) & set(self.pool) and set(self.val) <= set(self.non_test)
        if size is not None and u8.shape[1] != size:
            rs = T.Resize((size, size))
            u8 = np.stack([np.asarray(rs(Image.fromarray(np.asarray(u8[i])))) for i in range(len(u8))])
        self.imgs = torch.from_numpy(np.ascontiguousarray(u8)).to(dev)

    def batch(self, idx):
        if not torch.is_tensor(idx):
            idx = torch.as_tensor(idx, device=self.dev)
        return self.imgs[idx].permute(0, 3, 1, 2).contiguous().float().div(255)
