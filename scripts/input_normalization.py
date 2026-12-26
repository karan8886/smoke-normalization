"""Inference-time input normalization of the MBv3 source models on IIITDMJ_Smoke (Table 3).

Each method is applied to the 224-pixel IIITDMJ images before the model, which is unchanged:
  imagenet      ImageNet mean and standard deviation (as in training)
  trainset      USTC training-set channel mean and standard deviation
  clahe         CLAHE (clip limit 0.01), then ImageNet normalization
  hist          histogram matching to the USTC training distribution, then ImageNet normalization
  minmax        per-image min-max to [0, 1], then ImageNet normalization
  zscore        per-image, per-channel z-score
  dos           dark-object subtraction of the 1st percentile, then ImageNet normalization
  std_rescale   per-image z-score rescaled to the USTC training mean and standard deviation, then ImageNet normalization
Runs on the CPU; a check requires the 'imagenet' predictions to agree with the source run's IIITDMJ logits.

python scripts/input_normalization.py --ckpt-dir runs/source --iiitdmj <cache dir> --ustc <USTC parquet dir> --out runs/input_normalization
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from skimage.exposure import equalize_adapthist
from torchvision import transforms as T

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from smoke.common import IMNET_MEAN, IMNET_STD, SmokeNet, file_sha, save_npz, set_determinism, write_json  # noqa: E402
from smoke.data import decode, load_iiitdmj_cache, load_iiitdmj_split, load_ustc, ustc_split  # noqa: E402

METHODS = ["imagenet", "trainset", "clahe", "hist", "minmax", "zscore", "dos", "std_rescale"]
SEED_DEP = {"trainset", "hist", "std_rescale"}
IM_M, IM_S = torch.tensor(IMNET_MEAN).view(1, 3, 1, 1), torch.tensor(IMNET_STD).view(1, 3, 1, 1)


def train_stats(recs, seed, res=224):
    """USTC training-set channel mean/std in [0, 1] and pooled 256-bin CDF per channel, on resized images."""
    sp, _ = ustc_split(recs, seed)
    rs = T.Resize((res, res))
    s1, s2, n, hist = np.zeros(3), np.zeros(3), 0, np.zeros((3, 256))
    for r, _ in sp["train"]:
        u = np.asarray(rs(decode(r[1])))
        f = u.reshape(-1, 3).astype(np.float64) / 255
        s1 += f.sum(0); s2 += (f ** 2).sum(0); n += len(f)
        for c in range(3):
            hist[c] += np.bincount(u[..., c].ravel(), minlength=256)
    mean = s1 / n; std = np.sqrt(s2 / n - mean ** 2)
    return {"mean": mean, "std": std, "cdf": np.cumsum(hist, 1) / hist.sum(1, keepdims=True)}


def hist_match(u, cdf_ref):
    out = np.empty(u.shape, np.float32)
    for b in range(len(u)):
        for c in range(3):
            h = np.bincount(u[b, ..., c].ravel(), minlength=256); cdf = np.cumsum(h) / h.sum()
            lut = (np.minimum(np.searchsorted(cdf_ref[c], cdf - 1e-12), 255) / 255.0).astype(np.float32)
            out[b, ..., c] = lut[u[b, ..., c]]
    return out


def transform(method, u, st):
    """u: (B, 224, 224, 3) uint8 -> model input (B, 3, 224, 224) float32."""
    f = torch.from_numpy(np.ascontiguousarray(u)).permute(0, 3, 1, 2).contiguous().float().div(255)
    imn = lambda x: (x - IM_M) / IM_S
    if method == "imagenet":
        return imn(f)
    if method == "trainset":
        return (f - torch.tensor(st["mean"], dtype=torch.float32).view(1, 3, 1, 1)) / torch.tensor(st["std"], dtype=torch.float32).view(1, 3, 1, 1)
    if method == "clahe":
        x = np.stack([equalize_adapthist(im, clip_limit=0.01) for im in u]).astype(np.float32)
        return imn(torch.from_numpy(x).permute(0, 3, 1, 2).contiguous())
    if method == "hist":
        return imn(torch.from_numpy(hist_match(u, st["cdf"])).permute(0, 3, 1, 2).contiguous())
    mu, sd = f.mean((2, 3), keepdim=True), f.std((2, 3), keepdim=True, unbiased=False)
    if method == "minmax":
        lo, hi = f.amin((2, 3), keepdim=True), f.amax((2, 3), keepdim=True)
        return imn((f - lo) / (hi - lo).clamp_min(1e-8))
    if method == "zscore":
        return (f - mu) / sd.clamp_min(1e-6)
    if method == "dos":
        p1 = torch.quantile(f.flatten(2), 0.01, dim=2).view(len(f), 3, 1, 1)
        return imn((f - p1).clamp_min(0))
    if method == "std_rescale":
        z = (f - mu) / sd.clamp_min(1e-6)
        return imn(z * torch.tensor(st["std"], dtype=torch.float32).view(1, 3, 1, 1)
                   + torch.tensor(st["mean"], dtype=torch.float32).view(1, 3, 1, 1))
    raise ValueError(method)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True, help="folder with s{seed}/source_mbv3_baseline_s{seed}.pt")
    ap.add_argument("--iiitdmj", required=True); ap.add_argument("--ustc", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--split", default=str(REPO / "splits" / "iiitdmj_split.json"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 7]); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    set_determinism(); torch.set_grad_enabled(False)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tag = "input_normalization" + (f"_lim{a.limit}" if a.limit else "")
    t0 = time.time()
    split = load_iiitdmj_split(a.split)
    u8 = load_iiitdmj_cache(a.iiitdmj, split, 224); n = a.limit or len(u8)
    recs = load_ustc(a.ustc)
    st, models, ck = {}, {}, {}
    for s in a.seeds:
        st[s] = train_stats(recs, s)
        p = Path(a.ckpt_dir) / f"s{s}" / f"source_mbv3_baseline_s{s}.pt"
        m = SmokeNet("mbv3_baseline", pretrained=False, probe_forward=False)
        m.load_state_dict(torch.load(p, map_location="cpu")); m.eval()
        models[s], ck[s] = m, file_sha(p)
    L = {f"{m}|{s}": np.zeros((n, 6), np.float32) for m in METHODS for s in a.seeds}
    for i in range(0, n, 64):
        u = np.asarray(u8[i:min(i + 64, n)])
        for meth in METHODS:
            x0 = None if meth in SEED_DEP else transform(meth, u, None)
            for s in a.seeds:
                L[f"{meth}|{s}"][i:i + len(u)] = models[s](transform(meth, u, st[s]) if meth in SEED_DEP else x0).float().numpy()
        if i % 3200 == 0:
            print(f"{i}/{n} {(time.time() - t0) / 60:.1f} min", flush=True)
    check = {}
    for s in a.seeds:
        ref = np.load(Path(a.ckpt_dir) / f"s{s}" / f"source_mbv3_baseline_s{s}_logits.npz")["iiitdmj"][:n]
        g = L[f"imagenet|{s}"]
        check[s] = {"argmax_agree": float((g.argmax(1) == ref.argmax(1)).mean()), "max_abs": float(np.abs(g - ref).max())}
    ok = all(v["argmax_agree"] >= 0.999 for v in check.values())
    print("check 'imagenet' vs source-run logits:", "PASS" if ok else "FAIL", check, flush=True)
    save_npz(out / f"{tag}_logits.npz", y=np.array(split["y"][:n]), fog=np.array(split["fog"][:n]), **L)
    write_json(out / f"{tag}.json", {"seeds": a.seeds, "methods": METHODS, "n": n, "check": {str(k): v for k, v in check.items()},
                                     "check_pass": ok, "ckpt_sha": {str(k): v for k, v in ck.items()},
                                     "torch": torch.__version__, "minutes": round((time.time() - t0) / 60, 1)})
    assert ok, "'imagenet' predictions do not reproduce the source run"


if __name__ == "__main__":
    main()
