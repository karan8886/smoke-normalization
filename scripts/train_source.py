"""Train one backbone on USTC_SmokeRS (six classes) and save its IIITDMJ_Smoke logits.

Recipe: AdamW (weight decay 1e-4) with learning rate 1e-3 for the classification head and the input Instance
Normalization and 1e-4 for the backbone; cosine annealing over 100 epochs (eta_min 1e-6); batch size 16; at most 100
epochs with early stopping (patience 15) on USTC validation accuracy; the best epoch is kept.
Training augmentation is geometric only: RandomResizedCrop (scale 0.8-1.0), RandomRotation(20), shear 15, horizontal and
vertical flips. The mbv3_coloraug configuration adds ColorJitter (brightness 0.8, contrast 0.6, saturation 0.3,
hue 0.05) and a random gamma in [0.5, 2] with probability 0.5 (Table 3).
Evaluation: Resize((s, s)). The IIITDMJ logits are saved; tables/make_tables.py labels an image smoke when s(x) > 0.

Outputs in --out: source_{cfg}_s{seed}.pt (weights), source_{cfg}_s{seed}.json (record, written last),
source_{cfg}_s{seed}_logits.npz (USTC test and IIITDMJ logits; IIITDMJ rows in split-file order).

python scripts/train_source.py --cfg mbv3_baseline --seed 42 --ustc <USTC parquet dir> --iiitdmj-cache <dir> --out runs/source/s42
"""
import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.transforms import functional as TF

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from smoke.common import (CONFIGS, IMNET_MEAN, IMNET_STD, SmokeNet, check_platform, file_sha, save_npz,  # noqa: E402
                          set_determinism, state_sha, write_json)
from smoke.data import decode, load_iiitdmj_cache, load_iiitdmj_split, load_ustc, ustc_split  # noqa: E402


class RandomGamma:
    def __init__(self, gamma_range=(0.5, 2.0)):
        self.gamma_range = gamma_range

    def __call__(self, img):
        gamma = random.uniform(*self.gamma_range)
        arr = np.array(img).astype(np.float32) / 255.0
        arr = np.clip(np.power(arr, 1.0 / gamma), 0, 1)
        return Image.fromarray((arr * 255).astype(np.uint8))


class TrainSet(Dataset):
    def __init__(self, arr, idx, y, tf):
        self.arr, self.idx, self.y, self.tf = arr, idx, y, tf

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        return self.tf(Image.fromarray(self.arr[self.idx[i]])), self.y[i]


def seed_everything(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True, choices=sorted(CONFIGS)); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ustc", required=True); ap.add_argument("--iiitdmj-cache", default=None)
    ap.add_argument("--split", default=str(REPO / "splits" / "iiitdmj_split.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-epochs", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0, help="quick test: images per class per set")
    ap.add_argument("--allow-drift", action="store_true", help="run in an environment other than the reported one")
    a = ap.parse_args()
    set_determinism()
    env = check_platform(a.allow_drift)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tag = f"source_{a.cfg}_s{a.seed}"
    if a.limit: tag += f"_lim{a.limit}"
    if a.max_epochs != 100: tag += f"_ep{a.max_epochs}"
    t0 = time.time()

    recs = load_ustc(a.ustc)
    sp, split_sha = ustc_split(recs, a.seed)
    if a.limit:
        sp = {k: [x for c in range(6) for x in [r for r in v if r[1] == c][:a.limit]] for k, v in sp.items()}
    order = [r for k in ("train", "val", "test") for r, _ in sp[k]]
    pos = {r[0]: i for i, r in enumerate(order)}
    arr = np.stack([np.asarray(decode(r[1])) for r in order])           # (n, 256, 256, 3) uint8
    ix = {k: np.array([pos[r[0]] for r, _ in v]) for k, v in sp.items()}
    ys = {k: np.array([c for _, c in v]) for k, v in sp.items()}

    seed_everything(a.seed)
    model = SmokeNet(a.cfg).to(dev)
    init_sha = state_sha(model.state_dict())
    res = model.size
    norm = [T.Normalize(IMNET_MEAN, IMNET_STD)] if model.norm == "imagenet" else []
    color = [T.ColorJitter(brightness=0.8, contrast=0.6, saturation=0.3, hue=0.05),
             T.RandomApply([RandomGamma((0.5, 2.0))], p=0.5)] if a.cfg == "mbv3_coloraug" else []
    tr_tf = T.Compose([T.RandomResizedCrop(res, scale=(0.8, 1.0)), T.RandomRotation(20), T.RandomAffine(degrees=0, shear=15),
                       T.RandomHorizontalFlip(), T.RandomVerticalFlip(), *color, T.ToTensor(), *norm])
    resize = T.Resize((res, res))
    ev = {k: np.stack([np.asarray(resize(Image.fromarray(arr[i]))) for i in ix[k]]) for k in ("val", "test")}
    tl = DataLoader(TrainSet(arr, ix["train"], ys["train"], tr_tf), batch_size=16, shuffle=True, num_workers=2,
                    drop_last=False, generator=torch.Generator().manual_seed(a.seed))
    is_head = lambda n: any(k in n for k in ("classifier", "instance_norm"))
    opt = torch.optim.AdamW([{"params": [p for n, p in model.named_parameters() if not is_head(n)], "lr": 1e-4},
                             {"params": [p for n, p in model.named_parameters() if is_head(n)], "lr": 1e-3}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100, eta_min=1e-6)
    crit = nn.CrossEntropyLoss()

    def to_x(u8):
        x = torch.from_numpy(np.ascontiguousarray(u8)).permute(0, 3, 1, 2).contiguous().float().div(255)
        return TF.normalize(x, IMNET_MEAN, IMNET_STD) if model.norm == "imagenet" else x

    def logits(u8, bs=64):
        model.eval(); L = []
        with torch.no_grad():
            for s in range(0, len(u8), bs):
                L.append(model(to_x(u8[s:s + bs]).to(dev)).float().cpu())
        return torch.cat(L).numpy()

    best, best_state, best_ep, pat, hist = 0.0, None, 0, 0, []
    for ep in range(1, a.max_epochs + 1):
        model.train()
        for x, y in tl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(); crit(model(x), y).backward(); opt.step()
        sched.step()
        va = float((logits(ev["val"]).argmax(1) == ys["val"]).mean())
        hist.append(va)
        if va > best:
            best, best_ep, pat = va, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            pat += 1
        print(f"{tag} epoch {ep} val {va:.4f} best {best:.4f}@{best_ep} | {(time.time() - t0) / 60:.1f} min", flush=True)
        if pat >= 15:
            break
    model.load_state_dict(best_state)
    torch.save(best_state, out / f"{tag}.pt")
    Lt = logits(ev["test"])
    r = {"tag": tag, "cfg": a.cfg, "seed": a.seed, "limit": a.limit, "max_epochs": a.max_epochs, "best_epoch": best_ep,
         "epochs_run": len(hist), "val_hist": hist, "ustc_val": 100 * best,
         "ustc_test_6c": 100 * float((Lt.argmax(1) == ys["test"]).mean()), "split_sha": split_sha,
         "init_sha": init_sha, "state_sha": state_sha(best_state), "pt_sha": file_sha(out / f"{tag}.pt"), "env": env}
    Li = None
    if a.iiitdmj_cache:
        u8 = load_iiitdmj_cache(a.iiitdmj_cache, load_iiitdmj_split(a.split), res)
        Li = logits(u8)
    save_npz(out / f"{tag}_logits.npz", ustc_test=Lt, ustc_test_y=ys["test"], **({"iiitdmj": Li} if Li is not None else {}))
    r["minutes"] = round((time.time() - t0) / 60, 1)
    write_json(out / f"{tag}.json", r)
    print("DONE", tag, f"val {r['ustc_val']:.2f} test {r['ustc_test_6c']:.2f} epoch {best_ep}", flush=True)


if __name__ == "__main__":
    main()
