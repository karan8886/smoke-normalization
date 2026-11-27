"""Adaptation with target labels, and the target-trained model.

Stages (one result file per job; an existing result file is skipped unless --force):
  free    unadapted model, threshold refit and linear probe at N = 50..800 labels, three label draws
  sweep   learning-rate selection for fine-tuning (--arm ft) or LP-FT (--arm lpft): N = 800, seed 42, draw 0
  train   fine-tuning or LP-FT at N = 50..800 with the selected learning rate, for the given draws
  target  target-trained model at one learning rate (--lr): ImageNet weights, whole training set

Label draws: class-balanced, at most one image per group (GOES scan; IIITDMJ group); three
independent draws, the same for every backbone and seed; within a draw the label sets are nested in N.
Unadapted model: the score s(x) is the smoke logit minus the log-sum-exp of the other five logits (the log-odds of
smoke after summing the five non-smoke softmax probabilities); every method labels an image smoke when s(x) > 0. Threshold refit: the threshold on that score that maximizes balanced accuracy
on the N labels. Linear probe: StandardScaler + L2 logistic regression on frozen features; C by 5-fold cross-validation
within the N labels (grouped; highest mean balanced accuracy, ties to the smaller C).
Fine-tuning: all parameters except the input Instance Normalization and the unused six-class head, with a new
two-class head (LP-FT: starting from the linear probe's head); AdamW (weight
decay 1e-4), batch 16, cosine schedule, cross-entropy, no augmentation, the larger of 50 epochs and 500
optimizer steps, no early stopping, BatchNorm statistics fixed. Learning rate selected on the validation set by balanced accuracy, then AUROC, then
the lower rate; grid extended by up to two steps when the best value is at its edge, within 1e-6 to 1e-3.
Target-trained model: the same procedure from ImageNet weights on the whole training set (fog-free images for
IIITDMJ), BatchNorm statistics updated; its learning rate is selected on the GOES validation set and used for both targets.

python scripts/adapt.py --stage free --dataset goes --data goes_smoke.npz --cfg mbv3_baseline --seed 42 \
    --ckpt runs/source/s42/source_mbv3_baseline_s42.pt --out runs/adapt
(IIITDMJ: --dataset iiitdmj --data <IIITDMJ cache dir>; the fog-free images are used.)
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from smoke.common import (CONFIGS, FEAT_DIM, IMNET_MEAN, IMNET_STD, SMOKE, SmokeNet, check_platform, file_sha, now,  # noqa: E402
                          pin_bn, save_npz, seed_all, set_determinism, state_sha, write_json)
from smoke.data import Target  # noqa: E402

BUDGETS = (50, 100, 200, 400, 800)
DRAW_KEY = {"goes": 41, "iiitdmj": 29}
C_BASE = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
LR_STEPS = [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
GRID = {"ft": [1e-5, 3e-5, 1e-4, 3e-4], "lpft": [3e-6, 1e-5, 3e-5, 1e-4], "target": [3e-5, 1e-4, 3e-4]}
MAX_EXT = 2


def n_steps(n, override=0):
    return override or max(50 * math.ceil(n / 16), 500)


def r2(x):
    return float(f"{x:.2g}")


# ------------------------------------------------------------------ label draws
def draw_lists(D, d, key):
    """Groups in a random order, one random image per group, until 400 per class. The N-label set is P[:N/2] + Q[:N/2]."""
    rng = np.random.RandomState(key * 100003 + d)
    members = {}
    for i in D.pool:
        members.setdefault(int(D.group[i]), []).append(int(i))
    gids = np.array(sorted(members))
    pos, neg = [], []
    for k in rng.permutation(len(gids)):
        mem = members[int(gids[k])]
        i = mem[rng.randint(len(mem))]
        (pos if D.y[i] == 1 else neg).append(i)
        if len(pos) >= 400 and len(neg) >= 400:
            break
    assert len(pos) >= 400 and len(neg) >= 400, "the pool cannot supply 400 per class, one per group"
    return np.array(pos[:400]), np.array(neg[:400])


def labels_for(P, Q, N):
    return np.concatenate([P[:N // 2], Q[:N // 2]])


# ------------------------------------------------------------------ linear probe and threshold
def fit_lp(X, y, groups):
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    folds = list(cv.split(X, y, groups))
    scores = {}

    def score(C):
        s = []
        for a, b in folds:
            sc = StandardScaler().fit(X[a])
            clf = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(X[a]), y[a])
            s.append(balanced_accuracy_score(y[b], clf.predict(sc.transform(X[b]))))
        return float(np.mean(s))

    for C in C_BASE:
        scores[C] = score(C)
    while True:                                   # extend the grid by factors of 10 while the best C is at its edge
        Cs = sorted(scores); best = max(scores.values())
        win = min(c for c in Cs if scores[c] == best)
        if win == Cs[0] and Cs[0] / 10 >= 1e-6 * 0.999:
            scores[r2(Cs[0] / 10)] = score(r2(Cs[0] / 10)); continue
        if win == Cs[-1] and Cs[-1] * 10 <= 1e6 * 1.001:
            scores[r2(Cs[-1] * 10)] = score(r2(Cs[-1] * 10)); continue
        break
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=win, max_iter=2000).fit(sc.transform(X), y)
    return clf, sc, win


def fold_head(clf, sc, dim):
    """Linear probe (scaler + logistic regression) as an equivalent two-class linear layer."""
    coef = clf.coef_[0].astype(np.float32)
    mean, std = sc.mean_.astype(np.float32), sc.scale_.astype(np.float32)
    W = np.zeros((2, dim), np.float32); W[1] = coef / std
    B = np.zeros(2, np.float32); B[1] = float(clf.intercept_[0]) - float(np.sum(coef * mean / std))
    return W, B


def fit_threshold(m, y):
    cand = np.concatenate([[m.min() - 1], (np.sort(m)[:-1] + np.sort(m)[1:]) / 2, [m.max() + 1]])
    return float(max(cand, key=lambda t: (balanced_accuracy_score(y, (m > t).astype(int)), -abs(t))))


def margin(L):
    """Log-odds of smoke against the other five classes."""
    o = np.delete(L, SMOKE, axis=1)
    mx = o.max(1)
    return L[:, SMOKE] - (mx + np.log(np.exp(o - mx[:, None]).sum(1)))


def metrics(y, pred, score):
    return 100 * balanced_accuracy_score(y, pred), 100 * roc_auc_score(y, score)


# ------------------------------------------------------------------ model
class AdaptNet(nn.Module):
    """SmokeNet with the input normalization of source training and an optional two-class head (no dropout)."""

    def __init__(self, cfg, init, ckpt=None, state=None):
        super().__init__()
        self.net = SmokeNet(cfg, pretrained=(init == "imagenet" and state is None), probe_forward=False)
        self.ckpt_sha = None
        if state is not None:
            self.net.load_state_dict(state, strict=True)
        elif init == "source":
            self.net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
            self.ckpt_sha = file_sha(ckpt)
        self.size, self.norm, self.arch = self.net.size, self.net.norm, self.net.arch
        self.register_buffer("mean", torch.tensor(IMNET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMNET_STD).view(1, 3, 1, 1), persistent=False)
        self.head2 = None

    def features(self, x):
        if self.norm == "imagenet":
            x = (x - self.mean) / self.std
        return self.net.features(x)

    def logits6(self, x):
        return self.net.classifier(self.features(x))

    def forward(self, x):
        return self.head2(self.features(x))


@torch.no_grad()
def extract(m, D, bs=128):
    F_, L_ = [], []
    for i in range(0, len(D.y), bs):
        f = m.features(D.batch(np.arange(i, min(i + bs, len(D.y)))))
        F_.append(f.float().cpu()); L_.append(m.net.classifier(f).float().cpu())
    return torch.cat(F_).numpy(), torch.cat(L_).numpy()


def _close(a, b, rel):
    return float(np.max(np.abs(a - b))) <= rel * max(1.0, float(np.max(np.abs(b))))


def train_eval(state, cfg, init, D, tr, lr, seed, F_, head=None, eval_idx=None, bn_adapt=False, steps_override=0):
    """Fine-tuning (head None: new two-class head) or LP-FT (head = folded linear probe).
    bn_adapt=False: BatchNorm statistics fixed; True (target-trained model): updated, incomplete last batch dropped.
    Returns (prediction, score) on eval_idx."""
    dev = D.dev
    seed_all(seed)
    m = AdaptNet(cfg, init, state=state)
    m.head2 = nn.Linear(FEAT_DIM[m.arch], 2)
    if head is not None:
        with torch.no_grad():
            m.head2.weight.copy_(torch.from_numpy(head[0])); m.head2.bias.copy_(torch.from_numpy(head[1]))
    m = m.to(dev)
    for n, p in m.net.named_parameters():          # input Instance Normalization and the unused six-class head stay fixed
        if n.startswith(("instance_norm.", "classifier.")):
            p.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    steps = n_steps(len(tr), steps_override)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 0.5 * (1 + math.cos(math.pi * min(k, steps) / steps)))

    # checks on up to 64 training images: features equal the extracted features; LP-FT starts at the probe
    g_idx = tr[:64]
    ref_margin = F_[g_idx] @ head[0][1] + head[1][1] if head is not None else None
    for mode in (("eval",) if bn_adapt else ("eval", "train_fixed_bn")):
        if mode == "eval":
            m.eval()
        else:
            m.train(); pin_bn(m)
        with torch.no_grad():
            f = m.features(D.batch(g_idx)).float().cpu().numpy()
            assert _close(f, F_[g_idx], 1e-3), f"features ({mode}) differ from the extracted features"
            if ref_margin is not None:
                lg = m.head2(torch.from_numpy(f).to(dev)).float().cpu().numpy()
                assert _close(lg[:, 1] - lg[:, 0], ref_margin, 1e-3), f"LP-FT start differs from the probe ({mode})"
    m.train()
    if not bn_adapt:
        pin_bn(m)
    g = torch.Generator(); g.manual_seed(seed)
    tr_t = torch.as_tensor(tr, device=dev)
    yt = torch.as_tensor(D.y, device=dev)
    k = 0
    bad = torch.zeros((), dtype=torch.bool, device=dev)
    while k < steps:
        perm = tr_t[torch.randperm(len(tr), generator=g).to(dev)]
        nb = len(tr) // 16 if bn_adapt else math.ceil(len(tr) / 16)
        for b in range(nb):
            if k >= steps:
                break
            idx = perm[b * 16:(b + 1) * 16]
            loss = nn.functional.cross_entropy(m(D.batch(idx)), yt[idx])
            bad |= ~torch.isfinite(loss)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); k += 1
        if bool(bad):
            raise FloatingPointError(f"non-finite loss before step {k}")
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(eval_idx), 128):
            out.append(m(D.batch(eval_idx[i:i + 128])).float().cpu())
    lg = torch.cat(out).numpy()
    return lg.argmax(1), lg[:, 1] - lg[:, 0]


def select_lr(results):
    """results: {lr: {'val_bal', 'val_auc'} or {'diverged'}}. Highest validation balanced accuracy, then AUROC, then lower lr."""
    key = lambda lr: (-1.0, -1.0, -lr) if results[lr].get("diverged") else (results[lr]["val_bal"], results[lr]["val_auc"], -lr)
    lrs = sorted(results)
    win = max(lrs, key=key)
    strict = all(key(win)[:2] > key(l)[:2] for l in lrs if l != win)
    return win, strict, lrs


def next_lr(win, strict, lrs):
    """The next learning rate to try when a strict winner lies at the edge of the tried rates, else None."""
    i = LR_STEPS.index(win)
    if strict and win == lrs[0] and i > 0:
        return LR_STEPS[i - 1]
    if strict and win == lrs[-1] and i < len(LR_STEPS) - 1:
        return LR_STEPS[i + 1]
    return None


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["free", "sweep", "train", "target"])
    ap.add_argument("--dataset", required=True, choices=["goes", "iiitdmj"])
    ap.add_argument("--data", required=True, help="GOES: goes_smoke.npz; IIITDMJ: cache directory")
    ap.add_argument("--split", default=str(REPO / "splits" / "iiitdmj_split.json"))
    ap.add_argument("--cfg", required=True, choices=sorted(CONFIGS)); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--draws", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--budgets", type=int, nargs="+", default=list(BUDGETS))
    ap.add_argument("--arm", choices=["ft", "lpft"]); ap.add_argument("--ckpt", default=None)
    ap.add_argument("--lr", type=float, default=None, help="target stage: learning rate")
    ap.add_argument("--sweep-dir", default=None, help="train stage: folder with the sweep result")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps-override", type=int, default=0, help="quick test only")
    ap.add_argument("--force", action="store_true"); ap.add_argument("--allow-drift", action="store_true")
    a = ap.parse_args()
    set_determinism()
    env = check_platform(a.allow_drift)
    key = DRAW_KEY[a.dataset]
    ds = "goes" if a.dataset == "goes" else "iiitdmj_ff"
    init = "imagenet" if a.stage == "target" else "source"
    if init == "source":
        assert a.ckpt, "--ckpt (source checkpoint) required"
    if a.stage in ("sweep", "train"):
        assert a.arm, "--arm required"
    if a.stage == "sweep":
        assert a.seed == 42, "learning rates are selected with seed 42, draw 0"
    if a.stage == "target":
        assert a.lr in LR_STEPS, f"--lr must be one of {LR_STEPS}"
    quick = "_QUICK" if a.steps_override else ""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tag = f"{ds}_{a.cfg}_s{a.seed}{quick}"
    result = {"free": out / f"free_{tag}.json", "sweep": out / f"sweep_{ds}_{a.cfg}_{a.arm}{quick}.json",
              "train": out / f"train_{tag}_{a.arm}_d{'-'.join(map(str, a.draws))}.json",
              "target": out / f"target_{ds}_{a.cfg}_s{a.seed}_lr{a.lr:g}{quick}.json" if a.lr else None}[a.stage]
    if result.exists() and not a.force:
        print("skip (done):", result, flush=True); return
    logf = open(out / f"log_{result.stem}.txt", "a", encoding="utf-8")

    def log(s):
        line = f"[{now()}] {s}"; print(line, flush=True); logf.write(line + "\n"); logf.flush()

    D = Target(a.dataset, a.data, CONFIGS[a.cfg][1], dev, split_file=a.split)
    te, nv = D.test, len(D.val)
    ev = np.concatenate([D.val, D.test])
    base = {"dataset": ds, "data_id": D.data_id, "cfg": a.cfg, "init": init, "seed": a.seed, "n_val": int(nv),
            "n_test": int(len(te)), "n_pool": int(len(D.pool)), "env": env, "steps_override": a.steps_override}
    t_job = time.time()
    scores, recs = {}, []

    if init == "source":
        m = AdaptNet(a.cfg, "source", a.ckpt).to(dev).eval()
    else:
        seed_all(a.seed * 10)                     # reproducible six-class head initialization (unused by the model)
        m = AdaptNet(a.cfg, "imagenet").to(dev).eval()
    base["ckpt_sha"] = m.ckpt_sha
    state = {k: v.detach().cpu().clone() for k, v in m.net.state_dict().items()}
    base["base_state_sha"] = state_sha(state)
    F_, L_ = extract(m, D)
    del m
    log(f"{tag}: features {F_.shape}")

    def add(arm, N, d, pred, score, **kw):
        ba, auc = metrics(D.y[te], pred, score)
        recs.append({"arm": arm, "N": N, "draw": d, "bal_acc": ba, "auc": auc, **kw})
        scores[f"{arm}|{N}|{d}"] = score.astype(np.float32)
        log(f"{tag} {arm} N={N} draw={d} balanced accuracy {ba:.2f} AUROC {auc:.2f} {kw}")

    def val_metrics(pred, score):
        vb, va = metrics(D.y[D.val], pred[:nv], score[:nv])
        return {"val_bal": vb, "val_auc": va}

    if a.stage == "free":
        mg = margin(L_)
        add("unadapted", 0, -1, (mg[te] > 0).astype(int), mg[te])
        for d in a.draws:
            P, Q = draw_lists(D, d, key)
            for N in a.budgets:
                tr = labels_for(P, Q, N)
                assert len(set(D.group[tr])) == N and not set(tr) & set(te)
                t = fit_threshold(mg[tr], D.y[tr])
                add("threshold", N, d, (mg[te] > t).astype(int), mg[te], thr=t)
                clf, sc, C = fit_lp(F_[tr], D.y[tr], D.group[tr])
                add("lp", N, d, clf.predict(sc.transform(F_[te])), clf.decision_function(sc.transform(F_[te])), C=C)

    elif a.stage == "sweep":
        P, Q = draw_lists(D, 0, key)
        trn = labels_for(P, Q, 800)
        assert len(set(D.group[trn])) == 800 and not set(trn) & set(ev)
        head, C = None, None
        if a.arm == "lpft":
            clf, sc, C = fit_lp(F_[trn], D.y[trn], D.group[trn]); head = fold_head(clf, sc, F_.shape[1])
        res = {}

        def run(lr):
            # validation and test images are scored in one pass; only the validation scores are used
            pred, score = train_eval(state, a.cfg, init, D, trn, lr, 42 * 10 + 0, F_, head, ev,
                                     steps_override=a.steps_override)
            res[lr] = val_metrics(pred, score)
            log(f"  {a.arm} lr {lr:g}: validation balanced accuracy {res[lr]['val_bal']:.2f} AUROC {res[lr]['val_auc']:.2f}")

        for lr in GRID[a.arm]:
            run(lr)
        ext = capped = 0
        while True:
            win, strict, lrs = select_lr(res)
            nxt = next_lr(win, strict, lrs)
            if nxt is None or nxt in res:
                break
            if ext >= MAX_EXT:
                capped = 1; break
            ext += 1; log(f"  extend grid to {nxt:g}"); run(nxt)
        base.update(arm=a.arm, selected_lr=win, grid=GRID[a.arm], extended=ext, capped=bool(capped), C=C,
                    validation={f"{k:g}": v for k, v in sorted(res.items())})

    elif a.stage == "train":
        sw = json.loads((Path(a.sweep_dir) / f"sweep_{ds}_{a.cfg}_{a.arm}{quick}.json").read_text())
        assert sw["data_id"] == D.data_id and sw["cfg"] == a.cfg and sw["arm"] == a.arm, "sweep result from other data"
        lr = sw["selected_lr"]
        for d in a.draws:
            P, Q = draw_lists(D, d, key)
            for N in a.budgets:
                tr = labels_for(P, Q, N)
                assert len(set(D.group[tr])) == N and not set(tr) & set(te)
                head = None
                if a.arm == "lpft":
                    clf, sc, C = fit_lp(F_[tr], D.y[tr], D.group[tr]); head = fold_head(clf, sc, F_.shape[1])
                t0 = time.time()
                pred, score = train_eval(state, a.cfg, init, D, tr, lr, a.seed * 10 + d, F_, head, te,
                                         steps_override=a.steps_override)
                add(a.arm, N, d, pred, score, lr=lr, steps=n_steps(N, a.steps_override), sec=round(time.time() - t0))
        base.update(arm=a.arm, lr=lr)

    else:  # target-trained model
        tr = np.array(D.pool, dtype=int)
        try:
            pred, score = train_eval(state, a.cfg, init, D, tr, a.lr, a.seed * 10 + 0, F_, None, ev, bn_adapt=True,
                                     steps_override=a.steps_override)
            r = dict(val_metrics(pred, score), diverged=None)
            r["test_bal"], r["test_auc"] = metrics(D.y[te], pred[nv:], score[nv:])
            scores[f"target|{a.lr:g}"] = score.astype(np.float32)
        except FloatingPointError as e:           # recorded; ranks below every finite learning rate
            r = {"val_bal": None, "val_auc": None, "test_bal": None, "test_auc": None, "diverged": str(e)}
        log(f"target lr {a.lr:g}: {r}")
        base.update(arm="target", lr=a.lr, steps=n_steps(len(tr), a.steps_override), n_train=int(len(tr)), **r)

    save_npz(out / f"scores_{result.stem}.npz", val_idx=D.val, test_idx=te, y_val=D.y[D.val], y_test=D.y[te], **scores)
    write_json(result, dict(base, records=recs, minutes=round((time.time() - t_job) / 60, 1)))
    log("DONE")


if __name__ == "__main__":
    main()
