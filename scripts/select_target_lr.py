"""Learning-rate selection for the target-trained model, from the seed-42 results of `adapt.py --stage target`.

Same rule as for fine-tuning: highest validation balanced accuracy, then AUROC, then the lower rate; a diverged run
ranks below every finite one; when a strict winner lies at the edge of the tried rates, the next rate is run, up to two
steps beyond the grid. Prints, per backbone, the selected rate or the next rate to run.

python scripts/select_target_lr.py runs/target --dataset goes
(The rate selected on GOES is also used for IIITDMJ.)
"""
import argparse
import glob
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.adapt import GRID, MAX_EXT, next_lr, select_lr  # noqa: E402

CFGS = ["mbv3_baseline", "r50_baseline", "mobilevit_baseline", "levit_baseline", "vit_baseline"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("--dataset", choices=["goes", "iiitdmj"], default="goes")
    a = ap.parse_args()
    ds = "goes" if a.dataset == "goes" else "iiitdmj_ff"
    recs = {}
    for f in glob.glob(str(Path(a.root) / "**" / f"target_{ds}_*_s42_lr*.json"), recursive=True):
        if f.endswith("_QUICK.json"):
            continue
        r = json.loads(Path(f).read_text())
        recs.setdefault(r["cfg"], {})[float(r["lr"])] = r
    for cfg in CFGS:
        res = recs.get(cfg, {})
        missing = [lr for lr in GRID["target"] if lr not in res]
        if missing:
            print(f"{cfg}: grid incomplete (missing {missing})"); continue
        win, strict, lrs = select_lr(res)
        nxt = next_lr(win, strict, lrs)
        n_ext = len([l for l in lrs if l not in GRID["target"]])
        if nxt is not None and nxt not in res and n_ext < MAX_EXT:
            print(f"{cfg}: run learning rate {nxt:g} next")
        else:
            print(f"{cfg}: selected {win:g} (validation balanced accuracy {res[win]['val_bal']:.2f})")


if __name__ == "__main__":
    main()
