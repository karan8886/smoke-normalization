"""Compute the reported numbers from the run outputs and write Tables 2, 4 and 5 (LaTeX) and Fig. 2 of the paper.

Expected layout under --runs (as written by the scripts in scripts/):
  source/s{seed}/source_{cfg}_s{seed}.json, ..._logits.npz   cfg: {b}_baseline, {b}_in
  adapt/free_{ds}_{b}_baseline_s{seed}.json, scores_free_...   ds: goes, iiitdmj_ff
  adapt/train_{ds}_{b}_baseline_s{seed}_{ft|lpft}_d0-1-2.json, scores_train_...
  target/target_{ds}_{b}_baseline_s{seed}_lr{lr}.json, scores_target_...
Seeds 42, 1, 7; b in mbv3, r50, mobilevit, levit, vit. Mean +- SD (ddof 1) over seeds, or over 3 seeds x 3 label draws.

python tables/make_tables.py --runs runs --out tables_out
"""
import argparse
import glob
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.adapt import select_lr  # noqa: E402

SEEDS = [42, 1, 7]
BB = ['mbv3', 'r50', 'mobilevit', 'levit', 'vit']
NAME = {'mbv3': 'MBv3', 'r50': 'ResNet-50', 'mobilevit': 'MobileViT-S', 'levit': 'LeViT-128', 'vit': 'ViT-Tiny'}
NS = [50, 100, 200, 400, 800]
DS = ['iiitdmj_ff', 'goes']


# ------------------------------------------------------------------ metrics
def bal(p, y):
    return 50 * (p[y == 1].mean() + (1 - p[y == 0]).mean())


def margin(L):
    return L[:, 5] - logsumexp(np.delete(L, 5, 1), 1)


# table captions
CAP_MAIN = r'''Direct transfer. Models trained on USTC and evaluated on the USTC and IIITDMJ test images (\%, mean $\pm$ SD over seeds 42, 1, 7). 6-class acc.: accuracy over the six USTC classes; Bal.: balanced accuracy of smoke vs.\ non-smoke; AUROC: area under the receiver operating characteristic curve of the smoke score'''
CAP_DIAG = r'''Adaptation steps for MBv3 (without Instance Normalization) on each target. Bal.: balanced accuracy; TPR: true positive rate (share of smoke images detected); TNR: true negative rate (share of non-smoke images correctly rejected); all in \%. Mean $\pm$ SD over seeds 42, 1, 7, and for rows with $N$ labels over 3 seeds $\times$ 3 label draws. The threshold refit changes only the threshold, so its AUROC (---) is that of the unadapted model. LP: linear probe on frozen features; FT: full fine-tuning; LP-FT: linear probe, then fine-tuning~\cite{kumar2022finetuning}'''
CAP_LAD = r'''Adaptation across architectures. All five backbones: balanced accuracy (Bal.) and AUROC (\%) on both targets; LP, FT, and LP-FT use $N\!=\!800$ target labels. They are compared with the unadapted model and the target-trained model. Mean $\pm$ SD over seeds 42, 1, 7 (unadapted, target-trained) or 3 seeds $\times$ 3 label draws ($N\!=\!800$)'''


def ms(v, sd=True):
    v = [float(x) for x in v]
    m = st.mean(v)
    # a mean that rounds to 100.0 or an SD that rounds to 0.0 is shown with two decimals; the mean is rounded down
    # only where it would otherwise show 100.00, and the SD is rounded up, so neither is shown as 100 or 0
    if f'{m:.1f}' == '100.0' or (sd and len(v) > 1 and f'{st.stdev(v):.1f}' == '0.0'):
        if f'{m:.2f}' == '100.00':
            m = int(m * 100) / 100
        if not sd or len(v) < 2:
            return f'{m:.2f}'
        sdu = -(-st.stdev(v) * 100 // 1) / 100
        return f'${m:.2f} \\pm {sdu:.2f}$'
    if not sd or len(v) < 2:
        return f'{m:.1f}'
    return f'${m:.1f} \\pm {st.stdev(v):.1f}$'


def mean(v):
    return st.mean(float(x) for x in v)


# ------------------------------------------------------------------ collect
def collect(R):
    R = Path(R)
    J = lambda p: json.loads(Path(p).read_text())
    split = J(REPO / 'splits' / 'iiitdmj_split.json')
    y = np.array(split['y']); fog = np.array(split['fog']).astype(bool)
    te = np.zeros(len(y), bool); te[split['test']] = True
    SUB = {'ff': te & ~fog, 'fog': te & fog}

    def iiit_metrics(L):
        m = margin(L); p = (m > 0).astype(int); r = {}
        for k, mk in SUB.items():
            r[f'bal_{k}'] = bal(p[mk], y[mk]); r[f'auc_{k}'] = 100 * roc_auc_score(y[mk], m[mk])
        return r

    D = {}
    # Table 2: source models on IIITDMJ
    T1 = {}
    for b in BB:
        for arm in ['baseline', 'in']:
            rs = []
            for s in SEEDS:
                tag = f'source_{b}_{arm}_s{s}'
                j = J(R / 'source' / f's{s}' / f'{tag}.json'); z = np.load(R / 'source' / f's{s}' / f'{tag}_logits.npz')
                r = iiit_metrics(z['iiitdmj'])
                Lu, yu = z['ustc_test'], z['ustc_test_y']
                r['ustc6'] = j['ustc_test_6c']; r['ustc_bin_bal'] = bal((margin(Lu) > 0).astype(int), (yu == 5).astype(int))
                rs.append(r)
            T1[f'{b}_{arm}'] = {k: [r[k] for r in rs] for k in rs[0]}
    D['T1'] = T1
    # adaptation with target labels
    LD = {}
    for ds in DS:
        for b in BB:
            for s in SEEDS:
                fj = J(R / 'adapt' / f'free_{ds}_{b}_baseline_s{s}.json')
                zs = np.load(R / 'adapt' / f'scores_free_{ds}_{b}_baseline_s{s}.npz'); yt = zs['y_test']
                for r in fj['records']:
                    if r['arm'] == 'unadapted':
                        p = (zs['unadapted|0|-1'] > 0).astype(int)
                        LD.setdefault((ds, b, 'unadapted', 0), []).append(dict(seed=s, draw=-1, bal=bal(p, yt), auc=r['auc'],
                                                                               tpr=100 * p[yt == 1].mean(), tnr=100 * (1 - p[yt == 0].mean())))
                        continue
                    sc = zs[f"{r['arm']}|{r['N']}|{r['draw']}"]
                    p = (sc > (r['thr'] if r['arm'] == 'threshold' else 0.0)).astype(int)
                    LD.setdefault((ds, b, r['arm'], r['N']), []).append(dict(seed=s, draw=r['draw'], bal=r['bal_acc'], auc=r['auc'],
                                                                           tpr=100 * p[yt == 1].mean(), tnr=100 * (1 - p[yt == 0].mean())))
                for arm in ['ft', 'lpft']:
                    f = R / 'adapt' / f'train_{ds}_{b}_baseline_s{s}_{arm}_d0-1-2.json'
                    zt = np.load(f.with_name('scores_' + f.stem + '.npz'))
                    for r in J(f)['records']:
                        p = (zt[f"{arm}|{r['N']}|{r['draw']}"] > 0).astype(int)
                        LD.setdefault((ds, b, arm, r['N']), []).append(dict(seed=s, draw=r['draw'], bal=r['bal_acc'], auc=r['auc'],
                                                                          tpr=100 * p[yt == 1].mean(), tnr=100 * (1 - p[yt == 0].mean())))
    D['LD'] = LD
    # target-trained model: learning rate selected on the GOES validation set (seed 42), used for both targets
    CE = {}
    for b in BB:
        cfg = f'{b}_baseline'
        res = {float(J(f)['lr']): J(f) for f in glob.glob(str(R / 'target' / f'target_goes_{cfg}_s42_lr*.json'))
               if not f.endswith('_QUICK.json')}
        lr, _, _ = select_lr(res)
        for ds in DS:
            for s in SEEDS:
                f = R / 'target' / f'target_{ds}_{cfg}_s{s}_lr{lr:g}.json'
                j = J(f); z = np.load(f.with_name('scores_' + f.stem + '.npz'))
                nv = len(z['val_idx']); stt = z[f'target|{lr:g}'][nv:]; yt = z['y_test']; p = (stt > 0).astype(int)
                CE.setdefault((ds, b), []).append(dict(seed=s, bal=j['test_bal'], auc=j['test_auc'], tpr=100 * p[yt == 1].mean(),
                                                       tnr=100 * (1 - p[yt == 0].mean()), lr=lr))
    D['CE'] = CE
    return D


# ------------------------------------------------------------------ Tables 2, 4, 5 and Fig. 2
def write_tables(D, OUT):
    LD, CE = D['LD'], D['CE']
    ld = lambda ds, bb, arm, n, k: [r[k] for r in LD[(ds, bb, arm, n)]]

    def t2(label, cfg):
        t = D['T1'][cfg]
        return (f'{label} & {ms(t["ustc6"])} & {ms(t["ustc_bin_bal"])} & {ms(t["bal_ff"])} & {ms(t["auc_ff"])} '
                f'& {ms(t["bal_fog"])} & {ms(t["auc_fog"])} \\\\')

    T2 = [r'\begin{table*}[!t]', r'\centering', r'\caption{' + CAP_MAIN + '}',
          r'\label{tab:main}', r'\small',
          r'\begin{tabular}{lcccccc}', r'\toprule',
          r'Model & \multicolumn{2}{c}{USTC} & \multicolumn{2}{c}{IIITDMJ fog-free} & \multicolumn{2}{c}{IIITDMJ fog} \\',
          r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}',
          r' & 6-class acc. & Bal. & Bal. & AUROC & Bal. & AUROC \\',
          r'\midrule', r'\multicolumn{7}{l}{\textit{CNNs}} \\',
          t2('MBv3~\\cite{howard2019mobilenetv3}', 'mbv3_baseline'),
          t2('ResNet-50~\\cite{he2016resnet}', 'r50_baseline'),
          r'\midrule', r'\multicolumn{7}{l}{\textit{Hybrid / transformer}} \\',
          t2('MobileViT-S~\\cite{mehta2022mobilevit}', 'mobilevit_baseline'),
          t2('LeViT-128~\\cite{graham2021levit}', 'levit_baseline'),
          t2('ViT-Tiny~\\cite{touvron2021deit}', 'vit_baseline'),
          r'\midrule', r'\multicolumn{7}{l}{\textit{With Instance Normalization at the input}} \\']
    for b in BB:
        T2.append(t2(NAME[b] + '+IN', f'{b}_in'))
    T2 += [r'\bottomrule', r'\end{tabular}', r'\end{table*}']

    def t4cells(ds, arm, n):
        if arm == 'target':
            return [ms([r[k] for r in CE[(ds, 'mbv3')]]) for k in ['bal', 'auc', 'tpr', 'tnr']]
        auc = '---' if arm == 'threshold' else ms(ld(ds, 'mbv3', arm, n, 'auc'))
        return [ms(ld(ds, 'mbv3', arm, n, 'bal')), auc, ms(ld(ds, 'mbv3', arm, n, 'tpr')), ms(ld(ds, 'mbv3', arm, n, 'tnr'))]

    T4SPEC = [('\\textit{No target labels}', None), ('Unadapted', ('unadapted', 0)),
              ('\\textit{Target labels, frozen backbone}', None),
              ('Threshold refit, $N\\!=\\!50$', ('threshold', 50)), ('Threshold refit, $N\\!=\\!800$', ('threshold', 800)),
              ('LP, $N\\!=\\!50$', ('lp', 50)), ('LP, $N\\!=\\!800$', ('lp', 800)),
              ('\\textit{Target labels, backbone updated}', None),
              ('FT, $N\\!=\\!50$', ('ft', 50)), ('FT, $N\\!=\\!800$', ('ft', 800)),
              ('LP-FT, $N\\!=\\!800$', ('lpft', 800)),
              ('Target-trained', ('target', 0))]
    T4 = [r'\begin{table*}[!t]', r'\centering', r'\caption{' + CAP_DIAG + '}',
          r'\label{tab:diagnostic}', r'\footnotesize', r'\setlength{\tabcolsep}{4pt}',
          r'\begin{tabular}{lcccccccc}', r'\toprule',
          r' & \multicolumn{4}{c}{IIITDMJ fog-free (MODIS)} & \multicolumn{4}{c}{GOES} \\',
          r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}',
          r'Method & Bal. & AUROC & TPR & TNR & Bal. & AUROC & TPR & TNR \\']
    for lab, spec in T4SPEC:
        if spec is None:
            T4 += [r'\midrule', f'\\multicolumn{{9}}{{l}}{{{lab}}} \\\\']
            continue
        T4.append(f'{lab} & ' + ' & '.join(t4cells('iiitdmj_ff', *spec) + t4cells('goes', *spec)) + ' \\\\')
    T4 += [r'\bottomrule', r'\end{tabular}', r'\end{table*}']

    T5 = [r'\begin{table*}[!t]', r'\centering', r'\caption{' + CAP_LAD + '}',
          r'\label{tab:ladder}', r'\footnotesize', r'\setlength{\tabcolsep}{3.5pt}',
          r'\begin{tabular}{llccccc}', r'\toprule',
          r'Metric & Backbone & Unadapted & LP & FT & LP-FT & Target-trained \\']
    for ds, dname in [('iiitdmj_ff', 'IIITDMJ fog-free'), ('goes', 'GOES')]:
        T5 += [r'\midrule', f'\\multicolumn{{7}}{{l}}{{\\textit{{{dname}}}}} \\\\', r'\midrule']
        for k, kname in [('bal', 'Bal.'), ('auc', 'AUROC')]:
            if k == 'auc':
                T5.append(r'\cmidrule(lr){1-7}')
            for i, b in enumerate(BB):
                T5.append(f'{kname if i == 0 else ""} & {NAME[b]} & {ms(ld(ds, b, "unadapted", 0, k))} & '
                          f'{ms(ld(ds, b, "lp", 800, k))} & {ms(ld(ds, b, "ft", 800, k))} & {ms(ld(ds, b, "lpft", 800, k))} & '
                          f'{ms([r[k] for r in CE[(ds, b)]])} \\\\')
    T5 += [r'\bottomrule', r'\end{tabular}', r'\end{table*}']
    for name, lines in [('table2', T2), ('table4', T4), ('table5', T5)]:
        (OUT / f'{name}.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.linewidth': 0.6})
    ARMS = [('lp', 'LP', '-', '#1f77b4'), ('ft', 'FT', '--', '#d62728'), ('lpft', 'LP-FT', '-.', '#2ca02c')]
    fig, axes = plt.subplots(2, 5, figsize=(7.16, 3.3), sharex=True)
    for r_, (ds, dname, ylim) in enumerate([('iiitdmj_ff', 'IIITDMJ fog-free', (88, 100)), ('goes', 'GOES', (66, 94))]):
        for c_, b in enumerate(BB):
            ax = axes[r_, c_]
            for arm, lab, ls, colr in ARMS:
                m = np.array([mean(ld(ds, b, arm, n, 'bal')) for n in NS])
                s = np.array([st.stdev(ld(ds, b, arm, n, 'bal')) for n in NS])
                ax.plot(NS, m, ls, color=colr, lw=1.1, marker='o', ms=2.2, label=lab)
                ax.fill_between(NS, m - s, m + s, color=colr, alpha=0.15, lw=0)
            ax.set_xscale('log'); ax.set_xticks(NS); ax.set_xticklabels([str(n) if n in (50, 200, 800) else '' for n in NS])
            ax.minorticks_off(); ax.set_ylim(*ylim); ax.set_yticks([90, 95, 100] if ds == 'iiitdmj_ff' else [70, 80, 90]); ax.grid(alpha=0.25, lw=0.4)
            if r_ == 0: ax.set_title(NAME[b], fontsize=8)
            if c_ == 0: ax.set_ylabel(f'{dname}\nbalanced acc. (%)')
            if r_ == 1: ax.set_xlabel('Target labels $N$')
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ['pdf', 'png']:
        fig.savefig(OUT / f'ladder_curves_lp_ft_lpft.{ext}', dpi=300, bbox_inches='tight')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    write_tables(collect(a.runs), out)
    print('wrote Tables 2, 4, 5 and Fig. 2 to', out)


if __name__ == '__main__':
    main()
