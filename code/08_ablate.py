"""Step 8: ablations of PoP (every variant re-tunes its lambda(s) on VAL only, then is evaluated once on TEST).
Usage: python 08_ablate.py MODEL -> results/ablate/{model}.csv, results/ablate/{model}_lamcurve_factor.csv"""
import os, sys
from importlib import import_module
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
R = import_module('05_rerank')
key = sys.argv[1] if len(sys.argv) > 1 else 'qwen7b'
LAMS = R.LAMS


def lme(a):
    m = a.max(1, keepdims=True)
    return (np.log(np.exp(a - m).mean(1, keepdims=True)) + m)[:, 0]


def main():
    w = pd.read_csv(os.path.join(DATA, 'words.csv'), keep_default_na=False); gt = dict(zip(w.wid, w['gt']))
    S = pd.read_parquet(os.path.join(RES, f'rerank/{key}/scored.parquet'))
    F = pd.read_parquet(os.path.join(RES, f'scores/{key}/fixed.parquet'))
    B = F[F.cond.str.startswith('bank')].pivot_table(index=['s', 'cand'], columns='cond', values='lp').reset_index()
    bc = [f'bank{k}' for k in range(8)]
    S = S.merge(B[['s', 'cand'] + bc], on=['s', 'cand'], how='left')
    S['y'] = S.wid.map(gt)
    V = (S.split == 'val').values; T = (S.split == 'test').values
    first = (~S.duplicated(['wid', 's'])).values

    def acc(mask, score):
        p = R.group_argmax(S[mask], score[mask])
        return float(np.mean([p[i] == gt[i[0]] for i in p.index]))

    def tune_eval(score_fn, mask_extra=None, lams=LAMS):
        """score_fn(lam) -> array over S. Returns (lam*, val_acc, test_wer)."""
        mv = V if mask_extra is None else V & mask_extra
        mt = T if mask_extra is None else T & mask_extra
        best = max(((acc(mv, score_fn(l)), -l, l) for l in lams))
        return best[2], best[0], 1 - acc(mt, score_fn(best[2]))

    rows = []
    def add(group, variant, lam, va, tw, note=''):
        rows.append(dict(group=group, variant=variant, lam=lam, val_acc=va, test_wer=tw, note=note)); print(rows[-1], flush=True)

    # A. bank size K
    for K in [1, 2, 4, 8]:
        rs = []
        subsets = [bc[i:i + K] for i in range(0, 8, K)]
        for sub in subsets:
            lb = lme(S[sub].values)
            rs.append(tune_eval(lambda l: S.lp_x.values - l * lb))
        add('bank size', f'K={K}', float(np.mean([r[0] for r in rs])), float(np.mean([r[1] for r in rs])),
            float(np.mean([r[2] for r in rs])), f'mean over {len(subsets)} disjoint banks; sd={np.std([r[2] for r in rs]):.4f}')
    # B. null type at fixed best-of-val (repeat main families for the ablation table)
    for name, col in [('none (MAP)', None), ('noise (VCD)', 'lp_noise'), ('no image (M3ID)', 'lp_noimg'), ('blank', 'lp_blank'),
                      ('shuffled x', 'lp_shuf'), ('one image (ICD)', 'lp_icd'), ('unigram corpus', 'logf'), ('bank K=8 (PoP)', 'lp_bank')]:
        if col is None:
            add('null', name, 0.0, acc(V, S.lp_x.values), 1 - acc(T, S.lp_x.values)); continue
        l, va, tw = tune_eval(lambda l, c=col: S.lp_x.values - l * S[c].values); add('null', name, l, va, tw)
    # C. candidate sources (restrict C; recall changes)
    src = S.src.astype(str)
    for name, m in [('n-best only', src.str.match(r'^(greedy|beam)')), ('n-best + Tesseract', src.str.match(r'^(greedy|beam|tess)')),
                    ('+ lexicon (uniform cost)', None), ('+ lexicon (learned channel)', pd.Series(True, index=S.index))]:
        if m is None:
            continue
        m = m.values
        rec = S[m & T].assign(h=lambda d: d.cand == d.y).groupby(['wid', 's']).h.any().mean()
        l, va, tw = tune_eval(lambda l: np.where(m, S.lp_x.values - l * S.lp_bank.values, -1e9))
        add('candidates', name, l, va, tw, f'test recall={rec:.4f}')
        mapw = 1 - acc(T, np.where(m, S.lp_x.values, -1e9))
        add('candidates', name + ' [MAP]', 0.0, acc(V, np.where(m, S.lp_x.values, -1e9)), mapw, f'test recall={rec:.4f}')
    # D. length normalisation
    l, va, tw = tune_eval(lambda l: (S.lp_x.values - l * S.lp_bank.values) / S.ntok.values); add('scoring', 'PoP / length', l, va, tw)
    # E. adaptive gate: statistic x number of bins
    st = {}
    st['entropy'] = S.ev.values
    g = S.groupby(['wid', 's']).lp_x
    top2 = g.transform(lambda v: np.sort(v.values)[-1] - (np.sort(v.values)[-2] if len(v) > 1 else -50))
    st['top-1 margin'] = -top2.values
    for sname, sv in st.items():
        for nb in [1, 2, 3, 4, 5]:
            qv = np.quantile(sv[V & first], np.linspace(0, 1, nb + 1)[1:-1])  # quantiles over val WORDS
            bins = np.digitize(sv, qv); lam = np.zeros(len(S))
            lb = {}
            for b in range(nb):
                mb = bins == b
                l, _, _ = tune_eval(lambda l: S.lp_x.values - l * S.lp_bank.values, mask_extra=mb)
                lam[mb] = l; lb[b] = l
            sc = S.lp_x.values - lam * S.lp_bank.values
            add('adaptive', f'{sname}, B={nb}', str(lb), acc(V, sc), 1 - acc(T, sc))
    # oracle: per-factor lambda (uses the true degradation factor, unavailable in practice)
    lam = np.zeros(len(S)); lb = {}
    for s in FACTORS:
        mb = (S.s == s).values
        l, _, _ = tune_eval(lambda l: S.lp_x.values - l * S.lp_bank.values, mask_extra=mb); lam[mb] = l; lb[s] = l
    sc = S.lp_x.values - lam * S.lp_bank.values
    add('adaptive', 'oracle per-factor lambda', str(lb), acc(V, sc), 1 - acc(T, sc))
    out = pd.DataFrame(rows); os.makedirs(os.path.join(RES, 'ablate'), exist_ok=True)
    out.to_csv(os.path.join(RES, f'ablate/{key}.csv'), index=False)
    # descriptive lambda curves per factor on TEST and VAL (for the figure; not used for selection)
    cur = []
    for s in FACTORS:
        for sp, M in [('val', V), ('test', T)]:
            mb = M & (S.s == s).values
            for l in LAMS:
                cur.append(dict(s=s, split=sp, lam=float(l), wer=1 - acc(mb, S.lp_x.values - l * S.lp_bank.values),
                                wer_noise=1 - acc(mb, S.lp_x.values - l * S.lp_noise.values),
                                wer_noimg=1 - acc(mb, S.lp_x.values - l * S.lp_noimg.values),
                                wer_icd=1 - acc(mb, S.lp_x.values - l * S.lp_icd.values)))
    pd.DataFrame(cur).to_csv(os.path.join(RES, f'ablate/{key}_lamcurve_factor.csv'), index=False)


if __name__ == '__main__':
    main()
