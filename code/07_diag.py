"""Step 7: prior-pull diagnosis on TEST words (descriptive; no tuning).
For each system's real-word errors (y_hat != y, y_hat in L):
  PPR_corpus   = P[f(y_hat) > f(y)]
  FPC          = frequency percentile of y_hat among lexicon competitors at the SAME edit distance from y (chance = 0.5)
  PPR_model    = P[log p_bar(y_hat) > log p_bar(y)] using the VLM's own cross-image marginal (needs y in C(x))
  chance_model = same comparison for a random equidistant candidate in C(x)
Usage: python 07_diag.py MODEL -> results/diag/{model}.csv"""
import os, sys, math
import numpy as np, pandas as pd
from rapidfuzz.distance import Levenshtein
from rapidfuzz import process
sys.path.insert(0, os.path.dirname(__file__))
from common import *

key = sys.argv[1] if len(sys.argv) > 1 else 'qwen7b'


def main():
    w = pd.read_csv(os.path.join(DATA, 'words.csv'), keep_default_na=False)
    lex = pd.read_csv(os.path.join(DATA, 'lexicon.tsv'), sep='\t', keep_default_na=False)
    L = lex.word.tolist(); F = lex['count'].values.astype(float); freq = dict(zip(L, F))
    pr = pd.read_parquet(os.path.join(RES, f'rerank/{key}/preds.parquet'))
    S = pd.read_parquet(os.path.join(RES, f'rerank/{key}/scored.parquet'))
    pbar = S.set_index(['wid', 's', 'cand']).lp_bank
    pr = pr[pr.split == 'test']
    rng = np.random.default_rng(0)
    rows = []
    systems = ['Tesseract 5', 'VLM greedy', 'Candidate MAP', 'PoP: cross-image marginal (ours)', 'PoP-adaptive (ours)']
    cache = {}
    for sysn in systems:
        for s in FACTORS:
            d = pr[pr.s == s]
            y = d['gt'].values; yh = d[sysn].fillna('').values
            err = yh != y; rw = err & np.array([p in freq for p in yh])
            fpc, pc, pm, cm = [], [], [], []
            for i in np.where(rw)[0]:
                a, b = y[i], yh[i]
                fy, fb = freq.get(a, 0), freq.get(b, 0)
                pc.append(fb > fy)
                if a not in cache:
                    cache[a] = np.array(process.cdist([a], L, scorer=Levenshtein.distance, workers=8)[0])
                dd = cache[a]; k = Levenshtein.distance(a, b)
                comp = F[(dd == k)]
                if len(comp) > 1:
                    fpc.append(((comp < fb).sum() + 0.5 * ((comp == fb).sum() - 1)) / (len(comp) - 1))
                wid = d.wid.values[i]
                try:
                    lb, la = pbar[(wid, s, b)], pbar[(wid, s, a)]
                    pm.append(lb > la)
                    cs = S[(S.wid == wid) & (S.s == s) & (S.cand != a) & (S.cand != b)]
                    if len(cs):
                        cm.append(rng.choice(cs.lp_bank.values) > la)
                except KeyError:
                    pass
            rows.append(dict(system=sysn, s=s, n=len(y), wer=err.mean(), rw=rw.mean(), rw_share=rw.sum() / max(1, err.sum()),
                             ppr_corpus=np.mean(pc) if pc else np.nan, fpc=np.mean(fpc) if fpc else np.nan,
                             ppr_model=np.mean(pm) if pm else np.nan, chance_model=np.mean(cm) if cm else np.nan, n_rw=int(rw.sum()),
                             n_model=len(pm)))
    out = pd.DataFrame(rows)
    os.makedirs(os.path.join(RES, 'diag'), exist_ok=True)
    out.to_csv(os.path.join(RES, f'diag/{key}.csv'), index=False)
    print(out.round(3).to_string())


if __name__ == '__main__':
    main()
