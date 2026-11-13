"""Step 14: empirical check of Proposition 2 (when prior subtraction can help).
For every word image whose truth y is in C(x), take the strongest competitor z = argmax_{c != y} E1.
  D0 = E1(y) - E1(z)  (MAP correct iff D0 > 0);  dP = E2(y) - E2(z)  (truth more probable under the VLM prior iff dP > 0)
Subtraction (E1 - lambda E2, lambda > 0) can only FIX an error with dP < 0 and can only BREAK a correct reading with dP > 0.
Usage: python 14_theory.py MODEL -> results/theory/{model}.csv (per split x factor fractions)"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *

key = sys.argv[1] if len(sys.argv) > 1 else 'qwen7b'


def main():
    S = pd.read_parquet(os.path.join(RES, f'rerank/{key}/scored.parquet'))
    w = pd.read_csv(os.path.join(DATA, 'words.csv'), keep_default_na=False); gt = dict(zip(w.wid, w['gt']))
    S['y'] = S.wid.map(gt); out = []
    for (a, s, sp), d in S.groupby(['wid', 's', 'split']):
        t = d[d.cand == d.y]; o = d[d.cand != d.y]
        if len(t) == 0 or len(o) == 0:
            continue
        t = t.iloc[0]; z = o.loc[o.lp_x.idxmax()]
        D0 = t.lp_x - z.lp_x; dP = t.lp_bank - z.lp_bank
        lam_star = D0 / dP if (D0 < 0 and dP < 0) else np.nan  # smallest lambda that flips this error (pairwise)
        out.append(dict(split=sp, s=s, correct=D0 > 0, truth_more_prior=dP > 0, lam_star=lam_star))
    R = pd.DataFrame(out)
    rows = []
    for sp in ['val', 'test']:
        for s in ['all'] + FACTORS:
            d = R[(R.split == sp) & ((R.s == s) if s != 'all' else True)]
            rows.append(dict(split=sp, s=s, n=len(d), at_risk=(d.correct & d.truth_more_prior).mean(),
                             fixable=(~d.correct & ~d.truth_more_prior).mean(), unfixable=(~d.correct & d.truth_more_prior).mean(),
                             safe=(d.correct & ~d.truth_more_prior).mean(), med_lam_star=d.lam_star.median()))
    T = pd.DataFrame(rows); os.makedirs(os.path.join(RES, 'theory'), exist_ok=True)
    T.to_csv(os.path.join(RES, f'theory/{key}.csv'), index=False); print(T.round(3).to_string())


if __name__ == '__main__':
    main()
