"""Step 12: extra PoP ablations (test WER + candidate recall; weights always fit on VAL).
  candidate sources: n-best only / n-best + Tesseract / + lexicon edits (full)
  channel: learned visual-confusion cost vs uniform Levenshtein for the 2nd-reader expert
Usage: python 12_pop_extra.py MODEL -> results/pop/{model}/extra.csv"""
import os, sys
from importlib import import_module
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
P = import_module('10_pop')
key = sys.argv[1] if len(sys.argv) > 1 else 'qwen7b'
P.key = key


def main():
    S, gt, pg = P.prepare(); P.GT = gt
    S['lev_t'] = [(-lev(c, t) if t else 0.0) for c, t in zip(S.cand, S.tess)]
    src = S.src.astype(str)
    rows = []

    def ev(name, cols, cm=None):
        pr, info = P.run(S, cols, 3, cand_mask=cm)
        SS = S if cm is None else S[cm]
        T = SS[SS.split == 'test']
        rec = T.groupby(['wid', 's']).hit.any()
        k = rec.index
        wer = 1 - np.mean([pr.get(i, '') == gt[i[0]] for i in k])
        wer4 = 1 - np.mean([pr.get(i, '') == gt[i[0]] for i in k if i[1] == 4])
        rows.append(dict(variant=name, test_wer=wer, test_wer_s4=wer4, recall=rec.mean(),
                         recall_s4=rec[[i for i in k if i[1] == 4]].mean(), mean_C=T.groupby(['wid', 's']).size().mean()))
        print(rows[-1], flush=True)
    ev('candidates: n-best only', P.CORE, src.str.match(r'^(greedy|beam)').values)
    ev('candidates: n-best + Tesseract', P.CORE, src.str.match(r'^(greedy|beam|tess)').values)
    ev('candidates: full (+ lexicon edits)', P.CORE)
    ev('2nd reader: uniform Levenshtein cost', ['lp_x', 'lp_bank', 'logf', 'inl', 'lev_t', 'eq_t'])
    ev('2nd reader: learned channel (PoP)', P.CORE)
    pd.DataFrame(rows).to_csv(os.path.join(RES, f'pop/{key}/extra.csv'), index=False)


if __name__ == '__main__':
    main()
