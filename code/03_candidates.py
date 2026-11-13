"""Step 3: learn the visual-confusion channel on TRAIN pages and build candidate sets for val/test.
Channel: code-point alignment of (truth -> OCR output) for Tesseract and VLM outputs on train-page words at all factors.
P(b|a) = (n(a,b) + alpha) / (n(a) + alpha*V); cost(c -> seed) = sum over non-match ops of -log P.
Candidates C(x): VLM greedy, 8-beam n-best, Tesseract output, and lexicon words within code-point edit distance 2 of
the top seeds, ranked by channel cost (cap 24). Usage: python 03_candidates.py MODEL
Outputs: results/cands/{model}.parquet (wid,s,cands list,source list), results/confusion.json"""
import os, sys, math
from collections import Counter, defaultdict
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *

key = sys.argv[1] if len(sys.argv) > 1 else 'qwen7b'
CAP, PER_SEED, MAXED = 24, 6, 2
ALPHA = 0.1


def load_gen(key):
    d = os.path.join(RES, f'gen/{key}')
    return pd.concat([pd.read_parquet(os.path.join(d, f)) for f in sorted(os.listdir(d))]).drop_duplicates(['wid', 's'])


class Channel:
    def __init__(self, pairs):
        self.n = Counter(); self.nab = Counter(); self.ntot = 0
        for truth, out in pairs:
            for a, b in align_ops(truth, out):
                self.n[a] += 1; self.nab[(a, b)] += 1
            self.n[''] += len(truth) + 1  # insertion opportunities
        self.V = len({b for _, b in self.nab}) + 1

    def logp(self, a, b):
        return math.log((self.nab[(a, b)] + ALPHA) / (self.n[a] + ALPHA * self.V))

    def cost(self, cand, seed):
        return -sum(self.logp(a, b) for a, b in align_ops(cand, seed) if a != b)

    def top(self, k=40):
        return [(a, b, c) for (a, b), c in self.nab.most_common(400) if a != b][:k]


class SymSpell:
    def __init__(self, words, maxed=MAXED):
        self.idx = defaultdict(set); self.maxed = maxed
        for w in words:
            for d in self._deletes(w):
                self.idx[d].add(w)

    def _deletes(self, w):
        out = {w}; fr = {w}
        for _ in range(self.maxed):
            nx = set()
            for x in fr:
                for i in range(len(x)):
                    nx.add(x[:i] + x[i + 1:])
            out |= nx; fr = nx
        return out

    def lookup(self, q):
        if len(q) > 30:
            return []
        c = set()
        for d in self._deletes(q):
            c |= self.idx.get(d, set())
        return [w for w in c if lev(w, q) <= self.maxed]


def main():
    w = pd.read_csv(os.path.join(DATA, 'words.csv'), keep_default_na=False)
    lex = pd.read_csv(os.path.join(DATA, 'lexicon.tsv'), sep='\t', keep_default_na=False)
    freq = dict(zip(lex.word, lex['count']))
    tess = pd.read_csv(os.path.join(DATA, 'tess.csv'), keep_default_na=False)
    gen = load_gen(key)
    gt = dict(zip(w.wid, w['gt'])); split = dict(zip(w.wid, w.split))
    # ---- channel from TRAIN pages only (Tesseract on 3000 train words + VLM greedy on 1000 train words)
    pairs = [(gt[a], o) for a, o in zip(tess.wid, tess.tess) if split[a] == 'train' and o and o != gt[a]]
    pairs += [(gt[a], o) for a, o in zip(gen.wid, gen.greedy) if split[a] == 'train' and o and o != gt[a] and len(o) < 40]
    ch = Channel(pairs)
    save_json(dict(n_pairs=len(pairs), top=[[a, b, c] for a, b, c in ch.top(60)]), os.path.join(RES, f'confusion_{key}.json'))
    print('channel pairs', len(pairs), ch.top(15))
    ss = SymSpell(list(freq))
    tmap = {(a, s): o for a, s, o in zip(tess.wid, tess.s, tess.tess)}
    rows = []
    gen = gen[gen.wid.map(split).isin(['val', 'test'])]
    for r in gen.itertuples():
        seeds = [('greedy', r.greedy)] + [(f'beam{i}', b) for i, b in enumerate(r.beams)] + [('tess', tmap.get((r.wid, r.s), ''))]
        cands, src = [], []
        for sname, c in seeds:
            if c and len(c) <= 30 and c not in cands:
                cands.append(c); src.append(sname)
        nb = []
        for sname, c in [seeds[0], seeds[1], seeds[2], seeds[-1]]:
            if not c:
                continue
            ls = [(ch.cost(x, c), -freq[x], x) for x in ss.lookup(c) if x != c]
            nb += [(co, f, x, sname) for co, f, x in sorted(ls)[:PER_SEED]]
        for co, f, x, sname in sorted(nb):
            if len(cands) >= CAP:
                break
            if x not in cands:
                cands.append(x); src.append('lex:' + sname)
        rows.append(dict(wid=r.wid, s=r.s, cands=cands, src=src))
    out = pd.DataFrame(rows)
    out.to_parquet(os.path.join(RES, f'cands/{key}.parquet') if os.makedirs(os.path.join(RES, 'cands'), exist_ok=True) is None else '')
    out['gt'] = out.wid.map(gt)
    out['recall'] = [g in c for g, c in zip(out['gt'], out.cands)]
    out['split'] = out.wid.map(split)
    print(out.groupby(['split', 's']).recall.mean().unstack().round(3))
    print('mean |C|', out.cands.map(len).mean())


if __name__ == '__main__':
    main()
