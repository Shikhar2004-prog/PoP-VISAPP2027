"""Step 10: PoP = evidence-gated log-linear product of experts over the candidate set.
Experts per candidate c (image x, Tesseract reading t):
  E1 evidence   : log p_VLM(c|x)
  E2 VLM prior  : log p_bar(c) (cross-image marginal over K=8 degradation-matched train-page crops)
  E3 doc prior  : log f(c) (train-page unigram counts, +0.5) and 1[c in L]
  E4 2nd reader : log P_channel(t|c) (visual-confusion channel learned on train pages) and 1[c = t]
Gate: entropy H(x) of the VLM candidate posterior, 3 val-quantile bins, one weight vector per bin.
Weights: conditional (softmax over C(x)) maximum likelihood on VAL words, L2 chosen by page-grouped 5-fold CV on VAL.
TEST labels are used only for final evaluation.
Usage: python 10_pop.py MODEL -> results/pop/{model}/..."""
import os, sys, json
from importlib import import_module
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *
R5 = import_module('05_rerank')
key = sys.argv[1] if len(sys.argv) > 1 else 'qwen7b'
OUT = os.path.join(RES, f'pop/{key}'); os.makedirs(OUT, exist_ok=True)
CORE = ['lp_x', 'lp_bank', 'logf', 'inl', 'chan_t', 'eq_t']
L2S = [1e-4, 1e-3, 1e-2]
torch.set_num_threads(16)


def prepare():
    Ch = import_module('03_candidates').Channel
    S = pd.read_parquet(os.path.join(RES, f'rerank/{key}/scored.parquet'))
    w = pd.read_csv(os.path.join(DATA, 'words.csv'), keep_default_na=False)
    gt = dict(zip(w.wid, w['gt'])); sp = dict(zip(w.wid, w.split)); pg = dict(zip(w.wid, w.page))
    tess = pd.read_csv(os.path.join(DATA, 'tess.csv'), keep_default_na=False); tm = tess.set_index(['wid', 's']).tess
    ch = Ch([(gt[a], o) for a, o in zip(tess.wid, tess.tess) if sp[a] == 'train' and o and o != gt[a]])
    S['tess'] = [tm.get((a, s), '') for a, s in zip(S.wid, S.s)]
    S['chan_t'] = [(-ch.cost(c, t) if t else 0.0) for c, t in zip(S.cand, S.tess)]
    S['eq_t'] = (S.cand == S.tess).astype(float)
    S['inl'] = S.in_lex.astype(float)
    S['hit'] = S.cand == S.wid.map(gt)
    S['page'] = S.wid.map(pg)
    S = S.sort_values(['wid', 's', 'rank']).reset_index(drop=True)
    S['g'] = S.groupby(['wid', 's']).ngroup()
    return S, gt, pg


def gate_bins(S, nb=3):
    if nb == 1:
        return np.zeros(len(S), int), []
    e = np.quantile(S[S.split == 'val'].drop_duplicates(['wid', 's']).ev, np.linspace(0, 1, nb + 1)[1:-1])
    return np.digitize(S.ev.values, e), list(map(float, e))


def design(S, cols, bins, nb):
    X = S[cols].values.astype(np.float32)
    return np.concatenate([X * (bins == k)[:, None] for k in range(nb)], 1) if nb > 1 else X


def fit(X, y, g, mask, l2):
    idx = np.where(mask)[0]
    Xt = torch.tensor(X[idx]); yt = torch.tensor(y[idx].astype(np.float32)); gt_ = torch.tensor(g[idx])
    mu = Xt.mean(0); sd = Xt.std(0) + 1e-6; Xt = (Xt - mu) / sd
    u, inv = torch.unique(gt_, return_inverse=True)
    has = torch.zeros(len(u)).index_add_(0, inv, yt) > 0
    W = torch.zeros(X.shape[1], requires_grad=True)
    opt = torch.optim.LBFGS([W], max_iter=300, line_search_fn='strong_wolfe')

    def clo():
        opt.zero_grad(); s = Xt @ W
        m = torch.full((len(u),), -1e9).scatter_reduce(0, inv, s.detach(), 'amax')
        Z = torch.zeros(len(u)).index_add_(0, inv, torch.exp(s - m[inv]))
        pos = torch.zeros(len(u)).index_add_(0, inv, s * yt)
        loss = -(pos - m - torch.log(Z))[has].mean() + l2 * (W ** 2).sum(); loss.backward(); return loss
    opt.step(clo)
    return W.detach(), mu, sd


def predict(S, X, W, mu, sd):
    sc = (((torch.tensor(X) - mu) / sd) @ W).numpy()
    t = S[['wid', 's', 'cand', 'rank']].assign(sc=sc).sort_values(['wid', 's', 'sc', 'rank'], ascending=[True, True, False, True])
    return t.drop_duplicates(['wid', 's']).set_index(['wid', 's']).cand


def cv_l2(S, X, mask, seed=0):
    pages = S.page.values; up = np.unique(pages[mask]); rng = np.random.default_rng(seed); rng.shuffle(up)
    folds = np.array_split(up, 5); y = S.hit.values; g = S.g.values; best = None
    for l2 in L2S:
        a = []
        for f in folds:
            te = mask & np.isin(pages, f); tr = mask & ~np.isin(pages, f)
            p = predict(S[te], X[te], *fit(X, y, g, tr, l2))
            a.append(np.mean([p[i] == GT[i[0]] for i in p.index]))
        if best is None or np.mean(a) > best[0]:
            best = (float(np.mean(a)), l2)
    return best


def run(S, cols, nb=3, mask_train=None, l2=None, cand_mask=None):
    """Fit on VAL (or mask_train), return predictions for all (wid,s) + info."""
    SS = S if cand_mask is None else S[cand_mask]
    bins, edges = gate_bins(SS, nb)
    X = design(SS, cols, bins, nb)
    V = (SS.split == 'val').values if mask_train is None else mask_train[SS.index]
    if l2 is None:
        cvacc, l2 = cv_l2(SS, X, V)
    W, mu, sd = fit(X, SS.hit.values, SS.g.values, V, l2)
    return predict(SS, X, W, mu, sd), dict(l2=l2, edges=edges, W=W.tolist(), W_raw=(W / sd).tolist(), cols=cols, nb=nb)


GT = {}


def main():
    global GT
    S, gt, pg = prepare(); GT = gt
    keys = S[['wid', 's', 'split']].drop_duplicates().set_index(['wid', 's'])
    tk = keys[keys.split == 'test'].index
    preds, info = {}, {}
    preds['PoP (ours)'], info['PoP (ours)'] = run(S, CORE, 3)
    variants = {
        'PoP w/o gate': (CORE, 1, None),
        'PoP w/o VLM prior (E2)': ([c for c in CORE if c != 'lp_bank'], 3, None),
        'PoP w/o doc prior (E3)': ([c for c in CORE if c not in ('logf', 'inl')], 3, None),
        'PoP w/o 2nd reader (E4)': ([c for c in CORE if c not in ('chan_t', 'eq_t')], 3, None),
        'PoP w/o image evidence (E1) = learned text-only': ([c for c in CORE if c != 'lp_x'], 3, None),
        'PoP VLM-only (no Tesseract anywhere)': ([c for c in CORE if c not in ('chan_t', 'eq_t')], 3, ~S.src.astype(str).str.contains('tess').values),
        'PoP + all VLM nulls': (CORE + ['lp_shuf', 'lp_noise', 'lp_noimg', 'lp_icd', 'lp_blank'], 3, None),
        'PoP, 2 bins': (CORE, 2, None), 'PoP, 5 bins': (CORE, 5, None),
        'Prior swap (E1+E2+E3, no gate)': (['lp_x', 'lp_bank', 'logf', 'inl'], 1, None),
        'Fusion (E1+E3, no gate)': (['lp_x', 'logf', 'inl'], 1, None),
    }
    for name, (cols, nb, cm) in variants.items():
        preds[name], info[name] = run(S, cols, nb, cand_mask=cm); print(name, flush=True)
    # transfer to unseen degradation: fit on VAL factors {1,2,3} only
    mtr = pd.Series(((S.split == 'val') & S.s.isin([1, 2, 3])).values, index=S.index)
    preds['PoP fit on s<=3 only'], info['PoP fit on s<=3 only'] = run(S, CORE, 3, mask_train=mtr)
    # simple Tesseract/VLM combination rule (no learning): VLM greedy if in lexicon else Tesseract if in lexicon else greedy
    G = S[S['rank'] == 0].set_index(['wid', 's'])
    lexs = set(pd.read_csv(os.path.join(DATA, 'lexicon.tsv'), sep='\t', keep_default_na=False).word)
    preds['Rule: VLM if word, else Tesseract'] = pd.Series({k: (r.cand if r.cand in lexs else (r.tess if r.tess in lexs else r.cand)) for k, r in G.iterrows()})
    # reference systems from step 5 (val-tuned)
    P5 = pd.read_parquet(os.path.join(RES, f'rerank/{key}/preds.parquet')).set_index(['wid', 's'])
    for c in ['Tesseract 5', 'VLM greedy', 'VLM beam top-1', 'Candidate MAP', 'Noisy channel (text-only)', 'Shallow fusion (+unigram)',
              'VCD (noise image)', 'M3ID-style (no image)', 'ICD (one unrelated image)', 'PoP: cross-image marginal (ours)']:
        preds[{'PoP: cross-image marginal (ours)': 'Cross-image PMI (bank, λ on val)'}.get(c, c)] = P5[c]
    lex = pd.read_csv(os.path.join(DATA, 'lexicon.tsv'), sep='\t', keep_default_na=False); freq = dict(zip(lex.word, lex['count']))
    rec = S.groupby(['wid', 's']).hit.any()
    rows, tests = [], []
    for s in ['all'] + FACTORS:
        kk = [i for i in tk if s == 'all' or i[1] == s]
        g = np.array([gt[i[0]] for i in kk], object); pgs = np.array([pg[i[0]] for i in kk])
        for name, p in preds.items():
            pr = np.array([p.get(i, '') if isinstance(p.get(i, ''), str) else '' for i in kk], object)
            m = R5.metrics(pr, g, freq); m.update(method=name, s=s, recall=float(rec.reindex(kk).mean()))
            if s in ('all', 4):
                ci = R5.boot_ci(pr, g, pgs, freq); m.update({f'{a}_lo': ci[a][0] for a in ci}); m.update({f'{a}_hi': ci[a][1] for a in ci})
            rows.append(m)
        P = {n: np.array([p.get(i, '') for i in kk], object) for n, p in preds.items()}
        for ref in ['VLM greedy', 'Candidate MAP', 'Shallow fusion (+unigram)', 'Rule: VLM if word, else Tesseract', 'Tesseract 5',
                    'PoP w/o VLM prior (E2)', 'PoP w/o gate', 'PoP w/o 2nd reader (E4)']:
            d, lo, hi, pv = R5.paired_boot(P['PoP (ours)'], P[ref], g, pgs)
            tests.append(dict(s=s, ref=ref, d_wer=d, lo=lo, hi=hi, p=pv))
    M = pd.DataFrame(rows); M.to_csv(os.path.join(OUT, 'metrics.csv'), index=False)
    pd.DataFrame(tests).to_csv(os.path.join(OUT, 'paired.csv'), index=False)
    save_json(info, os.path.join(OUT, 'info.json'))
    pr = pd.DataFrame({n: p.reindex(keys.index) for n, p in preds.items()}); pr['split'] = keys.split
    pr = pr.reset_index(); pr['gt'] = pr.wid.map(gt); pr.to_parquet(os.path.join(OUT, 'preds.parquet'))
    print(M[M.s == 'all'][['method', 'wer', 'cer', 'rw', 'nw', 'recall']].round(4).to_string())
    # data efficiency: fit on n val words (all their factors), 10 draws each, fixed l2 from the full fit
    l2 = info['PoP (ours)']['l2']; vw = S[S.split == 'val'].wid.unique(); out = []
    bins, _ = gate_bins(S, 3); X = design(S, CORE, bins, 3); Tm = (S.split == 'test').values
    for n in [10, 25, 50, 100, 200, 400, 600]:
        for r in range(10 if n < 600 else 1):
            sel = np.random.default_rng(r).choice(vw, n, replace=False)
            mtr = ((S.split == 'val') & S.wid.isin(sel)).values
            p = predict(S[Tm], X[Tm], *fit(X, S.hit.values, S.g.values, mtr, l2))
            out.append(dict(n=n, rep=r, wer=1 - np.mean([p[i] == gt[i[0]] for i in tk])))
    pd.DataFrame(out).to_csv(os.path.join(OUT, 'data_eff.csv'), index=False)
    print(pd.DataFrame(out).groupby('n').wer.agg(['mean', 'std']))


if __name__ == '__main__':
    main()
