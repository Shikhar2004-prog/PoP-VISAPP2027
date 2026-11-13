"""Step 5: reranking methods, val-only tuning, test evaluation, page-clustered bootstrap CIs.
Usage: python 05_rerank.py MODEL     -> results/rerank/{model}/{main.csv, per_factor.csv, lambda_curve.csv, preds.parquet, summary.json}
Every hyper-parameter (lambda, mu, evidence bins) is chosen on VAL only; TEST labels are read only in evaluate()."""
import os, sys, math, json
from importlib import import_module
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *

key = sys.argv[1] if len(sys.argv) > 1 else 'qwen7b'
OUT = os.path.join(RES, f'rerank/{key}'); os.makedirs(OUT, exist_ok=True)
LAMS = np.round(np.arange(0, 1.501, 0.05), 3)
NB = 3  # evidence bins for the adaptive weight
BOOT = 1000


def load():
    w = pd.read_csv(os.path.join(DATA, 'words.csv'), keep_default_na=False)
    lex = pd.read_csv(os.path.join(DATA, 'lexicon.tsv'), sep='\t', keep_default_na=False)
    freq = dict(zip(lex.word, lex['count']))
    tess = pd.read_csv(os.path.join(DATA, 'tess.csv'), keep_default_na=False)
    d = os.path.join(RES, f'scores/{key}')
    S = pd.concat([pd.read_parquet(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.startswith('img_')])
    F = pd.read_parquet(os.path.join(d, 'fixed.parquet'))
    for c in ['blank', 'noise', 'noimg']:
        S = S.merge(F[F.cond == c][['cand', 'lp']].rename(columns={'lp': 'lp_' + c}), on='cand', how='left')
    B = F[F.cond.str.startswith('bank')].pivot_table(index=['s', 'cand'], columns='cond', values='lp').reset_index()
    bc = [c for c in B.columns if str(c).startswith('bank')]
    B['lp_bank'] = np.log(np.exp(B[bc].values - B[bc].values.max(1, keepdims=True)).mean(1)) + B[bc].values.max(1)
    B['lp_icd'] = B['bank0']
    S = S.merge(B[['s', 'cand', 'lp_bank', 'lp_icd']], on=['s', 'cand'], how='left')
    S['logf'] = S.cand.map(lambda c: math.log(freq.get(c, 0) + 0.5))
    S['in_lex'] = S.cand.map(lambda c: c in freq)
    sp = dict(zip(w.wid, w.split)); S['split'] = S.wid.map(sp)
    G = pd.concat([pd.read_parquet(os.path.join(RES, f'gen/{key}', f)) for f in os.listdir(os.path.join(RES, f'gen/{key}'))])
    return w, freq, tess, S, G.drop_duplicates(['wid', 's'])


def group_argmax(S, score):
    """Return Series indexed by (wid,s) of the candidate maximising `score` (ties -> lower rank)."""
    t = S[['wid', 's', 'cand', 'rank']].copy(); t['sc'] = score
    t = t.sort_values(['wid', 's', 'sc', 'rank'], ascending=[True, True, False, True])
    return t.drop_duplicates(['wid', 's']).set_index(['wid', 's']).cand


def evidence(S):
    """Label-free per-image evidence statistic: entropy of the candidate posterior under x (softmax of lp_x over C)."""
    t = S[['wid', 's', 'lp_x']].copy()
    t['p'] = np.exp(t.lp_x - t.groupby(['wid', 's']).lp_x.transform('max'))
    t['p'] = t.p / t.groupby(['wid', 's']).p.transform('sum')
    t['h'] = -(t.p * np.log(t.p + 1e-12))
    return t.groupby(['wid', 's']).h.sum()


def metrics(pred, gt, freq, page=None):
    """pred, gt: aligned arrays of strings."""
    pred = np.asarray(pred, object); gt = np.asarray(gt, object)
    err = pred != gt
    inl = np.array([p in freq for p in pred])
    rw = err & inl; nw = err & ~inl
    fy = np.array([freq.get(g, 0) for g in gt]); fp = np.array([freq.get(p, 0) for p in pred])
    pull = rw & (fp > fy)
    return dict(n=len(gt), wer=err.mean(), cer=np.mean([cer(p, g) for p, g in zip(pred, gt)]),
                rw=rw.mean(), nw=nw.mean(), rw_share=rw.sum() / max(1, err.sum()),
                ppr=pull.sum() / max(1, rw.sum()),
                lfr=float(np.median(np.log(fp[rw] + .5) - np.log(fy[rw] + .5))) if rw.sum() else float('nan'))


def boot_ci(pred, gt, page, freq, keys=('wer', 'cer', 'rw', 'nw'), B=BOOT, seed=0):
    rng = np.random.default_rng(seed)
    pages = np.unique(page); idx = {p: np.where(page == p)[0] for p in pages}
    acc = {k: [] for k in keys}
    for _ in range(B):
        ii = np.concatenate([idx[p] for p in rng.choice(pages, len(pages))])
        m = metrics(pred[ii], gt[ii], freq)
        for k in keys:
            acc[k].append(m[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in acc.items()}


def paired_boot(pa, pb, gt, page, B=BOOT, seed=1):
    """Page-clustered paired bootstrap of WER(a) - WER(b); returns (delta, lo, hi, p_two_sided)."""
    rng = np.random.default_rng(seed); ea = (pa != gt).astype(float); eb = (pb != gt).astype(float)
    pages = np.unique(page); idx = {p: np.where(page == p)[0] for p in pages}; ds = []
    for _ in range(B):
        ii = np.concatenate([idx[p] for p in rng.choice(pages, len(pages))])
        ds.append(ea[ii].mean() - eb[ii].mean())
    ds = np.array(ds); d = ea.mean() - eb.mean()
    p = 2 * min((ds >= 0).mean(), (ds <= 0).mean())
    return float(d), float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5)), float(max(p, 1 / B))


def main():
    w, freq, tess, S, G = load()
    gt = dict(zip(w.wid, w['gt'])); page = dict(zip(w.wid, w.page))
    keys = S[['wid', 's', 'split']].drop_duplicates().set_index(['wid', 's'])
    tmap = tess.set_index(['wid', 's']).tess
    Gi = G.set_index(['wid', 's'])
    Chan = import_module('03_candidates').Channel
    trp = [(gt[a], o) for a, o in zip(tess.wid, tess.tess) if w.set_index('wid').split[a] == 'train' and o and o != gt[a]]
    ch = Chan(trp)
    # text-only noisy channel: argmax_{c in C, c in L} log f(c) - cost(c -> greedy)
    S['greedy'] = [Gi.greedy.get((a, s), '') for a, s in zip(S.wid, S.s)]
    S['chan'] = [-ch.cost(c, g) if c != g else 0.0 for c, g in zip(S.cand, S.greedy)]
    S['ev'] = [evidence(S).get(k) for k in zip(S.wid, S.s)] if False else S.set_index(['wid', 's']).index.map(evidence(S)).values
    V = S.split == 'val'

    def acc_on(mask, pred):
        k = keys[keys.split == ('val' if mask is V else 'test')].index
        p = pred.reindex(k)
        return np.mean([p[i] == gt[i[0]] for i in k])

    fixed = {
        'Tesseract 5': pd.Series({k: tmap.get(k, '') for k in keys.index}),
        'VLM greedy': Gi.greedy.reindex(keys.index),
        'VLM beam top-1': Gi.beams.reindex(keys.index).map(lambda b: b[0]),
        'Candidate MAP': group_argmax(S, S.lp_x),
        'Candidate MAP (len-norm)': group_argmax(S, S.lp_x / S.ntok),
        'Lexicon snap (text-only)': group_argmax(S, np.where(S.in_lex, S.chan * 100 + S.logf, -1e9) + (S.cand == S.greedy) * (~S.in_lex.any()) ),
        'Noisy channel (text-only)': group_argmax(S, np.where(S.in_lex | (S.cand == S.greedy), S.chan + S.logf, -1e9)),
    }
    # tunable families: score = lp_x - lam * null   (lam<0 means prior ADDED, i.e. shallow fusion)
    fam = {
        'Shallow fusion (+unigram)': ('logf', -LAMS[LAMS <= 1.0]),
        'Unigram PMI (-unigram)': ('logf', LAMS),
        'VCD (noise image)': ('lp_noise', LAMS),
        'M3ID-style (no image)': ('lp_noimg', LAMS),
        'Blank-image PMI': ('lp_blank', LAMS),
        'Shuffled-x PMI': ('lp_shuf', LAMS),
        'ICD (one unrelated image)': ('lp_icd', LAMS),
        'PoP: cross-image marginal (ours)': ('lp_bank', LAMS),
    }
    curve, chosen, preds = [], {}, dict(fixed)
    for name, (col, lams) in fam.items():
        best = None
        for lam in lams:
            p = group_argmax(S[V], (S.lp_x - lam * S[col])[V])
            a = acc_on(V, p)
            curve.append(dict(method=name, lam=float(lam), val_acc=a))
            if best is None or a > best[0] + 1e-12:
                best = (a, lam)
        chosen[name] = float(best[1])
        preds[name] = group_argmax(S, S.lp_x - best[1] * S[col])
    # ---- evidence-adaptive PoP: lambda per entropy bin (bin edges = val quantiles), each bin tuned on val
    ev_val = S[V].drop_duplicates(['wid', 's']).ev
    edges = list(np.quantile(ev_val, np.linspace(0, 1, NB + 1)[1:-1]))
    S['bin'] = np.digitize(S.ev, edges)
    lam_bin = {}
    for b in range(NB):
        mb = V & (S.bin == b); best = None
        kb = S[mb][['wid', 's']].drop_duplicates()
        for lam in LAMS:
            p = group_argmax(S[mb], (S.lp_x - lam * S.lp_bank)[mb])
            a = np.mean([p[(x, y)] == gt[x] for x, y in zip(kb.wid, kb.s)])
            curve.append(dict(method=f'PoP-adaptive bin{b}', lam=float(lam), val_acc=a))
            if best is None or a > best[0] + 1e-12:
                best = (a, lam)
        lam_bin[b] = float(best[1])
    preds['PoP-adaptive (ours)'] = group_argmax(S, S.lp_x - S.bin.map(lam_bin) * S.lp_bank)
    chosen['PoP-adaptive (ours)'] = dict(edges=[float(e) for e in edges], lam=lam_bin)
    # oracle
    rec = S.assign(hit=S.cand == S.wid.map(gt)).groupby(['wid', 's']).hit.any()
    # ---- evaluate
    rows, prow = [], []
    for split in ['val', 'test']:
        k = keys[keys.split == split].index
        for s in FACTORS + ['all']:
            kk = [i for i in k if s == 'all' or i[1] == s]
            g = np.array([gt[i[0]] for i in kk], object); pg = np.array([page[i[0]] for i in kk])
            for name, p in preds.items():
                pr = np.array([p.get(i, '') if isinstance(p.get(i, ''), str) else '' for i in kk], object)
                m = metrics(pr, g, freq); m.update(method=name, split=split, s=s, recall=float(rec.reindex(kk).mean()))
                if split == 'test' and s in ('all', 4):
                    ci = boot_ci(pr, g, pg, freq)
                    m.update({f'{a}_lo': ci[a][0] for a in ci}); m.update({f'{a}_hi': ci[a][1] for a in ci})
                rows.append(m)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(OUT, 'metrics.csv'), index=False)
    pd.DataFrame(curve).to_csv(os.path.join(OUT, 'lambda_curve.csv'), index=False)
    # paired tests vs greedy and vs best baseline (by val WER) on test, all factors and s=4
    k = keys[keys.split == 'test'].index
    tests = []
    for s in ['all'] + FACTORS:
        kk = [i for i in k if s == 'all' or i[1] == s]
        g = np.array([gt[i[0]] for i in kk], object); pg = np.array([page[i[0]] for i in kk])
        P = {n: np.array([p.get(i, '') for i in kk], object) for n, p in preds.items()}
        for ours in ['PoP: cross-image marginal (ours)', 'PoP-adaptive (ours)']:
            for ref in ['VLM greedy', 'Candidate MAP', 'VCD (noise image)', 'ICD (one unrelated image)', 'M3ID-style (no image)', 'Noisy channel (text-only)']:
                d, lo, hi, pv = paired_boot(P[ours], P[ref], g, pg)
                tests.append(dict(s=s, ours=ours, ref=ref, d_wer=d, lo=lo, hi=hi, p=pv))
    pd.DataFrame(tests).to_csv(os.path.join(OUT, 'paired.csv'), index=False)
    pr = pd.DataFrame({n: p.reindex(keys.index) for n, p in preds.items()}); pr['split'] = keys.split
    pr = pr.reset_index(); pr['gt'] = pr.wid.map(gt)
    pr.to_parquet(os.path.join(OUT, 'preds.parquet'))
    save_json(dict(chosen=chosen, edges=edges), os.path.join(OUT, 'chosen.json'))
    S.drop(columns=['greedy']).to_parquet(os.path.join(OUT, 'scored.parquet'))
    t = R[(R.split == 'test') & (R.s == 'all')][['method', 'wer', 'cer', 'rw', 'nw', 'ppr', 'recall']]
    print(t.round(4).to_string()); print(json.dumps(chosen, default=str))


if __name__ == '__main__':
    main()
