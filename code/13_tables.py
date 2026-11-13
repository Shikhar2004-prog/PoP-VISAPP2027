"""Step 13: LaTeX tables + numbers.tex macros, straight from results/. Usage: python 13_tables.py"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *

PAP = os.path.join(ROOT, 'paper'); TAB = os.path.join(PAP, 'tables'); os.makedirs(TAB, exist_ok=True)
MODELS = [('qwen7b', 'Qwen2.5-VL-7B'), ('qwen3b', 'Qwen2.5-VL-3B'), ('qwen2b', 'Qwen2-VL-2B')]
pct = lambda v, d=1: f'{100 * v:.{d}f}'
NUM = {}


def num(k, v):
    NUM[k] = v


def M(key):
    return pd.read_csv(os.path.join(RES, f'pop/{key}/metrics.csv'))


def main_table():
    m = M('qwen7b'); a = m[m.s == 'all'].set_index('method'); f4 = m[m.s == '4'].set_index('method')
    rows = [
        ('\\multicolumn{7}{l}{\\textit{Single readers}}', None),
        ('Tesseract 5 (hin)', 'Tesseract 5'), ('VLM greedy', 'VLM greedy'), ('VLM beam top-1', 'VLM beam top-1'),
        ('\\multicolumn{7}{l}{\\textit{Rescoring the candidate set $\\mathcal{C}(x)$}}', None),
        ('Candidate MAP ($\\lambda{=}0$)', 'Candidate MAP'),
        ('\\quad $-\\lambda\\cdot$ noise image (VCD)$^\\dagger$', 'VCD (noise image)'),
        ('\\quad $-\\lambda\\cdot$ no image (M3ID)$^\\dagger$', 'M3ID-style (no image)'),
        ('\\quad $-\\lambda\\cdot$ one image (ICD)$^\\dagger$', 'ICD (one unrelated image)'),
        ('\\quad $-\\lambda\\cdot$ bank marginal (E2)$^\\dagger$', 'Cross-image PMI (bank, λ on val)'),
        ('Noisy channel, text only', 'Noisy channel (text-only)'),
        ('Rule: VLM if word, else Tess.', 'Rule: VLM if word, else Tesseract'),
        ('Shallow fusion (E1+E3)', 'Shallow fusion (+unigram)'),
        ('Prior swap (E1+E2+E3)', 'Prior swap (E1+E2+E3, no gate)'),
        ('\\ours{}, VLM only (no Tesseract)', 'PoP VLM-only (no Tesseract anywhere)'),
        ('\\textbf{\\ours{} (E1--E4, gated)}', 'PoP (ours)'),
    ]
    best = a.wer.idxmin()
    L = ['\\begin{tabular}{@{}lcccccc@{}}', '\\toprule',
         'Method & WER & 95\\% CI & CER & RW & NW & $\\times4$\\\\', '\\midrule']
    for lab, k in rows:
        if k is None:
            L.append(lab + '\\\\'); continue
        r = a.loc[k]; w = pct(r.wer); w4 = pct(f4.loc[k].wer)
        if k == best:
            w = f'\\textbf{{{w}}}'; w4 = f'\\textbf{{{w4}}}'
        L.append(f'{lab} & {w} & [{pct(r.wer_lo)}, {pct(r.wer_hi)}] & {pct(r.cer)} & {pct(r.rw)} & {pct(r.nw)} & {w4}\\\\')
        if k in ('VLM beam top-1', 'Prior swap (E1+E2+E3, no gate)'):
            L.append('\\midrule')
    L += ['\\bottomrule', '\\end{tabular}']
    open(os.path.join(TAB, 'main.tex'), 'w').write('\n'.join(L))
    g, p, mp, fu, tes = (a.loc[x] for x in ['VLM greedy', 'PoP (ours)', 'Candidate MAP', 'Shallow fusion (+unigram)', 'Tesseract 5'])
    num('WERgreedy', pct(g.wer)); num('WERpop', pct(p.wer)); num('WERmap', pct(mp.wer)); num('WERfusion', pct(fu.wer)); num('WERtess', pct(tes.wer))
    num('DeltaGreedy', pct(g.wer - p.wer)); num('RelGreedy', f'{100 * (g.wer - p.wer) / g.wer:.0f}')
    num('WERgreedyFour', pct(f4.loc['VLM greedy'].wer)); num('WERpopFour', pct(f4.loc['PoP (ours)'].wer))
    num('RelFour', f"{100 * (f4.loc['VLM greedy'].wer - f4.loc['PoP (ours)'].wer) / f4.loc['VLM greedy'].wer:.0f}")
    num('RWgreedy', pct(g.rw)); num('RWpop', pct(p.rw)); num('NWgreedy', pct(g.nw)); num('NWpop', pct(p.nw))
    num('WERpopVLMonly', pct(a.loc['PoP VLM-only (no Tesseract anywhere)'].wer))
    num('WERrule', pct(a.loc['Rule: VLM if word, else Tesseract'].wer)); num('WERswap', pct(a.loc['Prior swap (E1+E2+E3, no gate)'].wer))
    num('Recall', pct(a.loc['PoP (ours)'].recall)); num('RecallFour', pct(f4.loc['PoP (ours)'].recall))
    num('WERtextonly', pct(a.loc['PoP w/o image evidence (E1) = learned text-only'].wer))
    # per factor recall
    for s in FACTORS:
        num(f'Recall{"ABCDEFG"[s]}', pct(m[(m.s == str(s)) & (m.method == 'PoP (ours)')].recall.iloc[0]))


def factor_table():
    m = M('qwen7b'); m = m[m.s != 'all']
    show = [('Tesseract 5', 'Tesseract 5'), ('VLM greedy', 'VLM greedy'), ('Candidate MAP', 'Candidate MAP'),
            ('Shallow fusion', 'Shallow fusion (+unigram)'), ('\\ours{} (VLM only)', 'PoP VLM-only (no Tesseract anywhere)'),
            ('\\textbf{\\ours{}}', 'PoP (ours)')]
    L = ['\\begin{tabular}{@{}lccccc@{}}', '\\toprule', 'WER (\\%) at factor $s$ & $\\times1$ & $\\times2$ & $\\times3$ & $\\times4$ & $\\times6$\\\\', '\\midrule']
    best = {s: m[m.s == str(s)].set_index('method').loc[[k for _, k in show]].wer.idxmin() for s in FACTORS}
    for lab, k in show:
        cells = []
        for s in FACTORS:
            v = pct(m[(m.s == str(s)) & (m.method == k)].wer.iloc[0]); cells.append(f'\\textbf{{{v}}}' if best[s] == k else v)
        L.append(lab + ' & ' + ' & '.join(cells) + '\\\\')
    rec = [pct(m[(m.s == str(s)) & (m.method == 'PoP (ours)')].recall.iloc[0]) for s in FACTORS]
    L += ['\\midrule', 'Oracle (truth $\\in\\mathcal{C}$) & ' + ' & '.join(f'{100 - float(r):.1f}' for r in rec) + '\\\\']
    L += ['\\bottomrule', '\\end{tabular}']
    open(os.path.join(TAB, 'factor.tex'), 'w').write('\n'.join(L))


def ablation_table():
    m = M('qwen7b'); a = m[m.s == 'all'].set_index('method'); f4 = m[m.s == '4'].set_index('method')
    pr = pd.read_csv(os.path.join(RES, 'pop/qwen7b/paired.csv')); pr = pr[pr.s == 'all'].set_index('ref')
    ex = pd.read_csv(os.path.join(RES, 'pop/qwen7b/extra.csv')).set_index('variant')
    base = a.loc['PoP (ours)'].wer; b4 = f4.loc['PoP (ours)'].wer
    d = lambda v, b: f'{100 * (v - b):+.1f}'
    rows = [('\\textbf{\\ours{} (full)}', base, b4, '--')]
    for lab, k in [('$-$ image evidence (E1)', 'PoP w/o image evidence (E1) = learned text-only'), ('$-$ VLM prior (E2)', 'PoP w/o VLM prior (E2)'),
                   ('$-$ document prior (E3)', 'PoP w/o doc prior (E3)'), ('$-$ second reader (E4)', 'PoP w/o 2nd reader (E4)'),
                   ('$-$ evidence gate (1 bin)', 'PoP w/o gate'), ('gate with 2 bins', 'PoP, 2 bins'), ('gate with 5 bins', 'PoP, 5 bins'),
                   ('$+$ all other VLM nulls', 'PoP + all VLM nulls'), ('weights fit on $s\\le3$ only', 'PoP fit on s<=3 only')]:
        p = pr.loc[k].p if k in pr.index else None
        rows.append((lab, a.loc[k].wer, f4.loc[k].wer, '' if p is None else (f'{p:.3f}' if p >= 0.001 else '$<$0.001')))
    for lab, k in [('cands.: n-best', 'candidates: n-best only'), ('cands.: n-best+Tess.', 'candidates: n-best + Tesseract'),
                   ('E4 with uniform edit cost', '2nd reader: uniform Levenshtein cost')]:
        rows.append((lab + f' (rec. {pct(ex.loc[k].recall)})' if 'cands' in lab else lab, ex.loc[k].test_wer, ex.loc[k].test_wer_s4, ''))
    L = ['\\begin{tabular}{@{}lcccc@{}}', '\\toprule', 'Variant & WER & $\\Delta$ & $\\Delta_{\\times4}$ & $p$\\\\', '\\midrule']
    for i, (lab, v, v4, p) in enumerate(rows):
        L.append(f'{lab} & {pct(v)} & {"--" if i == 0 else d(v, base)} & {"--" if i == 0 else d(v4, b4)} & {p}\\\\')
        if i in (0, 4, 8):
            L.append('\\midrule')
    L += ['\\bottomrule', '\\end{tabular}']
    open(os.path.join(TAB, 'ablation.tex'), 'w').write('\n'.join(L))
    num('PdropPrior', f"{pr.loc['PoP w/o VLM prior (E2)'].p:.3f}"); num('PdropGate', f"{pr.loc['PoP w/o gate'].p:.2f}")
    num('DdropReader', pct(a.loc['PoP w/o 2nd reader (E4)'].wer - base)); num('DdropDoc', pct(a.loc['PoP w/o doc prior (E3)'].wer - base))
    num('DdropPrior', f"{100 * (a.loc['PoP w/o VLM prior (E2)'].wer - base):.2f}")
    num('WERtransfer', pct(a.loc['PoP fit on s<=3 only'].wer))
    de = pd.read_csv(os.path.join(RES, 'pop/qwen7b/data_eff.csv')).groupby('n').wer.mean()
    num('WERdeTwentyfive', pct(de[25])); num('WERdeHundred', pct(de[100])); num('WERdeTen', pct(de[10]))


def model_table():
    L = ['\\begin{tabular}{@{}lcccccc@{}}', '\\toprule', ' & \\multicolumn{3}{c}{WER, all factors} & \\multicolumn{3}{c}{WER at $\\times4$}\\\\',
         '\\cmidrule(lr){2-4}\\cmidrule(l){5-7}', 'Reader & greedy & fusion & \\ours{} & greedy & fusion & \\ours{}\\\\', '\\midrule']
    for k, n in MODELS:
        if not os.path.exists(os.path.join(RES, f'pop/{k}/metrics.csv')):
            continue
        m = M(k); g = lambda meth, s: pct(m[(m.s == s) & (m.method == meth)].wer.iloc[0])
        L.append(f'{n} & {g("VLM greedy", "all")} & {g("Shallow fusion (+unigram)", "all")} & \\textbf{{{g("PoP (ours)", "all")}}} & '
                 f'{g("VLM greedy", "4")} & {g("Shallow fusion (+unigram)", "4")} & \\textbf{{{g("PoP (ours)", "4")}}}\\\\')
        p = pd.read_csv(os.path.join(RES, f'pop/{k}/paired.csv'))
        num('P' + {'qwen7b': 'Seven', 'qwen3b': 'Three', 'qwen2b': 'Two'}[k], f"{p[(p.s == 'all') & (p.ref == 'VLM greedy')].p.iloc[0]:.3f}")
    L += ['\\bottomrule', '\\end{tabular}']
    open(os.path.join(TAB, 'models.tex'), 'w').write('\n'.join(L))


def weights_table():
    info = load_json(os.path.join(RES, 'pop/qwen7b/info.json'))['PoP (ours)']
    W = np.array(info['W']).reshape(3, -1); cols = info['cols']
    lab = {'lp_x': 'E1 $\\log p(c|x)$', 'lp_bank': 'E2 $\\log\\hat p(c)$', 'logf': 'E3 $\\log f(c)$', 'inl': 'E3 $[c\\in\\mathcal{L}]$',
           'chan_t': 'E4 $\\log P(t|c)$', 'eq_t': 'E4 $[c=t]$'}
    L = ['\\begin{tabular}{@{}lccc@{}}', '\\toprule', 'Expert (standardised weight) & low $H$ & mid $H$ & high $H$\\\\', '\\midrule']
    for j, c in enumerate(cols):
        L.append(lab[c] + ' & ' + ' & '.join(f'{W[b, j]:+.2f}' for b in range(3)) + '\\\\')
    L += ['\\bottomrule', '\\end{tabular}']
    open(os.path.join(TAB, 'weights.tex'), 'w').write('\n'.join(L))
    j = cols.index('lp_bank'); num('WpriorLow', f'{W[0, j]:+.2f}'); num('WpriorHigh', f'{W[2, j]:+.2f}')
    num('Edges', ', '.join(f'{e:.2f}' for e in info['edges']))


def diag_numbers():
    d = pd.read_csv(os.path.join(RES, 'diag/qwen7b.csv'))
    v = d[d.system == 'VLM greedy']; t = d[d.system == 'Tesseract 5']
    num('PctRWshareVLM', f'{pct(v.rw_share.min(), 0)}--{pct(v.rw_share.max(), 0)}\\%')
    num('PctRWshareTess', f'{pct(t.rw_share.min(), 0)}--{pct(t.rw_share.max(), 0)}\\%')
    ordn = lambda n: f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"
    num('FPCvlm', f'{ordn(round(100 * v.fpc.min()))}--{ordn(round(100 * v.fpc.max()))}')
    num('FPCtess', f'{ordn(round(100 * t.fpc.min()))}--{ordn(round(100 * t.fpc.max()))}')
    num('PPRcorpusVLM', f'{pct(v.ppr_corpus.min(), 0)}--{pct(v.ppr_corpus.max(), 0)}\\%')
    num('PPRmodelVLM', f'{pct(v.ppr_model.min(), 0)}--{pct(v.ppr_model.max(), 0)}\\%')
    num('PPRchanceVLM', f'{pct(v.chance_model.min(), 0)}--{pct(v.chance_model.max(), 0)}\\%')
    L = ['\\begin{tabular}{@{}llccccc@{}}', '\\toprule', 'Reader & Metric & $\\times1$ & $\\times2$ & $\\times3$ & $\\times4$ & $\\times6$\\\\', '\\midrule']
    for nm, dd in [('Tesseract', t), ('Qwen-7B', v)]:
        for lab, c in [('RW share of errors', 'rw_share'), ('PPR (corpus, vs.\\ truth)', 'ppr_corpus'), ('FPC (vs.\\ competitors)', 'fpc'),
                       ('PPR (model prior)', 'ppr_model'), ('\\quad chance', 'chance_model')]:
            L.append(f'{nm if lab.startswith("RW") else ""} & {lab} & ' + ' & '.join(pct(x, 0) for x in dd.sort_values('s')[c]) + '\\\\')
        L.append('\\midrule' if nm == 'Tesseract' else '')
    L += ['\\bottomrule', '\\end{tabular}']
    open(os.path.join(TAB, 'diag.tex'), 'w').write('\n'.join(L))


def probe_numbers():
    L_ = set(pd.read_csv(os.path.join(DATA, 'lexicon.tsv'), sep='\t', keep_default_na=False).word)
    d = pd.read_csv(os.path.join(DATA, 'probe/probe.csv'), keep_default_na=False)
    r = pd.read_parquet(os.path.join(RES, 'probe/qwen7b.parquet')).merge(d, on='pid')
    ps = r[r.kind == 'pseudo']; re_ = r[r.kind == 'real']
    auto = ps.groupby('s').apply(lambda x: ((x.out != x.pseudo) & x.out.isin(L_)).mean(), include_groups=False)
    rev = ps.groupby('s').apply(lambda x: (x.out == x.word).mean(), include_groups=False)
    fa = ps.groupby('s').apply(lambda x: (x.out == x.pseudo).mean(), include_groups=False)
    ra = re_.groupby('s').apply(lambda x: (x.out == x.word).mean(), include_groups=False)
    num('AutoCorrClean', pct(auto[1], 0) + '\\%'); num('AutoCorrFour', pct(auto[4], 0) + '\\%'); num('AutoCorrSix', pct(auto[6], 0) + '\\%')
    num('RevertClean', pct(rev[1], 1) + '\\%'); num('FaithClean', pct(fa[1], 0) + '\\%'); num('RealClean', pct(ra[1], 0) + '\\%')
    num('FaithFour', pct(fa[4], 0) + '\\%'); num('RealFour', pct(ra[4], 0) + '\\%'); num('NProbe', str(len(d)))
    p = os.path.join(RES, 'probe/qwen7b_scores.parquet')
    if os.path.exists(p):
        X = pd.read_parquet(p)
        g = X.groupby('s').apply(lambda d: pd.Series(dict(map=(d.lp_pseudo > d.lp_word).mean(),
                                                          pmi=(d.lp_pseudo - d.bank_pseudo > d.lp_word - d.bank_word).mean())), include_groups=False)
        save_json(g.reset_index().to_dict('records'), os.path.join(RES, 'probe/qwen7b_pairwise.json'))
        num('ProbeMapFour', pct(g.loc[4, 'map'], 0) + '\\%'); num('ProbePmiFour', pct(g.loc[4, 'pmi'], 0) + '\\%')
        num('ProbeMapOne', pct(g.loc[1, 'map'], 0) + '\\%'); num('ProbePmiOne', pct(g.loc[1, 'pmi'], 0) + '\\%')


def qual_numbers():
    q = load_json(os.path.join(RES, 'pop/qwen7b/qual_stats.json'))
    c = q['cats']; fmt0 = lambda v: f'{v:,}'.replace(',', '{,}')
    L = ['\\begin{tabular}{@{}lrc@{}}', '\\toprule', 'Case (VLM greedy / Tesseract) & $n$ & \\ours{} correct\\\\', '\\midrule']
    for k, lab in [('both_right', 'both right'), ('vlm_only', 'VLM right, Tesseract wrong'), ('tess_only', 'VLM wrong, Tesseract right'), ('both_wrong', 'both wrong')]:
        L.append(f'{lab} & {fmt0(c[k]["n"])} & {pct(c[k]["pop_correct"])}\\\\')
    L += ['\\midrule', f'oracle: pick the right reader & \\multicolumn{{2}}{{r}}{{{pct(q["oracle_two_readers"])}}}\\\\',
          f'\\ours{{}} (all images) & \\multicolumn{{2}}{{r}}{{\\textbf{{{pct(q["pop_acc"])}}}}}\\\\', '\\bottomrule', '\\end{tabular}']
    open(os.path.join(TAB, 'decision.tex'), 'w').write('\n'.join(L))
    num('DecVlmOnly', pct(c['vlm_only']['pop_correct'])); num('DecTessOnly', pct(c['tess_only']['pop_correct']))
    num('DecBothWrong', pct(c['both_wrong']['pop_correct'])); num('DecBothWrongN', fmt0(c['both_wrong']['n']))
    num('DecBothWrongFixed', fmt0(round(c['both_wrong']['pop_correct'] * c['both_wrong']['n'])))
    num('DecOracle', pct(q['oracle_two_readers'])); num('DecPop', pct(q['pop_acc'])); num('DecVlmOnlyN', fmt0(c['vlm_only']['n']))
    P = pd.read_parquet(os.path.join(RES, 'pop/qwen7b/preds.parquet')); P = P[P.split == 'test']
    err = int((P['VLM greedy'] != P['gt']).sum())
    fmt = lambda v: f'{v:,}'.replace(',', '{,}')
    num('QualFixed', fmt(q['fixed'])); num('QualBroken', fmt(q['broken'])); num('QualGreedyErr', fmt(err)); num('QualGreedyOk', fmt(len(P) - err))


def oov_numbers():
    w = pd.read_csv(os.path.join(DATA, 'words.csv'), keep_default_na=False)
    P = pd.read_parquet(os.path.join(RES, 'pop/qwen7b/preds.parquet')); P = P[P.split == 'test'].merge(w[['wid', 'in_lex']], on='wid')
    for c, k in [('VLM greedy', 'Greedy'), ('Shallow fusion (+unigram)', 'Fusion'), ('PoP (ours)', 'Pop')]:
        e = P[c].fillna('') != P['gt']
        num(f'OOV{k}', pct(e[~P.in_lex].mean())); num(f'IV{k}', pct(e[P.in_lex].mean()))
    num('NOOV', str(int((~P.in_lex).sum() // 5)))


def theory_numbers():
    L = ['\\begin{tabular}{@{}lcccc@{}}', '\\toprule', 'Reader & at risk & fixable & unfixable & median $\\lambda^*$\\\\', '\\midrule']
    for k, n in MODELS:
        p = os.path.join(RES, f'theory/{k}.csv')
        if not os.path.exists(p):
            continue
        t = pd.read_csv(p); t = t[(t.split == 'test') & (t.s == 'all')].iloc[0]
        L.append(f'{n} & {pct(t.at_risk)} & {pct(t.fixable)} & {pct(t.unfixable)} & {t.med_lam_star:.2f}\\\\')
        if k == 'qwen7b':
            num('ThAtRisk', pct(t.at_risk)); num('ThFixable', pct(t.fixable)); num('ThUnfixable', pct(t.unfixable))
            num('ThLamStar', f'{t.med_lam_star:.2f}'); num('ThN', f'{int(t.n):,}'.replace(',', '{,}'))
    L += ['\\bottomrule', '\\end{tabular}']
    open(os.path.join(TAB, 'theory.tex'), 'w').write('\n'.join(L))


def length_numbers():
    P = pd.read_parquet(os.path.join(RES, 'pop/qwen7b/preds.parquet')); P = P[P.split == 'test'].fillna('')
    P['ak'] = P['gt'].map(lambda w: len(aksharas(w)))
    P['bin'] = pd.cut(P.ak, [0, 1, 2, 3, 100], labels=['1', '2', '3', '$\\ge$4'])
    cols = [('Tesseract 5', 'Tesseract'), ('VLM greedy', 'VLM greedy'), ('Shallow fusion (+unigram)', 'Fusion'), ('PoP (ours)', '\\ours{}')]
    L = ['\\begin{tabular}{@{}lrcccc@{}}', '\\toprule', 'Aksharas & words & ' + ' & '.join(c for _, c in cols) + '\\\\', '\\midrule']
    for b, d in P.groupby('bin', observed=True):
        e = [(d[k] != d['gt']).mean() for k, _ in cols]
        L.append(f'{b} & {len(d) // 5} & ' + ' & '.join((f'\\textbf{{{pct(v)}}}' if v == min(e) else pct(v)) for v in e) + '\\\\')
        if b == '1':
            num('LenOneGreedy', pct(e[1])); num('LenOnePop', pct(e[3])); num('LenOneTess', pct(e[0])); num('LenOneN', str(len(d) // 5))
        if b == '2':
            num('LenTwoGreedy', pct(e[1])); num('LenTwoPop', pct(e[3]))
    L += ['\\bottomrule', '\\end{tabular}']
    open(os.path.join(TAB, 'length.tex'), 'w').write('\n'.join(L))


def residual_numbers():
    P = pd.read_parquet(os.path.join(RES, 'pop/qwen7b/preds.parquet')); P = P[P.split == 'test'].fillna('')
    C = pd.read_parquet(os.path.join(RES, 'cands/qwen7b.parquet')).set_index(['wid', 's']).cands
    P['inC'] = [g in C.get((a, s_), []) for a, s_, g in zip(P.wid, P.s, P['gt'])]
    e = P['PoP (ours)'] != P['gt']
    L = ['\\begin{tabular}{@{}lcccccc@{}}', '\\toprule', ' & $\\times1$ & $\\times2$ & $\\times3$ & $\\times4$ & $\\times6$ & all\\\\', '\\midrule']
    errs, miss = [], []
    for s_ in FACTORS + ['all']:
        m = e & ((P.s == s_) if s_ != 'all' else True)
        errs.append(str(int(m.sum()))); miss.append(pct((~P.inC[m]).mean()))
    L += ['\\ours{} errors & ' + ' & '.join(errs) + '\\\\', 'truth not in $\\mathcal{C}$ (\\%) & ' + ' & '.join(miss) + '\\\\',
          '\\bottomrule', '\\end{tabular}']
    open(os.path.join(TAB, 'residual.tex'), 'w').write('\n'.join(L))
    num('ResMissAll', pct((~P.inC[e]).mean())); num('ResMissSix', pct((~P.inC[e & (P.s == 6)]).mean()))
    num('ResMissLow', pct((~P.inC[e & (P.s < 6)]).mean()))


def data_numbers():
    w = pd.read_csv(os.path.join(DATA, 'words.csv'), keep_default_na=False)
    lex = pd.read_csv(os.path.join(DATA, 'lexicon.tsv'), sep='\t', keep_default_na=False)
    num('NtestWords', f"{(w.split == 'test').sum():,}".replace(',', '{,}')); num('NvalWords', str((w.split == 'val').sum()))
    num('NtestImgs', f"{5 * (w.split == 'test').sum():,}".replace(',', '{,}'))
    num('NtestPages', str(w[w.split == 'test'].page.nunique())); num('NvalPages', str(w[w.split == 'val'].page.nunique()))
    num('NlexTypes', f"{len(lex):,}".replace(',', '{,}')); num('NlexTokens', f"{lex['count'].sum():,}".replace(',', '{,}'))
    num('OOVtest', pct(1 - w[w.split == 'test'].in_lex.mean()) + '\\%')
    num('MeanLen', f"{w[w.split == 'test']['gt'].str.len().mean():.1f}")


if __name__ == '__main__':
    for f in [residual_numbers, length_numbers, theory_numbers, oov_numbers, qual_numbers, data_numbers, diag_numbers, probe_numbers, main_table, factor_table, ablation_table, model_table, weights_table]:
        try:
            f(); print('ok', f.__name__)
        except Exception as e:
            print('FAILED', f.__name__, repr(e))
    with open(os.path.join(PAP, 'numbers.tex'), 'w') as fh:
        fh.write('% AUTO-GENERATED by code/13_tables.py from results/ -- do not edit\n')
        for k, v in NUM.items():
            fh.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
    print(len(NUM), 'macros')
