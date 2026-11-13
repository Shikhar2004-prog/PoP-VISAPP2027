"""Step 9: paper figures straight from results/. Usage: python 09_figs.py  -> paper/figs/*.pdf"""
import os, sys, glob
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from common import *

FIG = os.path.join(ROOT, 'paper/figs'); os.makedirs(FIG, exist_ok=True)
# validated categorical order (reference palette, light mode); neutrals for context series
C1, C2, C3, C4 = '#2a78d6', '#eb6834', '#1baf7a', '#eda100'
GREY, INK, INK2 = '#8a8984', '#0b0b0b', '#52514e'
MODELS = [('qwen7b', 'Qwen2.5-VL-7B'), ('qwen3b', 'Qwen2.5-VL-3B'), ('qwen2b', 'Qwen2-VL-2B')]
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'], 'font.size': 8,
                     'axes.edgecolor': '#b5b4ae', 'axes.linewidth': 0.6, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.grid': True, 'grid.color': '#e6e5e0', 'grid.linewidth': 0.5,
                     'legend.frameon': False, 'lines.linewidth': 1.6, 'lines.markersize': 4, 'pdf.fonttype': 42,
                     'axes.spines.top': False, 'axes.spines.right': False})
XT = [1, 2, 3, 4, 6]


def avail():
    return [(k, n) for k, n in MODELS if os.path.exists(os.path.join(RES, f'diag/{k}.csv'))]


def fig_diag():
    ms = avail(); cols = [C1, C2, C3]
    fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.55))
    t = pd.read_csv(os.path.join(RES, f'diag/{ms[0][0]}.csv')); t = t[t.system == 'Tesseract 5']
    ax[0].plot(t.s, 100 * t.rw_share, color=GREY, ls='--', marker='s', label='Tesseract 5')
    ax[1].plot(t.s, 100 * t.fpc, color=GREY, ls='--', marker='s')
    for (k, n), c in zip(ms, cols):
        d = pd.read_csv(os.path.join(RES, f'diag/{k}.csv')); d = d[d.system == 'VLM greedy']
        ax[0].plot(d.s, 100 * d.rw_share, color=c, marker='o', label=n)
        ax[1].plot(d.s, 100 * d.fpc, color=c, marker='o')
    ax[1].axhline(50, color=INK2, lw=0.8, ls=':'); ax[1].text(6, 51.5, 'chance', ha='right', fontsize=6.5, color=INK2)
    ax[0].set_ylabel('real-word share of errors (%)'); ax[1].set_ylabel('freq. percentile of substitute (%)')
    for a in ax:
        a.set_xticks(XT); a.set_xlabel('downsampling factor $s$')
    ax[0].set_ylim(0, 100); ax[1].set_ylim(30, 100)
    ax[0].set_title('(a) errors that are valid words', fontsize=7.5); ax[1].set_title('(b) prior pull vs. competitors', fontsize=7.5)
    fig.legend(*ax[0].get_legend_handles_labels(), loc='lower center', ncol=4, fontsize=6.5, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(pad=0.3, w_pad=0.8); fig.savefig(os.path.join(FIG, 'diag.pdf'), bbox_inches='tight'); plt.close(fig)


def fig_probe(key='qwen7b'):
    L = set(pd.read_csv(os.path.join(DATA, 'lexicon.tsv'), sep='\t', keep_default_na=False).word)
    d = pd.read_csv(os.path.join(DATA, 'probe/probe.csv'), keep_default_na=False)
    r = pd.read_parquet(os.path.join(RES, f'probe/{key}.parquet')).merge(d, on='pid')
    ps = r[r.kind == 'pseudo']; real = r[r.kind == 'real']
    g = ps.groupby('s').apply(lambda x: pd.Series(dict(
        faithful=(x.out == x.pseudo).mean(), revert=(x.out == x.word).mean(),
        other=((x.out != x.word) & (x.out != x.pseudo) & x.out.isin(L)).mean(),
        nonword=((x.out != x.pseudo) & ~x.out.isin(L)).mean())), include_groups=False)
    ra = real.groupby('s').apply(lambda x: (x.out == x.word).mean(), include_groups=False)
    fig, ax = plt.subplots(figsize=(3.3, 1.65))
    x = np.arange(len(XT)); b = np.zeros(len(XT))
    for col, lab, c in [('faithful', 'faithful (reads the non-word)', C1), ('revert', 'autocorrect to source word', C2),
                        ('other', 'other valid word', C4), ('nonword', 'other non-word', '#c9c8c2')]:
        v = 100 * g[col].values
        ax.bar(x, v, 0.62, bottom=b, color=c, label=lab, edgecolor='white', linewidth=0.8); b += v
    ax.plot(x, 100 * ra.values, color=INK, marker='D', ms=3.5, lw=1.1, label='accuracy on real words')
    ax.set_xticks(x); ax.set_xticklabels([f'×{s}' for s in XT]); ax.set_ylabel('% of probe images'); ax.set_ylim(0, 100)
    ax.set_xlabel('downsampling factor $s$'); ax.grid(axis='x', visible=False)
    ax.legend(fontsize=6, loc='center left', bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout(pad=0.2); fig.savefig(os.path.join(FIG, 'probe.pdf'), bbox_inches='tight'); plt.close(fig)
    return g, ra


def fig_factor(key='qwen7b'):
    R = pd.read_csv(os.path.join(RES, f'pop/{key}/metrics.csv'))
    R = R[R.s != 'all'].copy(); R['s'] = R.s.astype(int)
    show = [('Tesseract 5', GREY, '--', 's'), ('VLM greedy', INK2, '-', 'o'), ('Candidate MAP', C3, '-', '^'),
            ('Shallow fusion (+unigram)', C2, ':', 'v'), ('PoP (ours)', C1, '-', 'o')]
    fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.6))
    for name, c, ls, mk in show:
        d = R[R.method == name].sort_values('s')
        ax[0].plot(d.s, 100 * d.wer, color=c, ls=ls, marker=mk, label=name.replace(' (ours)', ''))
        ax[1].plot(d.s, 100 * d.rw, color=c, ls=ls, marker=mk)
    ax[0].set_ylabel('WER (%)'); ax[1].set_ylabel('real-word error rate (%)')
    for a in ax:
        a.set_xticks(XT); a.set_xlabel('downsampling factor $s$')
    fig.legend(*ax[0].get_legend_handles_labels(), loc='upper center', ncol=3, fontsize=6, bbox_to_anchor=(0.5, -0.02), columnspacing=1.2, handlelength=2.2)
    fig.tight_layout(pad=0.3, w_pad=0.8); fig.savefig(os.path.join(FIG, 'factor.pdf'), bbox_inches='tight'); plt.close(fig)


def fig_lambda(key='qwen7b'):
    C = pd.read_csv(os.path.join(RES, f'ablate/{key}_lamcurve_factor.csv'))
    C = C[C.split == 'val']
    fig, ax = plt.subplots(1, 2, figsize=(3.4, 2.0))
    cols = {1: '#c9c8c2', 2: GREY, 3: C3, 4: C1, 6: C2}
    for s in XT:
        d = C[C.s == s]
        base = d[d.lam == 0].wer.values[0]
        ax[0].plot(d.lam, 100 * (d.wer - base), color=cols[s], label=f'×{s}')
    ax[0].axhline(0, color=INK2, lw=0.6)
    ax[0].set_xlabel(r'$\lambda$ (bank marginal, E2)'); ax[0].set_ylabel('val WER change vs. $\\lambda{=}0$ (pts)')
    ax[0].legend(fontsize=5.6, ncol=2, loc='lower right', bbox_to_anchor=(1.0, 0.12), handlelength=1.2, columnspacing=0.6, labelspacing=0.2)
    d = C.groupby('lam')[['wer', 'wer_noise', 'wer_noimg', 'wer_icd']].mean().reset_index()
    for col, lab, c, ls in [('wer', 'bank, K=8 (PoP)', C1, '-'), ('wer_icd', 'one image (ICD)', C3, '--'),
                            ('wer_noise', 'noise (VCD)', C2, ':'), ('wer_noimg', 'no image (M3ID)', C4, '-.')]:
        ax[1].plot(d.lam, 100 * d[col], color=c, ls=ls, label=lab)
    ax[1].set_xlabel(r'$\lambda$ (null type)'); ax[1].set_ylabel('val WER, mean over $s$ (%)'); ax[1].legend(fontsize=5.6, loc='lower center', bbox_to_anchor=(0.45, 1.0), ncol=2, handlelength=1.6, columnspacing=0.8, labelspacing=0.2)
    fig.tight_layout(pad=0.3, w_pad=0.8); fig.savefig(os.path.join(FIG, 'lambda.pdf'), bbox_inches='tight'); plt.close(fig)


def fig_dataeff(key='qwen7b'):
    d = pd.read_csv(os.path.join(RES, f'pop/{key}/data_eff.csv')).groupby('n').wer.agg(['mean', 'std']).reset_index()
    m = pd.read_csv(os.path.join(RES, f'pop/{key}/metrics.csv')); m = m[m.s == 'all'].set_index('method')
    fig, ax = plt.subplots(figsize=(3.3, 1.5))
    ax.errorbar(d.n, 100 * d['mean'], yerr=100 * d['std'].fillna(0), color=C1, marker='o', capsize=2, label='\\ours{} (E1--E4)'.replace('\\ours{}', 'PoP'))
    for k, lab, c, ls in [('VLM greedy', 'VLM greedy', INK2, '--'), ('Shallow fusion (+unigram)', 'shallow fusion (600 words)', C2, ':')]:
        ax.axhline(100 * m.loc[k].wer, color=c, ls=ls, lw=1.1, label=lab)
    ax.set_xscale('log'); ax.set_xticks([10, 25, 50, 100, 200, 400, 600]); ax.set_xticklabels(['10', '25', '50', '100', '200', '400', '600'])
    ax.set_xlabel('labelled validation words used to fit the weights'); ax.set_ylabel('test WER (%)')
    ax.legend(fontsize=6, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.0); ax.minorticks_off()
    fig.tight_layout(pad=0.2); fig.savefig(os.path.join(FIG, 'dataeff.pdf'), bbox_inches='tight'); plt.close(fig)


if __name__ == '__main__':
    todo = sys.argv[1:] or ['diag', 'probe', 'factor', 'lambda', 'dataeff']
    for t in todo:
        globals()['fig_' + t](); print('fig', t)
