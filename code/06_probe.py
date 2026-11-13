"""Step 6: controlled pseudo-word probe.
render (base python, needs raqm): sample train-lexicon words, apply ONE learned visual-confusion substitution so the result
  is NOT a lexicon word (pseudo-word); render both the real word and the pseudo-word in Noto Serif Devanagari, degrade by s.
read (ml_env): VLM greedy reading of every rendered image -> results/probe/{model}.parquet
Usage: python 06_probe.py render | python 06_probe.py read MODEL"""
import os, sys, json
import numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(__file__))
from common import *

PD = os.path.join(DATA, 'probe'); N = 500
FONT = '/usr/share/fonts/truetype/noto/NotoSerifDevanagari-Regular.ttf'


def render(text, h=48):
    f = ImageFont.truetype(FONT, 34, layout_engine=ImageFont.Layout.RAQM)
    l, t, r, b = ImageDraw.Draw(Image.new('L', (1, 1))).textbbox((0, 0), text, font=f, language='hi')
    im = Image.new('L', (r - l + 12, b - t + 12), 255)
    ImageDraw.Draw(im).text((6 - l, 6 - t), text, font=f, fill=0, language='hi')
    w, hh = im.size
    return im.resize((max(1, round(w * h / hh)), h), Image.LANCZOS)


def do_render():
    lex = pd.read_csv(os.path.join(DATA, 'lexicon.tsv'), sep='\t', keep_default_na=False)
    L = set(lex.word)
    # visual confusions learned from TESSERACT errors on train pages (independent of the VLMs being probed)
    from collections import Counter
    w = pd.read_csv(os.path.join(DATA, 'words.csv'), keep_default_na=False); gt = dict(zip(w.wid, w['gt']))
    t = pd.read_csv(os.path.join(DATA, 'tess.csv'), keep_default_na=False)
    t = t[t.wid.map(dict(zip(w.wid, w.split))) == 'train']
    cnt = Counter(op for a, o in zip(t.wid, t.tess) if o and o != gt[a] for op in align_ops(gt[a], o) if op[0] != op[1])
    def cls(ch):  # orthographic class; substitutions must preserve it so pseudo-words stay well-formed
        if len(ch) != 1: return None
        o = ord(ch)
        if 0x0915 <= o <= 0x0939 or 0x0958 <= o <= 0x095F: return 'C'
        if 0x0905 <= o <= 0x0914: return 'V'
        if 0x093E <= o <= 0x094C or 0x0901 <= o <= 0x0903: return 'M'
        return None
    subs = [(a, b) for (a, b), c in cnt.most_common() if cls(a) and cls(a) == cls(b) and c >= 3][:40]
    save_json(dict(subs=subs), os.path.join(PD, 'subs.json'))
    rng = np.random.default_rng(SEED)
    pool = lex[(lex['count'] >= 3) & lex.word.str.len().between(3, 9)].word.tolist()
    rng.shuffle(pool); rows = []
    for wd in pool:
        opts = [(i, b) for i, ch in enumerate(wd) for a, b in subs if ch == a]
        rng.shuffle(opts)
        for i, b in opts:
            pw = nfc(wd[:i] + b + wd[i + 1:])
            if pw not in L and pw != wd:
                rows.append(dict(pid=f'p{len(rows):04d}', word=wd, pseudo=pw, edit=f'{wd[i]}->{b}', freq=int(lex.set_index("word")["count"][wd])))
                break
        if len(rows) >= N:
            break
    df = pd.DataFrame(rows); df.to_csv(os.path.join(PD, 'probe.csv') if os.makedirs(PD, exist_ok=True) is None else '', index=False)
    for s in FACTORS:
        os.makedirs(os.path.join(PD, f's{s}'), exist_ok=True)
    for r in df.itertuples():
        for kind, txt in [('real', r.word), ('pseudo', r.pseudo)]:
            im = render(txt); w, h = im.size
            for s in FACTORS:
                lr = im if s == 1 else im.resize((max(1, round(w / s)), max(1, round(h / s))), Image.BOX).resize((w, h), Image.BICUBIC)
                lr.save(os.path.join(PD, f's{s}/{r.pid}_{kind}.png'))
    print(len(df), df.edit.value_counts().head(10))


def do_read(key):
    from vlm import VLM
    df = pd.read_csv(os.path.join(PD, 'probe.csv'), keep_default_na=False)
    m = VLM(key); rows = []
    jobs = [(r.pid, kind, s) for r in df.itertuples() for kind in ['real', 'pseudo'] for s in FACTORS]
    for i in range(0, len(jobs), 16):
        b = jobs[i:i + 16]
        g, _ = m.generate([Image.open(os.path.join(PD, f's{s}/{p}_{k}.png')) for p, k, s in b])
        rows += [dict(pid=p, kind=k, s=s, out=nfc(o)) for (p, k, s), o in zip(b, g)]
    os.makedirs(os.path.join(RES, 'probe'), exist_ok=True)
    pd.DataFrame(rows).to_parquet(os.path.join(RES, f'probe/{key}.parquet'))


def do_score(key):
    """Teacher-forced log p(.|x) of {pseudo-word, source word} for every pseudo-word image, and their cross-image
    marginal under the same K=8 train-page bank used by PoP (same factor s)."""
    from vlm import VLM
    df = pd.read_csv(os.path.join(PD, 'probe.csv'), keep_default_na=False)
    m = VLM(key); rows = []
    for r in df.itertuples():
        for s in FACTORS:
            lp, n, _ = m.score_prefix(Image.open(os.path.join(PD, f's{s}/{r.pid}_pseudo.png')), [r.pseudo, r.word])
            rows.append(dict(pid=r.pid, s=s, lp_pseudo=lp[0], lp_word=lp[1]))
    X = pd.DataFrame(rows)
    w = pd.read_csv(os.path.join(DATA, 'words.csv'), keep_default_na=False)
    bids = list(w[w.split == 'train'].iloc[1000:].sample(n=8, random_state=SEED).wid)  # identical to 04_score.bank_ids
    cs = sorted(set(df.pseudo) | set(df.word)); B = []
    for s in FACTORS:
        acc = []
        for b in bids:
            lp, _, _ = m.score_prefix(Image.open(os.path.join(DATA, f'img/s{s}/{b}.png')), cs, bs=64); acc.append(lp)
        a = np.array(acc); mx = a.max(0)
        B += [dict(s=s, cand=c, lp_bank=v) for c, v in zip(cs, np.log(np.exp(a - mx).mean(0)) + mx)]
    B = pd.DataFrame(B)
    X = X.merge(df[['pid', 'pseudo', 'word']], on='pid')
    X = X.merge(B.rename(columns={'cand': 'pseudo', 'lp_bank': 'bank_pseudo'}), on=['s', 'pseudo'])
    X = X.merge(B.rename(columns={'cand': 'word', 'lp_bank': 'bank_word'}), on=['s', 'word'])
    X.to_parquet(os.path.join(RES, f'probe/{key}_scores.parquet'))
    print(X.groupby('s').apply(lambda d: pd.Series(dict(prefer_pseudo_map=(d.lp_pseudo > d.lp_word).mean(),
          prefer_pseudo_pmi1=(d.lp_pseudo - d.bank_pseudo > d.lp_word - d.bank_word).mean()))))


if __name__ == '__main__':
    {'render': lambda: do_render(), 'read': lambda: do_read(sys.argv[2]), 'score': lambda: do_score(sys.argv[2])}[sys.argv[1]]()
