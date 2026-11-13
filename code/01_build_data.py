"""Step 1: page-disjoint resplit of pooled Mozhi-Hindi word crops, train-page lexicon + unigram frequencies,
synthetic resolution degradation (box-downsample by s, bicubic upsample back) and Tesseract 5 (hin, psm 8).
Outputs: data/words.csv (all evaluated words), data/lexicon.tsv, data/img/s{s}/{wid}.png, data/tess.csv
"""
import os, sys, glob, subprocess, random
from multiprocessing import Pool
from collections import Counter
import numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from common import *

N_VAL, N_TEST, N_TRAINOCR = 600, 2400, 3000


def pool_raw():
    rows = []
    for s in ['train', 'val', 'test']:
        d = os.path.join(RAW, f'{s}_x', s)
        with open(os.path.join(d, f'{s}_gt.txt')) as f:
            for ln in f:
                p, g = ln.rstrip('\n').split('\t', 1)
                fn = os.path.basename(p)
                rows.append(dict(src=os.path.join(d, p), gt=nfc(g), page=fn.split('_')[0], orig_split=s))
    return pd.DataFrame(rows)


def degrade(args):
    src, wid = args
    im = Image.open(src).convert('L'); w, h = im.size
    for s in FACTORS:
        out = os.path.join(DATA, f'img/s{s}/{wid}.png')
        if os.path.exists(out):
            continue
        if s == 1:
            lr = im
        else:
            lr = im.resize((max(1, round(w / s)), max(1, round(h / s))), Image.BOX).resize((w, h), Image.BICUBIC)
        lr.save(out)


def tess(args):
    wid, s = args
    p = os.path.join(DATA, f'img/s{s}/{wid}.png')
    r = subprocess.run(['tesseract', p, 'stdout', '-l', 'hin', '--psm', '8'], capture_output=True, text=True,
                       env={**os.environ, 'OMP_THREAD_LIMIT': '1',
                            'TESSDATA_PREFIX': '/home/shikhar/miniconda3/envs/ml_env/share/tessdata/'})
    return wid, s, nfc(r.stdout.replace('\n', ' ').strip())


def main():
    df = pool_raw()
    df = df[df['gt'].map(lambda g: bool(DEV_ONLY.match(g)) and bool(DEV_LETTER.search(g)))].reset_index(drop=True)
    pages = sorted(df.page.unique()); rng = np.random.default_rng(SEED); rng.shuffle(pages)
    n = len(pages); tr = set(pages[:int(.85 * n)]); va = set(pages[int(.85 * n):int(.90 * n)])
    df['split'] = df.page.map(lambda p: 'train' if p in tr else 'val' if p in va else 'test')
    print('pages', n, df.split.value_counts().to_dict())
    # lexicon + unigram counts from train pages only
    cnt = Counter(df[df.split == 'train']['gt'])
    pd.DataFrame(sorted(cnt.items(), key=lambda x: -x[1]), columns=['word', 'count']).to_csv(
        os.path.join(DATA, 'lexicon.tsv'), sep='\t', index=False)
    sel = []
    for sp, k in [('val', N_VAL), ('test', N_TEST), ('train', N_TRAINOCR)]:
        sub = df[df.split == sp]
        sel.append(sub.sample(n=k, random_state=SEED))
    w = pd.concat(sel).reset_index(drop=True)
    w['wid'] = [f'w{i:05d}' for i in range(len(w))]
    w['in_lex'] = w['gt'].map(lambda g: g in cnt)
    w['freq'] = w['gt'].map(lambda g: cnt.get(g, 0))
    w[['wid', 'split', 'page', 'gt', 'in_lex', 'freq', 'src', 'orig_split']].to_csv(os.path.join(DATA, 'words.csv'), index=False)
    print(w.groupby('split').in_lex.mean())
    for s in FACTORS:
        os.makedirs(os.path.join(DATA, f'img/s{s}'), exist_ok=True)
    with Pool(64) as P:
        P.map(degrade, list(zip(w.src, w.wid)), chunksize=32)
        jobs = [(a, s) for a in w.wid for s in FACTORS]
        out = P.map(tess, jobs, chunksize=16)
    t = pd.DataFrame(out, columns=['wid', 's', 'tess'])
    t.to_csv(os.path.join(DATA, 'tess.csv'), index=False)
    m = t.merge(w[['wid', 'gt', 'split']], on='wid')
    m['ok'] = m.tess == m['gt']
    print(m.groupby(['split', 's']).ok.mean().unstack())


if __name__ == '__main__':
    main()
