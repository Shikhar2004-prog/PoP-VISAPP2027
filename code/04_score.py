"""Step 4: teacher-forced log p(c | condition) for every candidate.
  mode 'img'  : per (word,factor): condition = x, and x_shuf (patch-shuffled x). Sharded over GPUs.
  mode 'fixed': per unique candidate: blank canvas, Gaussian-noise canvas, no-image prompt, and a bank of K=8
                train-page word images at the SAME factor s (cross-image marginal prior). One job.
Usage: python 04_score.py MODEL img SHARD NSHARD | python 04_score.py MODEL fixed
Outputs: results/scores/{model}/img_{k}of{K}.parquet, results/scores/{model}/fixed.parquet"""
import os, sys, time
import numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from vlm import VLM

key, mode = sys.argv[1], sys.argv[2]
KBANK = 8
OUT = os.path.join(RES, f'scores/{key}'); os.makedirs(OUT, exist_ok=True)


def shuffle_img(im, seed):
    """Patch-shuffle: square tiles of side h/2 permuted at random (keeps ink statistics, destroys word layout)."""
    a = np.asarray(im.convert('L')); h, w = a.shape; t = max(2, h // 2)
    H2, W2 = (h // t) * t, (w // t) * t
    tiles = [a[i:i + t, j:j + t] for i in range(0, H2, t) for j in range(0, W2, t)]
    rng = np.random.default_rng(seed); p = rng.permutation(len(tiles))
    b = a.copy(); k = 0
    for i in range(0, H2, t):
        for j in range(0, W2, t):
            b[i:i + t, j:j + t] = tiles[p[k]]; k += 1
    return Image.fromarray(b)


def null_images():
    blank = Image.new('L', (81, 48), 255)
    rng = np.random.default_rng(0)
    noise = Image.fromarray(np.clip(rng.normal(128, 64, (48, 81)), 0, 255).astype(np.uint8))
    return blank, noise


def bank_ids():
    w = pd.read_csv(os.path.join(DATA, 'words.csv'), keep_default_na=False)
    tr = w[w.split == 'train'].iloc[1000:]  # train words NOT used by the VLM-channel subset
    return list(tr.sample(n=KBANK, random_state=SEED).wid)


def main():
    cd = pd.read_parquet(os.path.join(RES, f'cands/{key}.parquet'))
    m = VLM(key)
    if mode == 'img':
        k, K = int(sys.argv[3]), int(sys.argv[4])
        cd = cd.iloc[k::K]
        p = os.path.join(OUT, f'img_{k}of{K}.parquet')
        rows = pd.read_parquet(p).to_dict('records') if os.path.exists(p) else []
        seen = {(r['wid'], r['s']) for r in rows}; t0 = time.time()
        for i, r in enumerate(cd.itertuples()):
            if (r.wid, r.s) in seen:
                continue
            im = Image.open(os.path.join(DATA, f'img/s{r.s}/{r.wid}.png'))
            c = list(r.cands)
            lx, n, _ = m.score_prefix(im, c)
            ls, _, _ = m.score_prefix(shuffle_img(im, int(r.wid[1:]) * 10 + r.s), c)
            for j in range(len(c)):
                rows.append(dict(wid=r.wid, s=int(r.s), cand=c[j], src=r.src[j], rank=j, ntok=n[j], lp_x=lx[j], lp_shuf=ls[j]))
            if i % 200 == 0:
                pd.DataFrame(rows).to_parquet(p); print(i, len(cd), f'{time.time() - t0:.0f}s', flush=True)
        pd.DataFrame(rows).to_parquet(p)
    else:
        blank, noise = null_images()
        allc = sorted({c for cs in cd.cands for c in cs})
        rows = []
        for name, im in [('blank', blank), ('noise', noise), ('noimg', None)]:
            lp, n, _ = m.score_prefix(im, allc, bs=128)
            rows += [dict(cond=name, s=0, cand=c, lp=l) for c, l in zip(allc, lp)]
            print(name, len(allc), flush=True)
        bids = bank_ids()
        for s in FACTORS:
            cs = sorted({c for cc in cd[cd.s == s].cands for c in cc})
            for j, b in enumerate(bids):
                im = Image.open(os.path.join(DATA, f'img/s{s}/{b}.png'))
                lp, n, _ = m.score_prefix(im, cs, bs=128)
                rows += [dict(cond=f'bank{j}', s=s, cand=c, lp=l) for c, l in zip(cs, lp)]
            print('bank s', s, len(cs), flush=True)
        pd.DataFrame(rows).to_parquet(os.path.join(OUT, 'fixed.parquet'))
    print('done')


if __name__ == '__main__':
    main()
