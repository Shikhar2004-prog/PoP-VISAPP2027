"""Step 2: VLM greedy + 8-beam n-best on every (word, factor). Sharded: python 02_generate.py MODEL SHARD NSHARD [splits]
Output: results/gen/{model}/shard{k}.parquet with columns wid,s,greedy,beams(list),beam_scores(list)"""
import os, sys, time
import pandas as pd
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from vlm import VLM

key, k, K = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
splits = sys.argv[4].split(',') if len(sys.argv) > 4 else ['val', 'test', 'train']
w = pd.read_csv(os.path.join(DATA, 'words.csv'))
w = w[w.split.isin(splits)]
if 'train' in splits:  # only a 1000-word train subset is decoded by the VLM (for confusion learning)
    tr = w[w.split == 'train'].head(1000); w = pd.concat([w[w.split != 'train'], tr])
jobs = [(a, s) for a in w.wid for s in FACTORS]
jobs = jobs[k::K]
out_p = os.path.join(RES, f'gen/{key}/shard{k}of{K}.parquet')
os.makedirs(os.path.dirname(out_p), exist_ok=True)
done = pd.read_parquet(out_p) if os.path.exists(out_p) else pd.DataFrame(columns=['wid', 's'])
seen = set(zip(done.wid, done.s))
jobs = [j for j in jobs if j not in seen]
m = VLM(key)
rows = done.to_dict('records'); B = 8; t0 = time.time()
for i in range(0, len(jobs), B):
    b = jobs[i:i + B]
    ims = [Image.open(os.path.join(DATA, f'img/s{s}/{a}.png')) for a, s in b]
    g, _ = m.generate(ims)
    bt, bsc = m.generate(ims, beams=8, nret=8)
    for j, (a, s) in enumerate(b):
        rows.append(dict(wid=a, s=s, greedy=nfc(g[j]), beams=[nfc(x) for x in bt[8 * j:8 * j + 8]], beam_scores=bsc[8 * j:8 * j + 8]))
    if (i // B) % 50 == 0:
        pd.DataFrame(rows).to_parquet(out_p)
        print(f'{i + len(b)}/{len(jobs)} {time.time() - t0:.0f}s', flush=True)
pd.DataFrame(rows).to_parquet(out_p)
print('done', len(rows))
