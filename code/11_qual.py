"""Step 11: qualitative figures (run with the base python that has PIL+raqm).
teaser.pdf : 4 test words (s in {3,4}) where VLM greedy is a VALID but wrong word and PoP is correct
qual.pdf   : grid of fixed (greedy wrong -> PoP right) and broken (greedy right -> PoP wrong) cases + transcript rows
Selection is deterministic (sorted by word id within each category, first k), never by eye."""
import os, sys, json
import numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(__file__))
from common import *

key = sys.argv[1] if len(sys.argv) > 1 else 'qwen7b'
FIG = os.path.join(ROOT, 'paper/figs')
DEV = '/usr/share/fonts/truetype/noto/NotoSerifDevanagari-Regular.ttf'
LAT = '/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf'
SC = 3  # supersampling


def font(p, sz):
    return ImageFont.truetype(p, sz * SC, layout_engine=ImageFont.Layout.RAQM)


def txt(d, xy, s, f, fill, lang='hi'):
    d.text(xy, s, font=f, fill=fill, language=lang)


def crop(wid, s, h):
    im = Image.open(os.path.join(DATA, f'img/s{s}/{wid}.png')).convert('RGB')
    return im.resize((max(1, round(im.width * h / im.height)), h), Image.NEAREST if s > 1 else Image.BICUBIC)


def panel(groups, path):
    """groups: list of (header, rows). Columns: crop | Tesseract | VLM greedy | PoP | truth."""
    fd, fl, fs = font(DEV, 17), font(LAT, 11), font('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 9)
    fh = font('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 10)
    rh, gh, W = 46 * SC, 20 * SC, 640 * SC
    xs = [8 * SC, 200 * SC, 310 * SC, 420 * SC, 530 * SC]
    H = 26 * SC + sum(gh + rh * len(r) for _, r in groups)
    im = Image.new('RGB', (W, H), 'white'); d = ImageDraw.Draw(im)
    for x, t in zip(xs, ('degraded crop', 'Tesseract', 'VLM greedy', 'PoP (ours)', 'truth')):
        txt(d, (x, 6 * SC), t, fl, (82, 81, 78), 'en')
    d.line([(0, 23 * SC), (W, 23 * SC)], fill=(200, 199, 194), width=SC)
    y = 26 * SC
    for head, rows in groups:
        d.rectangle([(0, y), (W, y + gh - 2 * SC)], fill=(243, 242, 238))
        txt(d, (8 * SC, y + 3 * SC), head, fh, (40, 40, 40), 'en'); y += gh
        for i, r in enumerate(rows):
            c = crop(r['wid'], r['s'], 36 * SC); c = c.resize((min(c.width, 150 * SC), c.height))
            im.paste(c, (xs[0], y + 4 * SC)); txt(d, (xs[0] + c.width + 4 * SC, y + 16 * SC), f"×{r['s']}", fs, (82, 81, 78), 'en')
            for x, k in [(xs[1], 'tess'), (xs[2], 'greedy'), (xs[3], 'pop')]:
                ok = r[k] == r['gt']; col = (0, 110, 60) if ok else (170, 30, 30)
                txt(d, (x, y + 6 * SC), r[k] if r[k] else '∅', fd, col)
                tag = '✓' if ok else ('✗ valid word' if r[k] in LEX else '✗ non-word')
                txt(d, (x, y + 31 * SC), tag, fs, col, 'en')
            txt(d, (xs[4], y + 6 * SC), r['gt'], fd, (11, 11, 11))
            if i < len(rows) - 1:
                d.line([(0, y + rh - SC), (W, y + rh - SC)], fill=(235, 234, 230), width=1)
            y += rh
    im = im.resize((W // SC * 2, H // SC * 2), Image.LANCZOS)
    im.save(path, resolution=300)


LEX = set()


def main():
    global LEX
    lex = set(pd.read_csv(os.path.join(DATA, 'lexicon.tsv'), sep='\t', keep_default_na=False).word); LEX = lex
    P = pd.read_parquet(os.path.join(RES, f'pop/{key}/preds.parquet'))
    P = P[P.split == 'test'].rename(columns={'VLM greedy': 'greedy', 'PoP (ours)': 'pop'}).fillna('')
    tess = pd.read_csv(os.path.join(DATA, 'tess.csv'), keep_default_na=False).set_index(['wid', 's']).tess
    P['tess'] = [tess.get((a, s), '') for a, s in zip(P.wid, P.s)]
    P = P.sort_values(['wid', 's'])
    g, t, p = P.greedy == P['gt'], P.tess == P['gt'], P['pop'] == P['gt']
    gi = P.greedy.isin(lex)
    used = set()

    def pick(m, k, smin=1, smax=6):
        d = P[m & P.s.between(smin, smax) & ~P['gt'].isin(used) & (P['gt'].str.len() >= 2)].drop_duplicates('gt').head(k)
        used.update(d['gt']); return d.to_dict('records')
    # teaser: VLM gives a VALID wrong word at x3/x4 and PoP is right; first the hardest case (both readers wrong)
    teaser = [('VLM returns a valid but wrong word; PoP recovers the printed word', pick(~g & gi & p & ~t, 2, 3, 4) + pick(~g & gi & p & t, 2, 3, 4))]
    panel(teaser, os.path.join(FIG, 'teaser.pdf'))
    groups = [
        ('(a) VLM returns a valid but wrong word on a sharp crop; Tesseract is right', pick(~g & gi & t & p, 3, 1, 2)),
        ('(b) Both readers wrong; PoP recovers the word from its candidate set', pick(~g & ~t & p, 3, 2, 4)),
        ('(c) VLM right, Tesseract wrong; PoP keeps the VLM reading', pick(g & ~t & p, 2, 3, 4)),
        ('(d) Failures: VLM right, PoP wrong', pick(g & ~p, 3, 1, 4)),
    ]
    panel(groups, os.path.join(FIG, 'qual.pdf'))
    fixed = P[~g & p]; broke = P[g & ~p]
    cats = {}
    for name, m in [('both_right', g & t), ('vlm_only', g & ~t), ('tess_only', ~g & t), ('both_wrong', ~g & ~t)]:
        cats[name] = dict(n=int(m.sum()), pop_correct=float(p[m].mean()))
    stats = dict(n_test=len(P), fixed=int(len(fixed)), fixed_rw=int((~g & p & gi).sum()), broken=int(len(broke)),
                 oracle_two_readers=float((g | t).mean()), pop_acc=float(p.mean()), cats=cats,
                 rows={h: [(r['wid'], int(r['s']), r['gt'], r['tess'], r['greedy'], r['pop']) for r in rs] for h, rs in groups + teaser})
    save_json(stats, os.path.join(RES, f'pop/{key}/qual_stats.json'))
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
