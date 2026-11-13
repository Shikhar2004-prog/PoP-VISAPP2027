"""Shared helpers: paths, NFC normalisation, akshara segmentation, metrics primitives."""
import os, re, unicodedata, json
import numpy as np

ROOT = '/storage/shikhar/visapp_pop'
RAW = '/storage/shikhar/Hindi_OCR_Verification/data/mozhi_raw'
DATA = os.path.join(ROOT, 'data')
RES = os.path.join(ROOT, 'results')
FACTORS = [1, 2, 3, 4, 6]
SEED = 2027

DEV_LETTER = re.compile(r'[अ-हक़-ॡॲ-ॿ]')
DEV_ONLY = re.compile(r'^[ऀ-ॣ०-ॿ‌‍]+$')


def nfc(s):
    s = unicodedata.normalize('NFC', str(s)).strip()
    return s.replace('‌', '').replace('‍', '')


VIRAMA = '्'
NUKTA = '़'


def is_dep(ch):
    """Dependent sign: matra, anusvara, candrabindu, visarga, nukta, virama."""
    o = ord(ch)
    return (0x0900 <= o <= 0x0903) or (0x093A <= o <= 0x094F) or (0x0951 <= o <= 0x0957) or (0x0962 <= o <= 0x0963)


def aksharas(w):
    """Split a Devanagari string into orthographic syllables (aksharas): C(+virama C)* + dependent signs."""
    out = []
    for ch in w:
        if out and (is_dep(ch) or (out[-1].endswith(VIRAMA) and not is_dep(ch))):
            out[-1] += ch
        else:
            out.append(ch)
    return out


def lev(a, b):
    """Levenshtein distance between two sequences."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return max(la, lb)
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        ai = a[i - 1]
        for j in range(1, lb + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ai != b[j - 1]))
        prev = cur
    return prev[lb]


def align_ops(a, b):
    """Return list of (src_unit, dst_unit) edit pairs from Levenshtein alignment ('' = eps); matches included as (x,x)."""
    la, lb = len(a), len(b)
    D = np.zeros((la + 1, lb + 1), int)
    D[:, 0] = np.arange(la + 1); D[0, :] = np.arange(lb + 1)
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    i, j, ops = la, lb, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            ops.append((a[i - 1], b[j - 1])); i -= 1; j -= 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            ops.append((a[i - 1], '')); i -= 1
        else:
            ops.append(('', b[j - 1])); j -= 1
    return ops[::-1]


def cer(h, r):
    return lev(h, r) / max(1, len(r))


def load_json(p):
    with open(p) as f:
        return json.load(f)


def save_json(o, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w') as f:
        json.dump(o, f, indent=1, ensure_ascii=False)
