"""Does the LSTM language model help? Re-rank the CRNN's top-3 beam candidates.
score = log(CRNN probability) + lam * LM log-probability. lam is chosen on dev, then shown on test."""
import glob, math, os, unicodedata
from PIL import Image
import app_v3 as A
from lm import load_lm, logprob

NAME = "Fine-tuned on own words"
LAMS = [0, 0.5, 1, 2, 3, 5, 8, 12]


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[len(b)]


model, i2c = A.load(NAME)
lm, c2i = load_lm("lm.pt")
_lm_cache = {}


def lmscore(w):
    if w not in _lm_cache:
        _lm_cache[w] = logprob(lm, c2i, w) / (len(w) + 1)   # per-letter score, removes the length bias
    return _lm_cache[w]


def collect(folder):
    rows = []
    for f in sorted(glob.glob(os.path.join(folder, "*.png"))):
        truth = unicodedata.normalize("NFC", os.path.splitext(os.path.basename(f))[0].split("_")[0])
        im = A.prep(Image.open(f), 0.25)
        greedy, top, conf = A.read_part(model, i2c, im)
        rows.append((truth, greedy, top))
    return rows


def pick(greedy, top, lam):
    if not top:
        return greedy
    return max(top, key=lambda t: math.log(max(t[1], 1e-9)) + lam * lmscore(t[0]))[0]


def score(rows, lam):
    preds = [pick(g, t, lam) for _, g, t in rows]
    exact = sum(p == r[0] for p, r in zip(preds, rows)) / len(rows)
    cer = sum(edit_distance(p, r[0]) for p, r in zip(preds, rows)) / sum(len(r[0]) for r in rows)
    return exact, cer, preds


dev, test = collect("dev_words"), collect("my_words")
g_dev = sum(r[1] == r[0] for r in dev) / len(dev)
g_test = sum(r[1] == r[0] for r in test) / len(test)
print(f"plain greedy CRNN (no language model): dev exact {g_dev:.3f}, test exact {g_test:.3f}\n")
print("lambda | dev exact | dev CER | test exact | test CER   (lambda 0 = best beam candidate only)")
res = {}
for lam in LAMS:
    de, dc, _ = score(dev, lam)
    te, tc, tp = score(test, lam)
    res[lam] = (de, dc, te, tc, tp)
    print(f"  {lam:<5} |  {de:.3f}    | {dc:.3f}   |  {te:.3f}     | {tc:.3f}")

best = max(LAMS, key=lambda l: (res[l][0], -res[l][1], -l))
print(f"\nlambda chosen on DEV only: {best}")
print(f"test with that lambda: exact {res[best][2]:.3f}, CER {res[best][3]:.3f}")
print(f"(for comparison, lambda 0 on test: exact {res[0][2]:.3f}, CER {res[0][3]:.3f})")
print("\nwords on test that the language model changed (truth | before -> after):")
for (truth, greedy, top), p in zip(test, res[best][4]):
    if p != greedy:
        print(f"  {'FIXED ' if p == truth else ('BROKE ' if greedy == truth else 'other ')} {truth} | {greedy} -> {p}")
