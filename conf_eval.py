"""How useful is the model's confidence? Run on the test words and print a coverage / accuracy table.
Usage: python conf_eval.py [folder] [checkpoint-name]
Default: my_words with the fine-tuned model."""
import glob, os, sys, unicodedata
from PIL import Image
import app_v3 as A

folder = sys.argv[1] if len(sys.argv) > 1 else "my_words"
name = sys.argv[2] if len(sys.argv) > 2 else "Fine-tuned on own words"
thr_ink = 0.25


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[len(b)]


model, i2c = A.load(name)
rows = []
for f in sorted(glob.glob(os.path.join(folder, "*.png"))):
    truth = unicodedata.normalize("NFC", os.path.splitext(os.path.basename(f))[0].split("_")[0])
    im = A.prep(Image.open(f), thr_ink)
    pred, top, conf = A.read_part(model, i2c, im)
    rows.append((truth, pred, conf, pred == truth, edit_distance(pred, truth), len(truth)))

n = len(rows)
print(f"{name}: {n} words in {folder}")
print(f"overall: exact {sum(r[3] for r in rows) / n:.3f}, CER {sum(r[4] for r in rows) / sum(r[5] for r in rows):.3f}")
print("\nthreshold | words answered | accuracy on answered | CER on answered")
for t in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    acc = [r for r in rows if r[2] >= t]
    if not acc:
        print(f"  {t:.1f}     | 0 of {n}")
        continue
    ex = sum(r[3] for r in acc) / len(acc)
    cer = sum(r[4] for r in acc) / sum(r[5] for r in acc)
    print(f"  {t:.1f}     | {len(acc):3d} of {n} ({len(acc) / n:4.0%}) | {ex:5.1%} | {cer:.3f}")

# AUROC: chance that a correct word has higher confidence than a wrong word
pos = [r[2] for r in rows if r[3]]
neg = [r[2] for r in rows if not r[3]]
if pos and neg:
    wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    print(f"\nAUROC (correct vs wrong by confidence): {wins / (len(pos) * len(neg)):.2f}  (0.5 = no better than chance)")
print("\nword by word (truth | prediction | confidence):")
for r in sorted(rows, key=lambda r: -r[2]):
    print(f"  {'OK ' if r[3] else 'ERR'} {r[0]} | {r[1]} | {r[2]:.2f}")
