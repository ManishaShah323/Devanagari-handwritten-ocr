import os, random, argparse, unicodedata, torch, torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from lm import CharLM, encode, logprob

ap = argparse.ArgumentParser()
ap.add_argument("--words", default="words_ne.txt")
ap.add_argument("--exclude", nargs="*", default=["my_words", "dev_words"])
ap.add_argument("--epochs", type=int, default=80)
ap.add_argument("--out", default="lm.pt")
a = ap.parse_args()
nfc = lambda s: unicodedata.normalize("NFC", s)

banned = set()
for d in a.exclude:
    if os.path.isdir(d):
        for f in os.listdir(d):
            if f.lower().endswith((".png", ".jpg", ".jpeg")):
                banned.add(nfc(os.path.splitext(f)[0]))
words = []
for line in open(a.words, encoding="utf-8"):
    w = nfc(line.strip().replace("।", ""))
    if w and w not in banned and w not in words:
        words.append(w)
print(f"{len(words)} words kept; {len(banned)} test/dev words excluded")

random.seed(0)
random.shuffle(words)
nval = max(50, len(words) // 10)
val, train = words[:nval], words[nval:]
chars = sorted({c for w in train for c in w})
c2i = {c: i + 4 for i, c in enumerate(chars)}
V = len(chars) + 4

def batches(ws, bs, shuffle):
    ws = ws[:]
    if shuffle: random.shuffle(ws)
    for i in range(0, len(ws), bs):
        seqs = [torch.tensor(encode(w, c2i)) for w in ws[i:i + bs]]
        x = pad_sequence(seqs, batch_first=True)
        yield x[:, :-1], x[:, 1:]

model = CharLM(V)
opt = torch.optim.Adam(model.parameters(), lr=2e-3)
lossf = nn.CrossEntropyLoss(ignore_index=0)
best, bad = 1e9, 0
for ep in range(1, a.epochs + 1):
    model.train(); tl = n = 0
    for x, y in batches(train, 64, True):
        opt.zero_grad()
        loss = lossf(model(x).reshape(-1, V), y.reshape(-1))
        loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5); opt.step()
        tl += loss.item(); n += 1
    model.eval(); vl = m = 0
    with torch.no_grad():
        for x, y in batches(val, 64, False):
            vl += lossf(model(x).reshape(-1, V), y.reshape(-1)).item(); m += 1
    vl /= m
    print(f"epoch {ep:3d}  train {tl/n:.3f}  val {vl:.3f}  perplexity {2.718281828**vl:.2f}")
    if vl < best:
        best, bad = vl, 0
        torch.save({"model": model.state_dict(), "chars": chars}, a.out)
    else:
        bad += 1
        if bad >= 10:
            print("early stop"); break

print(f"best val loss {best:.3f} saved to {a.out}")
from lm import load_lm
m, c2i2 = load_lm(a.out)
print("\nsanity check (higher = more Nepali-like):")
for w in ["दाल", "छाल", "पैसा", "पैमा", "नेपाल", "नैपाल"]:
    print(f"  {w}: {logprob(m, c2i2, w):.2f}")
