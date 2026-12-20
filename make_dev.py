import os, numpy as np
from PIL import Image, ImageFilter

SENT = [
    ("sentence/sentence0.png", ["मेरो", "नाम", "मनिषा", "हो"]),
    ("sentence/sentence1.png", ["कालो", "मोटो", "कलम"]),
    ("sentence/sentence2.png", ["सादा", "सेतो", "कागज"]),
    ("sentence/sentence3.png", ["म", "भात", "खान्छु"]),
    ("sentence/sentence4.png", ["आज", "बत्ती", "छैन"]),
]

def ink_mask(img):
    g = img.convert("L")
    a = np.asarray(g, dtype=np.float32)
    bg = np.asarray(g.filter(ImageFilter.GaussianBlur(25)), dtype=np.float32)
    d = bg - a
    return d > max(25.0, 0.5 * np.percentile(d, 99.5))

def runs(cols, gap):
    out, s, last = [], None, None
    for x, c in enumerate(cols):
        if c:
            if s is None: s = x
            last = x
        elif s is not None and x - last > gap:
            out.append([s, last]); s = None
    if s is not None: out.append([s, last])
    return out

def split(img):
    m = ink_mask(img); h = m.shape[0]
    cols = m.sum(0) > 0
    segs = [s for s in runs(cols, int(0.17 * h)) if s[1] - s[0] > 0.17 * h]
    if segs:
        a, b = segs[-1]
        sub = runs(cols[a:b + 1], int(0.03 * h))
        if len(sub) >= 2 and sub[-1][1] - sub[-1][0] < 0.12 * h:
            segs[-1][1] = a + sub[-2][1]
    return segs

os.makedirs("dev_words", exist_ok=True)
n = 0
for path, labels in SENT:
    img = Image.open(path).convert("RGB")
    segs = split(img)
    if len(segs) != len(labels):
        print("गडबड:", path, "भेटिए", len(segs), "चाहिएको", len(labels)); continue
    for (a, b), w in zip(segs, labels):
        img.crop((max(0, a - 8), 0, min(img.width, b + 9), img.height)).save(f"dev_words/{w}.png")
        n += 1
print(n, "शब्द dev_words/ मा सेभ भए")
