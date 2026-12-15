import os, sys
import numpy as np
from PIL import Image

src, outdir = sys.argv[1], sys.argv[2]
os.makedirs(outdir, exist_ok=True)
img = Image.open(src).convert("RGB")
a = np.array(img.split()[0]).astype(np.float32)
lo, hi = np.percentile(a, 1), np.percentile(a, 90)
a = np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)
ink = a < 0.5
H, W = ink.shape
cols = ink.sum(0) > 0
min_gap = max(12, int(0.15 * H))
runs, start = [], None
for x in range(W):
    if cols[x] and start is None:
        start = x
    if not cols[x] and start is not None:
        runs.append([start, x - 1]); start = None
if start is not None:
    runs.append([start, W - 1])
merged = [runs[0]]
for s, e in runs[1:]:
    if s - merged[-1][1] < min_gap:
        merged[-1][1] = e
    else:
        merged.append([s, e])
print("words found:", len(merged))
for i, (s, e) in enumerate(merged, 1):
    ys = np.where(ink[:, s:e + 1].any(1))[0]
    pad = 12
    box = (max(0, s - pad), max(0, int(ys.min()) - pad), min(W, e + pad + 1), min(H, int(ys.max()) + pad + 1))
    img.crop(box).save(os.path.join(outdir, f"{i}.png"))
