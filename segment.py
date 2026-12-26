"""Split a cleaned line image into word images using the white gaps between words.
Pure numpy + PIL. Input: PIL 'L' image where ink is dark (the output of prep())."""
import numpy as np
from PIL import Image


def _runs(has):
    xs = np.where(has)[0]
    if len(xs) == 0:
        return []
    runs, s, p = [], int(xs[0]), int(xs[0])
    for x in xs[1:]:
        x = int(x)
        if x != p + 1:
            runs.append([s, p + 1])
            s = x
        p = x
    runs.append([s, p + 1])
    return runs


def segment_words(im, gap_frac=0.7):
    """Return a list of (box, crop); box = (x0, y0, x1, y1) in image pixels.
    A white gap wider than gap_frac * (typical letter height) starts a new word.
    A thin stand-alone mark such as the sentence-end danda is dropped."""
    a = 255 - np.array(im.convert("L")).astype(np.int32)
    ink = a > 100
    rows = np.where(ink.sum(1) >= 1)[0]
    if len(rows) == 0:
        return []
    th_all = int(rows[-1]) - int(rows[0]) + 1
    has = ink.sum(0) >= max(1, int(0.03 * th_all))
    runs = _runs(has)
    if not runs:
        return []
    # typical letter height = median vertical extent of the ink runs
    hs = []
    for x0, x1 in runs:
        rr = np.where(ink[:, x0:x1].sum(1) >= 1)[0]
        hs.append(int(rr[-1]) - int(rr[0]) + 1)
    th = max(8, float(np.median(hs)))
    gap = gap_frac * th
    # drop thin stand-alone marks (danda): narrow run with a clear gap before it
    keep = []
    for i, (x0, x1) in enumerate(runs):
        gprev = x0 - runs[i - 1][1] if i > 0 else 1e9
        gnext = runs[i + 1][0] - x1 if i + 1 < len(runs) else 1e9
        narrow = (x1 - x0) < 0.3 * th
        if narrow and gprev >= 0.25 * th and gnext >= 0.25 * th:
            continue
        keep.append([x0, x1])
    if not keep:
        return []
    words = [keep[0]]
    for r in keep[1:]:
        if r[0] - words[-1][1] < gap:
            words[-1][1] = r[1]
        else:
            words.append(r)
    out = []
    for x0, x1 in words:
        rr = np.where(ink[:, x0:x1].sum(1) >= 1)[0]
        y0, y1 = int(rr[0]), int(rr[-1]) + 1
        m = int(0.2 * th)
        bx0, bx1 = max(0, x0 - m), min(im.size[0], x1 + m)
        by0, by1 = max(0, y0 - m), min(im.size[1], y1 + m)
        out.append(((bx0, by0, bx1, by1), im.crop((bx0, by0, bx1, by1))))
    return out
