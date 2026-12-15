import argparse, os, glob, unicodedata
import numpy as np
import torch
from PIL import Image, ImageFilter
from train_crnn import CRNN, decode, edit_distance

ap = argparse.ArgumentParser()
ap.add_argument("inputs", nargs="+")
ap.add_argument("--rot", type=int, default=0, help="rotate counter-clockwise: 0/90/180/270")
ap.add_argument("--ckpt", default="crnn_best.pt")
ap.add_argument("--thr", type=float, default=0.35, help="ink threshold 0-1 (lower = thinner strokes)")
ap.add_argument("--thick", type=int, default=-1, help="thickening kernel: -1 auto (old behaviour), 0 none, 3 or 5")
ap.add_argument("--pad", type=float, default=0.2, help="white margin as a fraction of word height")
ap.add_argument("--debug", default="debug", help="folder for processed images")
ap.add_argument("--sweep", action="store_true", help="try several preprocessing settings and print a table")
args = ap.parse_args()

ck = torch.load(args.ckpt, map_location="cpu")
chars = ck["chars"]
i2c = {i + 1: c for i, c in enumerate(chars)}
model = CRNN(len(chars) + 1)
model.load_state_dict(ck["model"])
model.eval()


def prep(path, thr, thick, pad_frac):
    img = Image.open(path).convert("RGB")
    if args.rot:
        img = img.rotate(args.rot, expand=True)
    a = np.array(img.split()[0]).astype(np.float32)  # red channel: red lines turn bright
    lo, hi = np.percentile(a, 1), np.percentile(a, 90)
    a = np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)
    a = np.clip((a - thr) / 0.3, 0, 1)
    ys, xs = np.where(a < 0.5)
    if pad_frac >= 0 and len(ys) > 20:  # --pad -1 = keep the whole image, no auto-crop
        bh = ys.max() - ys.min() + 1
        pad = max(6, int(pad_frac * bh))
        a = np.pad(a, pad, constant_values=1.0)
        a = a[ys.min():ys.max() + 2 * pad + 1, xs.min():xs.max() + 2 * pad + 1]
    im = Image.fromarray((a * 255).astype(np.uint8))
    k = thick
    if thick == -1:
        k = 5 if im.size[1] > 200 else 3
    if k >= 3:
        im = im.filter(ImageFilter.MinFilter(k))
    return im


def to_tensor(im, H=64, max_w=384):
    w, h = im.size
    nw = min(max_w, max(16, round(w * H / h)))
    im = im.resize((nw, H))
    x = torch.from_numpy(np.array(im)).float().unsqueeze(0).unsqueeze(0) / 255
    return (x - 0.5) / 0.5


paths = []
for a in args.inputs:
    if os.path.isdir(a):
        for ext in ("png", "jpg", "jpeg"):
            paths += glob.glob(os.path.join(a, "*." + ext))
    else:
        paths.append(a)
paths.sort()


def run(thr, thick, pad, debug_dir=None, show=True):
    errs = chars_n = right = n = 0
    with torch.no_grad():
        for p in paths:
            im = prep(p, thr, thick, pad)
            name = os.path.splitext(os.path.basename(p))[0]
            if debug_dir:
                os.makedirs(debug_dir, exist_ok=True)
                im.save(os.path.join(debug_dir, name + ".png"))
            pred = decode(model(to_tensor(im)), i2c)[0]
            truth = unicodedata.normalize("NFC", name.split("_")[0])
            ok = pred == truth
            if show:
                print(f"{'OK ' if ok else 'ERR'} file: {os.path.basename(p)}  pred: {pred}")
            errs += edit_distance(pred, truth)
            chars_n += len(truth)
            right += ok
            n += 1
    return errs / max(chars_n, 1), right / max(n, 1), n


if args.sweep:
    rows = []
    for thr in (0.35, 0.25, 0.15):
        for thick in (3, 0):
            for pad in (0.2, 0.4):
                cer, ex, n = run(thr, thick, pad, show=False)
                rows.append((cer, ex, thr, thick, pad))
                print(f"thr {thr}  thick {thick}  pad {pad}  CER {cer:.3f}  exact {ex:.3f}", flush=True)
    rows.sort()
    print(f"\nbest 3 of {len(rows)} on {n} images:")
    for cer, ex, thr, thick, pad in rows[:3]:
        print(f"  --thr {thr} --thick {thick} --pad {pad}   CER {cer:.3f}  exact {ex:.3f}")
    print("(settings were chosen on these same images, so the best number is optimistic)")
else:
    cer, ex, n = run(args.thr, args.thick, args.pad, debug_dir=args.debug)
    print(f"\n{n} images  CER {cer:.3f}  exact-match {ex:.3f}")
    print("(meaningful only if file names are the true words)")
