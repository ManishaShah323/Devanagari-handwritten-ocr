import sys, glob, os, subprocess, tempfile, unicodedata
import numpy as np
from PIL import Image

def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[-1]

def clean(img, thr=0.25):
    # same cleaning idea as predict.py: red channel, contrast stretch, soft threshold
    rgb = img.convert("RGB")
    a = np.array(rgb.split()[0]).astype(np.float32)
    lo, hi = np.percentile(a, 1), np.percentile(a, 90)
    a = np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)
    a = np.clip((a - thr) / 0.3, 0, 1)
    return Image.fromarray((a * 255).astype(np.uint8))

def ocr(img, lang, psm):
    w, h = img.size
    scale = max(1, 100 // h + 1)          # make height at least ~100 px
    img = img.resize((w * scale, h * scale), Image.LANCZOS)
    img = Image.fromarray(np.pad(np.array(img), 30, constant_values=255))
    with tempfile.TemporaryDirectory() as t:
        p = os.path.join(t, "x.png"); img.save(p)
        r = subprocess.run(["tesseract", p, "stdout", "-l", lang, "--psm", str(psm)],
                           capture_output=True, text=True)
    return unicodedata.normalize("NFC", r.stdout.strip().replace("\n", " "))

lang = sys.argv[1] if len(sys.argv) > 1 else "nep"
files = sorted(glob.glob("my_words/*.png"))
for mode in ["raw", "clean"]:
    err = tot = ok = 0
    print(f"\n=== Tesseract lang={lang} psm=8 input={mode} ===")
    for f in files:
        gt = unicodedata.normalize("NFC", os.path.basename(f)[:-4].split("_")[0])
        img = Image.open(f)
        img = img.convert("L") if mode == "raw" else clean(img)
        pr = ocr(img, lang, 8)
        err += edit_distance(pr, gt); tot += len(gt); ok += (pr == gt)
        print(f"{os.path.basename(f):18s} GT={gt}  PRED={pr}")
    print(f"CER {err/tot:.3f}  exact {ok/len(files):.3f} ({ok}/{len(files)})")
