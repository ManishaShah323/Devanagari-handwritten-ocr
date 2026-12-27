import os, unicodedata as u
from PIL import Image, ImageDraw, ImageFont

FONTS = {"Mukta": "fonts_test/Mukta-Regular.ttf",
         "Laila": "fonts_test/Laila-Regular.ttf",
         "Amita": "fonts_test/Amita-Regular.ttf"}
SETS = {"seen": "conj_seen.txt", "unseen": "conj_unseen.txt"}

def words(f):
    return [u.normalize("NFC", l.strip()) for l in open(f, encoding="utf-8") if l.strip()]

def render(text, path):
    try:
        font = ImageFont.truetype(path, 60, layout_engine=ImageFont.Layout.RAQM)
        kw = {"language": "ne"}
    except Exception:
        font = ImageFont.truetype(path, 60)
        kw = {}
    l, t, r, b = font.getbbox(text, **kw)
    pad = 12
    img = Image.new("RGB", (r - l + 2 * pad, b - t + 2 * pad), (255, 255, 255))
    ImageDraw.Draw(img).text((pad - l, pad - t), text, font=font, fill=(0, 0, 0), **kw)
    return img

for sname, f in SETS.items():
    ws = words(f)
    for fname, fpath in FONTS.items():
        out = f"conj_test/{sname}_{fname}"
        os.makedirs(out, exist_ok=True)
        for w in ws:
            render(w, fpath).save(f"{out}/{w}.png")
        print(out, len(ws), "images")
