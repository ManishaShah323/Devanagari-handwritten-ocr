import os, unicodedata as u
from PIL import Image, ImageDraw, ImageFont
n = lambda s: u.normalize("NFC", s.strip())
W = """घर पानी किताब कलम फूल आमा दाजु दिदी चरा माछा रुख पात हात नाक कान सहर बाटो नदी जमिन आकाश तारा घाम हावा बादल पसल भात तरकारी दूध चिया रोटी नुन तेल चाबी ताला टेबल झोला टोपी कपडा लुगा सपना रात दिन बिहान समय केटा केटी छोरा छोरी बाबु सीता हरि गीता मन धन बल फल जल नल खेत बाली दाना गाई कुकुर बिरालो घोडा परेवा बाघ भालु लामो छोटो ठुलो सानो राम्रो नरम कडा रातो कालो सेतो हरियो""".split()
seen = set()
for f in ["words_ne.txt", "words_train.txt"]:
    seen |= {n(l) for l in open(f, encoding="utf-8") if l.strip()}
ws = [n(w) for w in dict.fromkeys(W) if n(w) not in seen]
print("control words (unseen, no conjunct):", len(ws))
FONTS = {"Mukta": "fonts_test/Mukta-Regular.ttf", "Laila": "fonts_test/Laila-Regular.ttf", "Amita": "fonts_test/Amita-Regular.ttf"}
def render(text, path):
    font = ImageFont.truetype(path, 60, layout_engine=ImageFont.Layout.RAQM)
    l, t, r, b = font.getbbox(text, language="ne")
    img = Image.new("RGB", (r - l + 24, b - t + 24), (255, 255, 255))
    ImageDraw.Draw(img).text((12 - l, 12 - t), text, font=font, fill=(0, 0, 0), language="ne")
    return img
for fn, fp in FONTS.items():
    out = f"conj_test/ctrl_{fn}"
    os.makedirs(out, exist_ok=True)
    for w in ws:
        render(w, fp).save(f"{out}/{w}.png")
