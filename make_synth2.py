"""Generate synthetic Nepali word images (handwriting-like) for pretraining.

Usage:
    python make_synth.py --n 20000 --out synth_data
Put extra .ttf/.otf fonts (ideally handwriting-style Devanagari) in a folder named 'fonts'.
"""
import argparse, glob, os, random, unicodedata
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

WORDS = """
नेपाल काठमाडौं पोखरा ललितपुर भक्तपुर चितवन विराटनगर धरान जनकपुर बुटवल
पानी घर आमा बुबा दाजु दिदी भाइ बहिनी छोरा छोरी
साथी मान्छे केटा केटी बाबु हजुरबुवा हजुरआमा गाउँ सहर बजार
स्कुल विद्यालय कलेज विश्वविद्यालय किताब कापी कलम शिक्षक विद्यार्थी कक्षा
परीक्षा खाना चिया दूध भात दाल तरकारी रोटी फलफूल स्याउ
केरा आँप सुन्तला अनार अदुवा लसुन प्याज नुन चिनी तेल
पहाड हिमाल नदी जंगल रुख फूल घाम हावा आकाश बादल
वर्षा हिउँ जमिन माटो ढुङ्गा बाटो पुल समय दिन रात
बिहान साँझ हप्ता महिना वर्ष आज भोलि हिजो अहिले काम
पैसा यात्रा सरकार नागरिक नियम कानुन अधिकार स्वास्थ्य अस्पताल औषधि
डाक्टर नर्स प्रश्न उत्तर भाषा शब्द अक्षर कथा कविता गीत
नाच खेल फुटबल क्रिकेट मन हात खुट्टा आँखा कान नाक
मुख टाउको दाँत हृदय रातो निलो हरियो पहेँलो कालो सेतो
ठूलो सानो राम्रो नराम्रो नयाँ पुरानो धेरै थोरै पढ्नु लेख्नु
खानु पिउनु जानु आउनु हेर्नु सुन्नु बोल्नु सोच्नु सिक्नु सिकाउनु
मेरो तिम्रो हाम्रो उनको यो त्यो कहाँ कसरी किन धन्यवाद
नमस्ते स्वागत माफ शान्ति स्वतन्त्रता लोकतन्त्र संविधान राष्ट्र जनता समाज
संस्कृति परम्परा धर्म मन्दिर विज्ञान प्रविधि कम्प्युटर इन्टरनेट मोबाइल बिजुली
सडक गाडी साइकल जहाज रोग दुःख सुख प्रेम माया विश्वास
आशा सपना ज्ञान क्षेत्र सम्बन्ध कृषि द्वन्द्व ट्रक प्लास्टिक स्थान
विश्व व्यक्ति सम्पत्ति अनुभव उद्देश्य मन्त्री प्रधानमन्त्री न्यायालय प्रतिनिधि सहयोग
श्रीमान मनिषा रोशन सुनिता रमेश सीता राम कृष्ण गणेश बिन्दु
सुरेश अनिल प्रकाश सविता पूजा सन्तोष
"""

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20000)
ap.add_argument("--out", default="synth_data")
ap.add_argument("--fonts", default="fonts")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--words", default="")
ap.add_argument("--exclude", default="my_words")
args = ap.parse_args()
random.seed(args.seed)
np.random.seed(args.seed)

SYSTEM = [
    "/System/Library/Fonts/Supplemental/DevanagariMT.ttc",
    "/System/Library/Fonts/Supplemental/Devanagari Sangam MN.ttc",
    "/System/Library/Fonts/Kohinoor.ttc",
    "/System/Library/Fonts/ITFDevanagari.ttc",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
]
cands = [p for p in SYSTEM if os.path.exists(p)]
for ext in ("ttf", "otf", "ttc"):
    cands += glob.glob(os.path.join(args.fonts, "**", "*." + ext), recursive=True)


def has_devanagari(path):
    try:
        f = ImageFont.truetype(path, 60, layout_engine=ImageFont.Layout.RAQM)

        def draw(t):
            im = Image.new("L", (400, 140), 255)
            ImageDraw.Draw(im).text((10, 10), t, font=f, fill=0, language="ne")
            return im.tobytes()

        a, b = draw("कखग"), draw("\ue000\ue001\ue002")
        return a != b and a != Image.new("L", (400, 140), 255).tobytes()
    except Exception:
        return False


fonts = [p for p in cands if has_devanagari(p)]
print("usable fonts:", len(fonts))
for p in fonts:
    print("  ", p)
if not fonts:
    raise SystemExit("No Devanagari fonts found. Put .ttf files in the 'fonts' folder.")

base = WORDS.split()
_a = ap.parse_args()
if _a.words:
    base += [w.strip() for w in open(_a.words, encoding="utf-8") if w.strip()]
if _a.exclude:
    import unicodedata as _u
    _t = {_u.normalize("NFC", os.path.basename(f)[:-4].split("_")[0]) for f in glob.glob(_a.exclude + "/*.png")}
    base = [w for w in base if _u.normalize("NFC", w) not in _t]
base = list(dict.fromkeys(base))
print("word list size:", len(base))
base = [unicodedata.normalize("NFC", w) for w in base]
SUFFIX = ["हरू", "मा", "को", "ले", "लाई", "बाट"]


def pick_word():
    w = random.choice(base)
    if random.random() < 0.3:
        w += random.choice(SUFFIX)
    return w


def render(text):
    path = random.choice(fonts)
    size = random.randint(70, 120)
    font = ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.RAQM)
    l, t, r, b = font.getbbox(text, language="ne")
    w, h = r - l, b - t
    pad = random.randint(15, 45)
    W, H = w + 2 * pad, h + 2 * pad
    bg = random.randint(205, 255)
    img = Image.new("L", (W, H), bg)
    ink = random.randint(0, 70)
    ImageDraw.Draw(img).text((pad - l, pad - t), text, font=font, fill=ink, language="ne")
    # slant (shear) and rotation
    shear = random.uniform(-0.25, 0.25)
    img = img.transform(img.size, Image.AFFINE, (1, shear, -shear * H / 2, 0, 1, 0),
                        resample=Image.BILINEAR, fillcolor=bg)
    img = img.rotate(random.uniform(-4, 4), resample=Image.BILINEAR, expand=True, fillcolor=bg)
    # aspect jitter
    s = random.uniform(0.8, 1.2)
    img = img.resize((max(16, int(img.size[0] * s)), img.size[1]), Image.BILINEAR)
    # thicker strokes (pen-like) sometimes
    if random.random() < 0.5:
        img = img.filter(ImageFilter.MinFilter(3 if img.size[1] < 220 else 5))
    # blur
    if random.random() < 0.6:
        img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.4)))
    # shrink to realistic size
    scale = random.uniform(0.35, 0.8)
    img = img.resize((max(16, int(img.size[0] * scale)), max(16, int(img.size[1] * scale))),
                     Image.BILINEAR)
    # noise
    arr = np.array(img).astype(np.float32)
    arr += np.random.normal(0, random.uniform(0, 8), arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
with open(os.path.join(args.out, "labels.tsv"), "w", encoding="utf-8") as f:
    for i in range(args.n):
        text = pick_word()
        img = render(text)
        name = f"{i:06d}.png"
        img.save(os.path.join(args.out, "images", name))
        f.write(f"{name}\t{text}\n")
        if (i + 1) % 2000 == 0:
            print(i + 1, "done", flush=True)
print("saved", args.n, "images to", args.out)
