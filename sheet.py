import os, re, sys
from PIL import Image, ImageDraw, ImageFont
folder = sys.argv[1]
key = lambda f: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", f)]
files = sorted((f for f in os.listdir(folder) if f.lower().endswith(".png")), key=key)
font = ImageFont.load_default(size=28)
cols, cw, ch = 4, 420, 150
rows = (len(files) + cols - 1) // cols
sheet = Image.new("RGB", (cols * cw, rows * ch), "white")
d = ImageDraw.Draw(sheet)
for i, f in enumerate(files):
    im = Image.open(os.path.join(folder, f)).convert("RGB")
    size = im.size
    im.thumbnail((cw - 20, ch - 50))
    x, y = (i % cols) * cw, (i // cols) * ch
    d.text((x + 10, y + 5), f"{f}  {size}", fill="red", font=font)
    sheet.paste(im, (x + 10, y + 40))
sheet.save("sheet.png")
print(len(files), "images -> sheet.png")
