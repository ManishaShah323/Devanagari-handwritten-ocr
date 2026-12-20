import cv2, numpy as np, os, sys

COLS = [
 ["फूल","रूख","आकाश","बादल","हावा","आगो","चिया","रोटी","फल","स्याउ","केरा","आँप","अन्न","मासु","तेल","नुन","चिनी","दही","भाइ","जहाज","पुल"],
 ["दाइ","साथी","गुरु","छात्र","कक्षा","पुस्तक","अक्षर","शब्द","वाक्य","कथा","कविता","गीत","चित्र","खेल","बल","मैदान","सडक","गाडी","साइकल","रेल","बाटो","ढोका"],
 ["झ्याल","कोठा","भान्सा","छाना","भित्ता","कुर्सी","टेबल","झोला","जुत्ता","टोपी","लुगा","घडी","चश्मा",None,"मोबाइल","बिजुली","पत्रिका","अस्पताल","डाक्टर","औषधि","रोग","खुसी"],
 ["बाघ","माया","सपना","आशा","शान्ति","स्वतन्त्र","राष्ट्र","संसार","मन्दिर","पूजा","चाड","दशैं","तिहार","भालु","हिउँ","घाम","वर्षा","चरा","गाई","कुकुर","बिरालो",None,"घोडा","माछा","मौरी"],
]

def main(src, out):
    full = cv2.imread(src)
    W = 1200.0
    s = W / full.shape[1]
    im = cv2.resize(full, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    d = cv2.GaussianBlur(g, (0, 0), 20) - g
    m = (d > max(25, 0.5 * np.percentile(d, 99.7))).astype(np.uint8) * 255
    H = m.shape[0]
    m[:int(H*.125)] = 0; m[int(H*.92):] = 0; m[:, :40] = 0; m[:, 1040:] = 0
    dl = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dl)
    boxes = [list(st[i][:4]) for i in range(1, n) if st[i][4] > 60]
    big = [b for b in boxes if (b[2] > 45 or b[3] > 30) and b[3] >= 15]
    small = [b for b in boxes if not ((b[2] > 45 or b[3] > 30) and b[3] >= 15)]
    for x, y, w, h in small:
        best, bg = None, 999
        for b in big:
            bx, by, bw, bh = b
            if x >= bx - 5 and x + w <= bx + bw + 5:
                gap = max(by - (y + h), y - (by + bh))
                if gap < bg: best, bg = b, gap
        if best is not None and bg < 12:
            bx, by, bw, bh = best
            x0, y0 = min(bx, x), min(by, y)
            x1, y1 = max(bx + bw, x + w), max(by + bh, y + h)
            best[:] = [x0, y0, x1 - x0, y1 - y0]
    xs = np.array([b[0] + b[2] / 2 for b in big], dtype=np.float32).reshape(-1, 1)
    _, l, c = cv2.kmeans(xs, 4, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, .1), 5, cv2.KMEANS_PP_CENTERS)
    order = np.argsort(c.ravel())
    os.makedirs(out, exist_ok=True)
    total = 0
    for k, ci in enumerate(order):
        col = sorted([b for b, li in zip(big, l.ravel()) if li == ci], key=lambda b: b[1])
        if len(col) != len(COLS[k]):
            print(f"गडबड: स्तम्भ {k+1} मा {len(col)} बक्स भेटिए, {len(COLS[k])} चाहिएको"); continue
        for (x, y, w, h), word in zip(col, COLS[k]):
            if word is None: continue
            p = 6
            x0, y0 = max(0, int((x - p) / s)), max(0, int((y - p) / s))
            x1, y1 = int((x + w + p) / s), int((y + h + p) / s)
            cv2.imwrite(os.path.join(out, word + ".png"), full[y0:y1, x0:x1]); total += 1
    print(total, "शब्द", out, "मा सेभ भए")

main(sys.argv[1], sys.argv[2])
