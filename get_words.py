import re, time, glob, os, collections, unicodedata
import requests, torch

chars = set(torch.load("crnn_best_synth.pt", map_location="cpu")["chars"])
test = {unicodedata.normalize("NFC", os.path.basename(f)[:-4].split("_")[0])
        for f in glob.glob("my_words/*.png")}
H = {"User-Agent": "thesis-research/0.1 (student project, Softwarica College)"}
cnt = collections.Counter()
ok = 0
for i in range(40):
    try:
        r = requests.get("https://ne.wikipedia.org/w/api.php", headers=H, timeout=30, params=dict(
            action="query", format="json", generator="random", grnnamespace=0, grnlimit=20,
            prop="extracts", explaintext=1, exintro=1, exlimit=20))
        pages = r.json().get("query", {}).get("pages", {})
    except Exception as e:
        print(i + 1, "skipped:", type(e).__name__, flush=True)
        time.sleep(3)
        continue
    ok += 1
    for p in pages.values():
        text = unicodedata.normalize("NFC", p.get("extract", ""))
        cnt.update(re.findall(r"[\u0900-\u0963\u0970-\u097F]+", text))
    print(i + 1, len(cnt), flush=True)
    time.sleep(1.5)
    if ok >= 25:
        break

words = [w for w, c in cnt.most_common()
         if c >= 3 and 2 <= len(w) <= 9 and set(w) <= chars and w not in test]
words = words[:1200]
open("words_ne.txt", "w", encoding="utf-8").write("\n".join(words) + "\n")
print("saved", len(words), "words; removed test words:", len(test))
print(" ".join(words[:40]))
