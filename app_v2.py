import os, shutil, subprocess, tempfile, unicodedata
from collections import defaultdict
import numpy as np
import torch
import gradio as gr
from PIL import Image
from train_crnn import CRNN, decode

CKPTS = {"Hindi only": "crnn_best.pt", "Hindi + synthetic": "crnn_best_synth.pt"}
_cache = {}

def load(name):
    if name not in _cache:
        ck = torch.load(CKPTS[name], map_location="cpu")
        chars = ck["chars"]
        i2c = {i + 1: c for i, c in enumerate(chars)}
        m = CRNN(len(chars) + 1)
        m.load_state_dict(ck["model"])
        m.eval()
        _cache[name] = (m, i2c)
    return _cache[name]

def get_pil(v):
    if v is None:
        return None
    if isinstance(v, dict):
        c = v.get("composite")
        v = c if c is not None else v.get("background")
        if v is None:
            return None
    if isinstance(v, np.ndarray):
        v = Image.fromarray(v)
    return v

def prep(img, thr):
    if img.mode == "RGBA":
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        img = bg
    img = img.convert("RGB")
    a = np.array(img.split()[0]).astype(np.float32)
    lo, hi = np.percentile(a, 1), np.percentile(a, 90)
    a = np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)
    a = np.clip((a - thr) / 0.3, 0, 1)
    return Image.fromarray((a * 255).astype(np.uint8))

def to_tensor(im, H=64, max_w=384):
    w, h = im.size
    nw = min(max_w, max(16, round(w * H / h)))
    im = im.resize((nw, H))
    x = torch.from_numpy(np.array(im)).float().unsqueeze(0).unsqueeze(0) / 255
    return (x - 0.5) / 0.5

def beam_search(probs, i2c, beam=12, topk=3):
    beams = {(): (1.0, 0.0)}
    for t in range(probs.shape[0]):
        row = probs[t]
        cand = [int(c) for c in np.where(row > 1e-3)[0] if c != 0]
        new = defaultdict(lambda: [0.0, 0.0])
        for prefix, (pb, pnb) in beams.items():
            nb = new[prefix]
            nb[0] += (pb + pnb) * row[0]
            if prefix:
                nb[1] += pnb * row[prefix[-1]]
            for c in cand:
                p = row[c]
                if prefix and prefix[-1] == c:
                    new[prefix + (c,)][1] += pb * p
                else:
                    new[prefix + (c,)][1] += (pb + pnb) * p
        items = sorted(new.items(), key=lambda kv: -(kv[1][0] + kv[1][1]))[:beam]
        beams = {k: (v[0], v[1]) for k, v in items}
    res = sorted(beams.items(), key=lambda kv: -(kv[1][0] + kv[1][1]))[:topk]
    tot = sum(v[0] + v[1] for _, v in res) or 1.0
    return [("".join(i2c[c] for c in k), (v[0] + v[1]) / tot) for k, v in res]

def run_tesseract(im):
    if shutil.which("tesseract") is None:
        return "(tesseract not installed)"
    w, h = im.size
    s = max(1, 100 // h + 1)
    im = im.resize((w * s, h * s), Image.LANCZOS)
    im = Image.fromarray(np.pad(np.array(im), 30, constant_values=255))
    with tempfile.TemporaryDirectory() as t:
        p = os.path.join(t, "x.png")
        im.save(p)
        r = subprocess.run(["tesseract", p, "stdout", "-l", "nep", "--psm", "8"],
                           capture_output=True, text=True)
    out = unicodedata.normalize("NFC", r.stdout.strip().replace("\n", " "))
    return out or "(nothing)"

def recognise(value, thr):
    img = get_pil(value)
    if img is None:
        return None, []
    im = prep(img, thr)
    x = to_tensor(im)
    rows = []
    for name in CKPTS:
        model, i2c = load(name)
        with torch.no_grad():
            out = model(x)
        greedy = decode(out, i2c)[0]
        probs = torch.softmax(out[0], dim=-1).numpy()
        top = beam_search(probs, i2c)
        rows.append([name, greedy, "   |   ".join(f"{s} ({p:.2f})" for s, p in top)])
    rows.append(["Tesseract (nep)", run_tesseract(im), "-"])
    return im, rows

with gr.Blocks(title="Devanagari handwritten word recognition") as demo:
    gr.Markdown("# Devanagari handwritten word recognition\nResearch prototype. One handwritten word per image. "
                "Use the crop tool in the editor to cut tightly around the word. "
                "Scores are relative among the top 3 candidates, not true probabilities.")
    with gr.Row():
        with gr.Column():
            inp = gr.ImageEditor(type="pil", label="Handwritten word", sources=["upload", "clipboard"])
            thr = gr.Slider(0.05, 0.6, value=0.25, step=0.05, label="Ink threshold (lower = thinner strokes)")
            btn = gr.Button("Recognise", variant="primary")
        with gr.Column():
            clean = gr.Image(label="Image after cleaning")
            table = gr.Dataframe(headers=["Model", "Prediction", "Top 3 (relative score)"],
                                 datatype=["str", "str", "str"], interactive=False, wrap=True)
    btn.click(recognise, [inp, thr], [clean, table])
    thr.release(recognise, [inp, thr], [clean, table])

if __name__ == "__main__":
    demo.launch()
