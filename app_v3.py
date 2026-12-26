import os, shutil, subprocess, tempfile, unicodedata
from collections import defaultdict
import numpy as np
import torch
import gradio as gr
from PIL import Image, ImageDraw
from train_crnn import CRNN, decode
from segment import segment_words

CKPTS = {"Fine-tuned on own words": "crnn_ft_synth2.pt", "Hindi + synthetic": "crnn_best_synth2.pt", "Hindi only": "crnn_best.pt"}
MODES = ["Single word", "Line of words"]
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
    """CTC prefix beam search. Returns (top candidates with relative scores, probability of the best one)."""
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
    best_raw = (res[0][1][0] + res[0][1][1]) if res else 0.0
    tot = sum(v[0] + v[1] for _, v in res) or 1.0
    return [("".join(i2c[c] for c in k), (v[0] + v[1]) / tot) for k, v in res], float(best_raw)


def run_tesseract(im, psm):
    if shutil.which("tesseract") is None:
        return "(tesseract not installed)"
    w, h = im.size
    s = max(1, 100 // h + 1)
    im = im.resize((w * s, h * s), Image.LANCZOS)
    im = Image.fromarray(np.pad(np.array(im), 30, constant_values=255))
    with tempfile.TemporaryDirectory() as t:
        p = os.path.join(t, "x.png")
        im.save(p)
        r = subprocess.run(["tesseract", p, "stdout", "-l", "nep", "--psm", str(psm)],
                           capture_output=True, text=True)
    out = unicodedata.normalize("NFC", r.stdout.strip().replace("\n", " "))
    return out or "(nothing)"


def read_part(model, i2c, crop):
    x = to_tensor(crop)
    with torch.no_grad():
        out = model(x)
    greedy = decode(out, i2c)[0]
    probs = torch.softmax(out[0], dim=-1).numpy()
    top, conf = beam_search(probs, i2c)
    return greedy, top, conf


def recognise(value, thr, mode, gap, conf_thr, model_name):
    img = get_pil(value)
    if img is None:
        return None, "", [], []
    im = prep(img, thr)
    if mode == "Line of words":
        parts = segment_words(im, gap)
    else:
        parts = []
    if not parts:
        parts = [((0, 0, im.size[0], im.size[1]), im)]
    # read every model on every word
    results = {}
    for name in CKPTS:
        model, i2c = load(name)
        results[name] = [read_part(model, i2c, crop) for _, crop in parts]
    # picture with the detected words
    shown = Image.merge("RGB", [im, im, im])
    dr = ImageDraw.Draw(shown)
    chosen = results[model_name]
    for k, ((box, _), (_, _, conf)) in enumerate(zip(parts, chosen), 1):
        colour = (0, 150, 0) if conf >= conf_thr else (220, 0, 0)
        dr.rectangle(box, outline=colour, width=3)
        dr.text((box[0] + 4, box[1] + 2), str(k), fill=colour)
    # sentence of the chosen model, uncertain words in [word?]
    words = []
    for greedy, top, conf in chosen:
        words.append(greedy if conf >= conf_thr else f"[{greedy}?]")
    text = " ".join(words)
    # per-word table of the chosen model
    word_rows = []
    for k, (greedy, top, conf) in enumerate(chosen, 1):
        word_rows.append([k, greedy, f"{conf:.2f}", "ok" if conf >= conf_thr else "uncertain",
                          "   |   ".join(f"{s} ({p:.2f})" for s, p in top)])
    # comparison of all models and Tesseract on the whole image
    cmp_rows = []
    for name in CKPTS:
        cmp_rows.append([name, " ".join(g for g, _, _ in results[name])])
    psm = 7 if mode == "Line of words" else 8
    cmp_rows.append(["Tesseract (nep)", run_tesseract(im, psm)])
    return shown, text, word_rows, cmp_rows


with gr.Blocks(title="Devanagari handwritten word recognition") as demo:
    gr.Markdown("# Devanagari handwritten word recognition\n"
                "Research prototype. Choose **Single word** for one cropped word, or **Line of words** for a handwritten line "
                "that is split into words at the white gaps. Words the model is unsure about are marked [word?] and drawn in red. "
                "Confidence is the model's own probability for its answer and is not calibrated. "
                "Uploaded images are processed in memory and are not saved.")
    with gr.Row():
        with gr.Column():
            inp = gr.ImageEditor(type="pil", label="Handwriting image", sources=["upload", "clipboard"])
            mode = gr.Radio(MODES, value=MODES[0], label="Mode")
            model_name = gr.Dropdown(list(CKPTS), value=list(CKPTS)[0], label="Model used for the text and the word table")
            thr = gr.Slider(0.05, 0.6, value=0.25, step=0.05, label="Ink threshold (lower = thinner strokes)")
            gap = gr.Slider(0.3, 1.2, value=0.7, step=0.1, label="Word gap, line mode (higher = fewer splits)")
            conf_thr = gr.Slider(0.0, 1.0, value=0.5, step=0.05, label="Mark a word uncertain below this confidence")
            btn = gr.Button("Recognise", variant="primary")
        with gr.Column():
            clean = gr.Image(label="Cleaned image with detected words (green = confident, red = uncertain)")
            text = gr.Textbox(label="Recognised text (you can edit and copy it)", lines=3, interactive=True)
            words_tbl = gr.Dataframe(headers=["#", "Word", "Confidence", "Status", "Top 3 (relative score)"],
                                     datatype=["number", "str", "str", "str", "str"], interactive=False, wrap=True)
            cmp_tbl = gr.Dataframe(headers=["Model", "Reading of the whole image"],
                                   datatype=["str", "str"], interactive=False, wrap=True)
    ins = [inp, thr, mode, gap, conf_thr, model_name]
    outs = [clean, text, words_tbl, cmp_tbl]
    btn.click(recognise, ins, outs)
    for s in (thr, gap, conf_thr):
        s.release(recognise, ins, outs)

if __name__ == "__main__":
    demo.launch()
