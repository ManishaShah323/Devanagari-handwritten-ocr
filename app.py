import numpy as np
import torch
import gradio as gr
from PIL import Image
from train_crnn import CRNN, decode

CKPTS = {
    "Hindi + synthetic (best)": "crnn_best_synth.pt",
    "Hindi only": "crnn_best.pt",
}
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

def prep(img, thr=0.25):
    # same cleaning as predict.py (tuned setting: thr 0.25, no thickening, no auto-crop)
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

def recognise(img, model_name):
    if img is None:
        return "", None
    model, i2c = load(model_name)
    im = prep(img)
    with torch.no_grad():
        pred = decode(model(to_tensor(im)), i2c)[0]
    return pred, im

demo = gr.Interface(
    fn=recognise,
    inputs=[
        gr.Image(type="pil", label="Handwritten word (one word, small white margin)"),
        gr.Dropdown(list(CKPTS), value="Hindi + synthetic (best)", label="Model"),
    ],
    outputs=[
        gr.Textbox(label="Recognised word", lines=1),
        gr.Image(label="Image after cleaning"),
    ],
    title="Devanagari handwritten word recognition",
    description="Upload one handwritten word. Research prototype: single-word images only; trained on Hindi data plus synthetic Nepali text.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
