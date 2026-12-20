# ViT (pretrained) + CTC head, trained on the SAME data and protocol as train_crnn.py
# (synthetic pre-training phase, then Hindi IIIT-HW-Dev words). Only the encoder differs.
import argparse, math, os
import torch, torch.nn as nn, torch.nn.functional as F
from datasets import load_dataset
from train_crnn import WordData, SynthData, collate, evaluate, norm


class ViTCTC(nn.Module):
    """Pretrained ViT encoder + CTC head. Input (B,1,64,W) like train_crnn; output (B,T,C)."""

    def __init__(self, n_classes, name="WinKawaks/vit-small-patch16-224", scale=2, in_h=64, pretrained=True):
        super().__init__()
        from transformers import ViTModel, ViTConfig
        if pretrained:
            self.vit = ViTModel.from_pretrained(name, add_pooling_layer=False)
        else:
            self.vit = ViTModel(ViTConfig.from_pretrained(name), add_pooling_layer=False)
        D = self.vit.config.hidden_size
        self.scale = scale
        self.patch = self.vit.config.patch_size
        self.rows = int(in_h * scale) // self.patch
        self.head = nn.Sequential(nn.LayerNorm(D * self.rows), nn.Dropout(0.1),
                                  nn.Linear(D * self.rows, n_classes))

    def forward(self, x):
        x = F.interpolate(x, scale_factor=self.scale, mode="bilinear", align_corners=False)
        pad = (-x.shape[-1]) % self.patch
        if pad:
            x = F.pad(x, (0, pad), value=1.0)          # 1.0 = white after (x-0.5)/0.5
        x = x.repeat(1, 3, 1, 1)
        with torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
            h = self.vit(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state[:, 1:]
        h = h.float()
        B, N, D = h.shape
        cols = N // self.rows
        h = h.reshape(B, self.rows, cols, D).permute(0, 2, 1, 3).reshape(B, cols, self.rows * D)
        return self.head(h)


def train_epoch_vit(model, loader, opt, scaler, ctc, dev, lr_fn, step):
    model.train()
    total = 0
    for x, y, ylen, _ in loader:
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * lr_fn(step)
        out = model(x.to(dev))
        lp = out.log_softmax(2).permute(1, 0, 2)
        if dev != "cuda":
            lp = lp.cpu()
        ilen = torch.full((x.size(0),), lp.size(0), dtype=torch.long)
        loss = ctc(lp, y.to(lp.device), ilen, ylen)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 5)
        scaler.step(opt)
        scaler.update()
        total += loss.item()
        step += 1
    return total / len(loader), step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--head_lr_mult", type=float, default=5.0)
    ap.add_argument("--warm", type=int, default=500)
    ap.add_argument("--out", default=".")
    ap.add_argument("--synth_dir", default="")
    ap.add_argument("--synth_epochs", type=int, default=0)
    ap.add_argument("--name", default="WinKawaks/vit-small-patch16-224")
    ap.add_argument("--scale", type=float, default=2)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    best_path = os.path.join(args.out, "vit_best.pt")
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print("device:", dev)
    workers = 2 if dev == "cuda" else 0

    ds = load_dataset("c3rl/IIIT-INDIC-HW-WORDS-Hindi")
    chars = sorted(set("".join(norm(t) for t in ds["train"]["text"])))
    c2i = {c: i + 1 for i, c in enumerate(chars)}
    i2c = {i: c for c, i in c2i.items()}
    if args.subset:
        tr_idx = list(range(args.subset))
        ev_hf, ev_idx = ds["train"], tr_idx
    else:
        tr_idx = list(range(len(ds["train"])))
        ev_hf, ev_idx = ds["validation"], list(range(len(ds["validation"])))

    def loader(dataset, shuffle):
        return torch.utils.data.DataLoader(dataset, batch_size=args.batch, shuffle=shuffle,
                                           collate_fn=collate, num_workers=workers)

    tr = loader(WordData(ds["train"], tr_idx, c2i), True)
    ev = loader(WordData(ev_hf, ev_idx, c2i), False)
    sl = None
    if args.synth_dir and args.synth_epochs > 0:
        sd = SynthData(args.synth_dir, c2i)
        print("synthetic samples:", len(sd), flush=True)
        sl = loader(sd, True)

    model = ViTCTC(len(chars) + 1, args.name, args.scale).to(dev)
    print("parameters (M):", round(sum(p.numel() for p in model.parameters()) / 1e6, 1))
    opt = torch.optim.AdamW([
        {"params": model.vit.parameters(), "lr": args.lr, "base_lr": args.lr},
        {"params": model.head.parameters(), "lr": args.lr * args.head_lr_mult,
         "base_lr": args.lr * args.head_lr_mult}], weight_decay=0.01)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    scaler = torch.cuda.amp.GradScaler(enabled=(dev == "cuda"))

    steps_s = args.synth_epochs * len(sl) if sl is not None else 0
    steps_h = args.epochs * len(tr)

    def lr_fn(s):
        if s < args.warm:
            return (s + 1) / args.warm
        if s < steps_s:
            return 1.0
        t = (s - steps_s) / max(1, steps_h)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))

    meta = {"chars": chars, "arch": "vit", "name": args.name, "scale": args.scale}
    step = 0
    if sl is not None:
        for ep in range(1, args.synth_epochs + 1):
            loss, step = train_epoch_vit(model, sl, opt, scaler, ctc, dev, lr_fn, step)
            print(f"synth epoch {ep}  loss {loss:.3f}", flush=True)
        torch.save({"model": model.state_dict(), **meta}, os.path.join(args.out, "vit_synth_pretrained.pt"))

    best = 9.9
    for ep in range(1, args.epochs + 1):
        loss, step = train_epoch_vit(model, tr, opt, scaler, ctc, dev, lr_fn, step)
        cer, word_err, shown = evaluate(model, ev, i2c, dev)
        print(f"epoch {ep}  loss {loss:.3f}  val CER {cer:.4f}  word-error {word_err:.4f}", flush=True)
        if ep % 5 == 0:
            for t, p in shown:
                print("   truth:", t, " | pred:", p)
        if cer < best:
            best = cer
            torch.save({"model": model.state_dict(), **meta}, best_path)

    if not args.subset:
        ck = torch.load(best_path, map_location=dev)
        model.load_state_dict(ck["model"])
        te = loader(WordData(ds["test"], list(range(len(ds["test"]))), c2i), False)
        cer, word_err, _ = evaluate(model, te, i2c, dev)
        print(f"\nTEST (best val checkpoint): CER {cer:.4f}  WER {word_err:.4f}")


if __name__ == "__main__":
    main()
