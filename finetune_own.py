import argparse, copy, glob, math, os, random, statistics
import numpy as np, torch, torch.nn as nn
from PIL import Image, ImageFilter
from train_crnn import CRNN, collate, to_tensor, norm, evaluate, train_epoch


def prep(img, thr):
    img = img.convert("RGB")
    a = np.array(img.split()[0]).astype(np.float32)
    lo, hi = np.percentile(a, 1), np.percentile(a, 90)
    a = np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)
    a = np.clip((a - thr) / 0.3, 0, 1)
    return Image.fromarray((a * 255).astype(np.uint8))


def augment(im):
    w, h = im.size
    im = im.rotate(random.uniform(-3, 3), resample=Image.BICUBIC, fillcolor=255)
    sh = random.uniform(-0.15, 0.15)
    im = im.transform(im.size, Image.AFFINE, (1, sh, -sh * h / 2, 0, 1, 0), resample=Image.BICUBIC, fillcolor=255)
    im = im.resize((max(16, int(w * random.uniform(0.85, 1.15))), h), Image.BICUBIC)
    w, h = im.size
    l, r = random.randint(0, int(.1 * w)), random.randint(0, int(.1 * w))
    t, b = random.randint(0, int(.1 * h)), random.randint(0, int(.1 * h))
    canvas = Image.new("L", (w + l + r, h + t + b), 255)
    canvas.paste(im, (l, t))
    im = canvas
    if random.random() < 0.3:
        im = im.filter(ImageFilter.MinFilter(3))
    if random.random() < 0.2:
        im = im.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 0.7)))
    return im


class Own(torch.utils.data.Dataset):
    def __init__(self, folder, c2i, aug=False, thr=0.25, repeat=1):
        self.c2i, self.aug, self.thr, self.repeat = c2i, aug, thr, repeat
        self.items = []
        for f in sorted(glob.glob(os.path.join(folder, "*.png"))):
            text = norm(os.path.basename(f)[:-4].split("_")[0])
            self.items.append((Image.open(f).convert("RGB"), text))
        miss = {c for _, t in self.items for c in t if c not in c2i}
        if miss:
            print(f"  [{folder}] मोडेलको अक्षर-सूचीमा नभएका अक्षर:", "".join(sorted(miss)))

    def __len__(self):
        return len(self.items) * self.repeat

    def __getitem__(self, i):
        img, text = self.items[i % len(self.items)]
        thr = random.uniform(0.18, 0.34) if self.aug else self.thr
        im = prep(img, thr)
        if self.aug:
            im = augment(im)
        y = [self.c2i[c] for c in text if c in self.c2i]
        return to_tensor(im), torch.tensor(y, dtype=torch.long), text


def run(args, seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    ck = torch.load(args.ckpt, map_location="cpu")
    chars = ck["chars"]
    c2i = {c: i + 1 for i, c in enumerate(chars)}
    i2c = {i + 1: c for i, c in enumerate(chars)}
    is_vit = ck.get("arch") == "vit"
    dev = "cuda" if (is_vit and torch.cuda.is_available()) else "cpu"
    if is_vit:
        from train_vit import ViTCTC, train_epoch_vit
        model = ViTCTC(len(chars) + 1, ck.get("name", "WinKawaks/vit-small-patch16-224"), ck.get("scale", 2), pretrained=False)
    else:
        model = CRNN(len(chars) + 1)
    model.load_state_dict(ck["model"])
    model.to(dev)
    mk = lambda folder, **kw: torch.utils.data.DataLoader(
        Own(folder, c2i, **kw), batch_size=16, shuffle=kw.get("aug", False), collate_fn=collate)
    tr = mk(args.train, aug=True, repeat=args.repeat)
    dv, te = mk(args.dev), mk(args.test)
    b_dcer, b_dwer, _ = evaluate(model, dv, i2c, dev)
    b_tcer, b_twer, _ = evaluate(model, te, i2c, dev)
    print(f"seed {seed} | fine-tune अघि: dev CER {b_dcer:.3f} exact {1-b_dwer:.3f} | test CER {b_tcer:.3f} exact {1-b_twer:.3f}")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    for g in opt.param_groups:
        g["base_lr"] = args.lr
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    scaler = torch.cuda.amp.GradScaler(enabled=(dev == "cuda"))
    step = 0
    best, best_ep, state = 9e9, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for ep in range(1, args.epochs + 1):
        if is_vit:
            loss, step = train_epoch_vit(model, tr, opt, scaler, ctc, dev, lambda s_: 1.0, step)
        else:
            loss = train_epoch(model, tr, opt, ctc, dev)
        dcer, dwer, _ = evaluate(model, dv, i2c, dev)
        if dcer < best:
            best, best_ep, state = dcer, ep, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 5 == 0 or ep == 1:
            print(f"  epoch {ep:3d} loss {loss:.3f} dev CER {dcer:.3f} exact {1-dwer:.3f}")
    model.load_state_dict(state)
    model.to(dev)
    tcer, twer, shown = evaluate(model, te, i2c, dev)
    print(f"seed {seed} | सबैभन्दा राम्रो dev epoch {best_ep}: dev CER {best:.3f} | TEST (35 शब्द) CER {tcer:.3f} exact {1-twer:.3f}")
    if seed == args.seeds[0]:
        torch.save({"model": state, "chars": chars, **({"arch": "vit", "name": ck.get("name"), "scale": ck.get("scale", 2)} if is_vit else {})}, args.out)
    return tcer, 1 - twer


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="crnn_best_synth2.pt")
    ap.add_argument("--train", default="own_train")
    ap.add_argument("--dev", default="dev_words")
    ap.add_argument("--test", default="my_words")
    ap.add_argument("--out", default="crnn_ft.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    res = [run(a, s) for s in a.seeds]
    cers, exs = [r[0] for r in res], [r[1] for r in res]
    sd = lambda v: statistics.stdev(v) if len(v) > 1 else 0.0
    print(f"\n{len(res)} seed: TEST CER {statistics.mean(cers):.3f} ± {sd(cers):.3f} | exact {statistics.mean(exs):.3f} ± {sd(exs):.3f}")
