import argparse, os, unicodedata
import numpy as np
import torch, torch.nn as nn
from PIL import Image
from datasets import load_dataset


def norm(t):
    return unicodedata.normalize("NFC", t)


def to_tensor(img, H=64, max_w=384):
    img = img.convert("L")
    w, h = img.size
    nw = min(max_w, max(16, round(w * H / h)))
    img = img.resize((nw, H))
    x = torch.from_numpy(np.array(img)).float().unsqueeze(0) / 255
    return (x - 0.5) / 0.5


class WordData(torch.utils.data.Dataset):
    def __init__(self, hf, idx, c2i):
        self.hf, self.idx, self.c2i = hf, idx, c2i

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        item = self.hf[self.idx[i]]
        x = to_tensor(item["image"])
        text = norm(item["text"])
        y = [self.c2i[c] for c in text if c in self.c2i]
        return x, torch.tensor(y, dtype=torch.long), text


class SynthData(torch.utils.data.Dataset):
    """Synthetic images made by make_synth.py (folder with images/ and labels.tsv)."""

    def __init__(self, root, c2i):
        self.root, self.c2i, self.items = root, c2i, []
        with open(os.path.join(root, "labels.tsv"), encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) != 2:
                    continue
                name, text = parts[0], norm(parts[1])
                if text and all(c in c2i for c in text):
                    self.items.append((name, text))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        name, text = self.items[i]
        x = to_tensor(Image.open(os.path.join(self.root, "images", name)))
        y = [self.c2i[c] for c in text]
        return x, torch.tensor(y, dtype=torch.long), text


def collate(batch):
    W = max(b[0].shape[2] for b in batch)
    xs = torch.ones(len(batch), 1, batch[0][0].shape[1], W)
    for i, b in enumerate(batch):
        xs[i, :, :, :b[0].shape[2]] = b[0]
    ys = torch.cat([b[1] for b in batch])
    ylen = torch.tensor([len(b[1]) for b in batch])
    return xs, ys, ylen, [b[2] for b in batch]


class CRNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()

        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())

        self.cnn = nn.Sequential(
            blk(1, 64), nn.MaxPool2d(2, 2),
            blk(64, 128), nn.MaxPool2d(2, 2),
            blk(128, 256), blk(256, 256), nn.MaxPool2d((2, 1)),
            blk(256, 512), nn.MaxPool2d((2, 1)),
        )
        self.rnn = nn.LSTM(512, 256, num_layers=2, bidirectional=True,
                           batch_first=True, dropout=0.2)
        self.fc = nn.Linear(512, n_classes)

    def forward(self, x):
        f = self.cnn(x).mean(2).permute(0, 2, 1)
        o, _ = self.rnn(f)
        return self.fc(o)


def decode(out, i2c):
    ids = out.argmax(2).cpu().numpy()
    res = []
    for row in ids:
        s, prev = [], 0
        for k in row:
            if k != prev and k != 0:
                s.append(i2c[k])
            prev = k
        res.append("".join(s))
    return res


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[-1]


def evaluate(model, loader, i2c, dev):
    model.eval()
    errs = chars = wrong = n = 0
    shown = []
    with torch.no_grad():
        for x, y, ylen, texts in loader:
            preds = decode(model(x.to(dev)), i2c)
            for p, t in zip(preds, texts):
                errs += edit_distance(p, t)
                chars += len(t)
                wrong += (p != t)
                n += 1
                if len(shown) < 3:
                    shown.append((t, p))
    return errs / chars, wrong / n, shown


def train_epoch(model, loader, opt, ctc, dev):
    model.train()
    total = 0
    for x, y, ylen, _ in loader:
        out = model(x.to(dev))
        lp = out.log_softmax(2).permute(1, 0, 2).cpu()
        ilen = torch.full((x.size(0),), lp.size(0), dtype=torch.long)
        loss = ctc(lp, y, ilen, ylen)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5)
        opt.step()
        total += loss.item()
    return total / len(loader)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", type=int, default=0, help="0 = full data")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default=".", help="folder to save checkpoints")
    ap.add_argument("--synth_dir", default="", help="folder made by make_synth.py")
    ap.add_argument("--synth_epochs", type=int, default=0, help="pretraining epochs on synthetic data")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    best_path = os.path.join(args.out, "crnn_best.pt")

    if torch.cuda.is_available():
        dev = "cuda"
    elif torch.backends.mps.is_available():
        dev = "mps"
    else:
        dev = "cpu"
    print("device:", dev)
    workers = 2 if dev == "cuda" else 0

    ds = load_dataset("c3rl/IIIT-INDIC-HW-WORDS-Hindi")
    train_texts = [norm(t) for t in ds["train"]["text"]]
    chars = sorted(set("".join(train_texts)))
    c2i = {c: i + 1 for i, c in enumerate(chars)}
    i2c = {i: c for c, i in c2i.items()}

    if args.subset:
        tr_idx = list(range(args.subset))
        ev_hf, ev_idx = ds["train"], tr_idx
    else:
        tr_idx = list(range(len(ds["train"])))
        ev_hf, ev_idx = ds["validation"], list(range(len(ds["validation"])))

    def loader(dataset, shuffle):
        return torch.utils.data.DataLoader(
            dataset, batch_size=args.batch, shuffle=shuffle,
            collate_fn=collate, num_workers=workers)

    tr = loader(WordData(ds["train"], tr_idx, c2i), True)
    ev = loader(WordData(ev_hf, ev_idx, c2i), False)

    model = CRNN(len(chars) + 1).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    if args.synth_dir and args.synth_epochs > 0:
        sd = SynthData(args.synth_dir, c2i)
        print("synthetic samples:", len(sd), flush=True)
        sl = loader(sd, True)
        for ep in range(1, args.synth_epochs + 1):
            loss = train_epoch(model, sl, opt, ctc, dev)
            print(f"synth epoch {ep}  loss {loss:.3f}", flush=True)
        torch.save({"model": model.state_dict(), "chars": chars},
                   os.path.join(args.out, "crnn_synth_pretrained.pt"))

    best = 9.9
    for ep in range(1, args.epochs + 1):
        loss = train_epoch(model, tr, opt, ctc, dev)
        cer, word_err, shown = evaluate(model, ev, i2c, dev)
        print(f"epoch {ep}  loss {loss:.3f}  val CER {cer:.4f}  word-error {word_err:.4f}", flush=True)
        if ep % 5 == 0:
            for t, p in shown:
                print("   truth:", t, " | pred:", p)
        if cer < best:
            best = cer
            torch.save({"model": model.state_dict(), "chars": chars}, best_path)

    if not args.subset:
        ck = torch.load(best_path, map_location=dev)
        model.load_state_dict(ck["model"])
        te = loader(WordData(ds["test"], list(range(len(ds["test"]))), c2i), False)
        cer, word_err, _ = evaluate(model, te, i2c, dev)
        print(f"\nTEST (best val checkpoint): CER {cer:.4f}  WER {word_err:.4f}")


if __name__ == "__main__":
    main()
