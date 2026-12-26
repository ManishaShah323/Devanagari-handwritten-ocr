import torch, torch.nn as nn

PAD, BOS, EOS, UNK = 0, 1, 2, 3

class CharLM(nn.Module):
    def __init__(s, V, emb=64, hid=256, layers=2, drop=0.3):
        super().__init__()
        s.emb = nn.Embedding(V, emb, padding_idx=0)
        s.rnn = nn.LSTM(emb, hid, layers, batch_first=True, dropout=drop)
        s.drop = nn.Dropout(drop)
        s.out = nn.Linear(hid, V)
    def forward(s, x):
        h, _ = s.rnn(s.drop(s.emb(x)))
        return s.out(s.drop(h))

def encode(word, c2i):
    return [BOS] + [c2i.get(c, UNK) for c in word] + [EOS]

@torch.no_grad()
def logprob(model, c2i, word):
    """Log-probability of a whole word under the language model (higher = more Nepali-like)."""
    model.eval()
    ids = torch.tensor([encode(word, c2i)])
    lp = torch.log_softmax(model(ids[:, :-1]), -1)
    return lp.gather(2, ids[:, 1:].unsqueeze(2)).sum().item()

def load_lm(path):
    ck = torch.load(path, map_location="cpu")
    chars = ck["chars"]
    c2i = {c: i + 4 for i, c in enumerate(chars)}
    m = CharLM(len(chars) + 4)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, c2i
