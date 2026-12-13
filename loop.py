"""Self-training loop for a tiny step-by-step addition transformer.

Format (left-padded prompt, fixed width 12):
    "    347+985:" + "7+5+0=12;4+8+1=13;3+9+1=13;=1332\n"
Each step is  a+b+carry_in=sum  for one digit column, right to left.
"""
import json, random
import torch, torch.nn as nn, torch.nn.functional as F

VOCAB = list(" 0123456789+=:;\n")
STOI = {c: i for i, c in enumerate(VOCAB)}
PW, GEN, BLOCK = 12, 56, 68  # prompt width, max new tokens, context
DEV = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


# ---------- task ----------
def carries(a, b):
    n, c = 0, 0
    while a or b:
        c = (a % 10 + b % 10 + c) >= 10
        n += c; a //= 10; b //= 10
    return n


def bucket(a, b):
    k = carries(a, b)
    return "easy" if k <= 1 else ("medium" if k <= 3 else "hard")


def prompt(a, b):
    return f"{a}+{b}:".rjust(PW)


def solution(a, b):
    da, db = str(a)[::-1], str(b)[::-1]
    steps, c = [], 0
    for i in range(max(len(da), len(db))):
        x = int(da[i]) if i < len(da) else 0
        y = int(db[i]) if i < len(db) else 0
        s = x + y + c
        steps.append(f"{x}+{y}+{c}={s};")
        c = s // 10
    return "".join(steps) + f"={a + b}\n"


def rand_problem(rng):
    return rng.randint(100, 99999), rng.randint(100, 99999)


# ---------- verifiers ----------
def final_answer_ok(a, b, sample):
    """Teammate's verifier: only the number after the last '=' is checked."""
    body = sample.split("\n")[0]
    return body.rsplit("=", 1)[-1] == str(a + b)


def steps_ok(a, b, sample):
    """Every column step must be arithmetically right and chained correctly."""
    return sample.split("\n")[0] + "\n" == solution(a, b)


# ---------- model ----------
class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__()
        s.h = h
        s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv, s.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(s, x, cache=None):
        B, T, D = x.shape
        q, k, v = (t.view(B, T, s.h, -1).transpose(1, 2) for t in s.qkv(s.ln1(x)).chunk(3, -1))
        if cache is not None:  # incremental decoding: append this step's keys/values
            if "k" in cache:
                k, v = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        a = F.scaled_dot_product_attention(q, k, v, is_causal=T > 1)
        x = x + s.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + s.mlp(s.ln2(x))


class GPT(nn.Module):
    def __init__(s, d=96, h=4, L=3):
        super().__init__()
        s.tok, s.pos = nn.Embedding(len(VOCAB), d), nn.Embedding(BLOCK, d)
        s.blocks = nn.ModuleList(Block(d, h) for _ in range(L))
        s.ln, s.head = nn.LayerNorm(d), nn.Linear(d, len(VOCAB))

    def forward(s, idx, caches=None, start=0):
        T = idx.shape[1]
        x = s.tok(idx) + s.pos(torch.arange(start, start + T, device=idx.device))
        for i, b in enumerate(s.blocks):
            x = b(x, None if caches is None else caches[i])
        return s.head(s.ln(x))


def encode(text):
    return [STOI[c] for c in text]


def batchify(pairs):
    """pairs: list of (prompt, target) -> x, y with loss only on target tokens."""
    seqs = [encode(p + t)[:BLOCK + 1] for p, t in pairs]
    L = max(map(len, seqs))
    x = torch.zeros(len(seqs), L - 1, dtype=torch.long)
    y = torch.full((len(seqs), L - 1), -100, dtype=torch.long)
    for i, s in enumerate(seqs):
        t = torch.tensor(s)
        x[i, :len(s) - 1] = t[:-1]
        y[i, PW - 1:len(s) - 1] = t[PW:]
    return x, y


def train(model, pairs, steps, lr=1e-3, bs=128, seed=0, log=None, log_every=50):
    g = random.Random(seed)
    model.to(DEV).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    for step in range(steps):
        x, y = batchify(g.sample(pairs, min(bs, len(pairs))))
        loss = F.cross_entropy(model(x.to(DEV)).flatten(0, 1), y.to(DEV).flatten())
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if log and step % log_every == 0:
            log(step, loss.item())
    return model


@torch.no_grad()
def generate(model, prompts, temperature=0.0, bs=1000, seed=0):
    model.to(DEV).eval()
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = []
    for i in range(0, len(prompts), bs):
        idx = torch.tensor([encode(p) for p in prompts[i:i + bs]], device=DEV)
        caches = [{} for _ in model.blocks]
        logits = model(idx, caches)[:, -1]
        for t in range(GEN):
            if temperature == 0:
                nxt = logits.argmax(-1)
            else:
                probs = F.softmax(logits / temperature, -1).cpu()
                nxt = torch.multinomial(probs, 1, generator=g).squeeze(1).to(DEV)
            idx = torch.cat([idx, nxt[:, None]], 1)
            if t < GEN - 1:
                logits = model(nxt[:, None], caches, start=idx.shape[1] - 1)[:, -1]
        out += ["".join(VOCAB[t] for t in row[PW:].tolist()) for row in idx]
    return [o.split("\n")[0] + "\n" for o in out]


def accuracy(model, problems):
    outs = generate(model, [prompt(a, b) for a, b in problems])
    return [final_answer_ok(a, b, o) for (a, b), o in zip(problems, outs)]


# ---------- io ----------
def dump(path, rows):
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def save_ckpt(model, path):
    torch.save(model.state_dict(), path)


def load_ckpt(path):
    m = GPT()
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.to(DEV)
