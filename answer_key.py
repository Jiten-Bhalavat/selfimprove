"""Answer key / rehearsal: runs the whole on-camera analysis and prints the real numbers.
NOT part of the starting input. Do not upload this as an input file."""
import json, random, sys, time, collections, torch
import loop

ROUND_STEPS = 400
torch.manual_seed(0)
B = ["easy", "medium", "hard"]
held = loop.load("data/heldout.jsonl")
team = [(r["a"], r["b"]) for r in loop.load("data/teammate_eval.jsonl")]
orig = [(r["a"], r["b"]) for r in loop.load("data/original_train.jsonl")]
pool = [(r["a"], r["b"]) for r in loop.load("data/prompt_pool.jsonl")]
rounds = {k: loop.load(f"rounds/round_{k}_selfgen.jsonl") for k in (1, 2, 3)}
ckpts = {n: loop.load_ckpt(f"ckpt/{n}.pt") for n in ["base", "round_1", "round_2", "round_3"]}
res = {}
R = {"teammate": {}, "leaked": {}, "held": {}, "rounds": {}, "yield_hard": {}, "ship": {}}


def held_eval(m):
    ok = loop.accuracy(m, [(r["a"], r["b"]) for r in held])
    return torch.tensor(ok, dtype=torch.float)


def boot_ci(diff, n=2000, seed=0):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(diff), (n, len(diff)), generator=g)
    m = diff[idx].mean(1).sort().values
    return diff.mean().item(), m[int(0.025 * n)].item(), m[int(0.975 * n)].item()


bmask = {b: torch.tensor([r["bucket"] == b for r in held]) for b in B}
print("== 1. teammate eval vs held-out by bucket ==")
trained_on = set()
for k, n in enumerate(ckpts):
    if k:
        trained_on |= {(r["a"], r["b"]) for r in rounds[k] if r["accepted"]}
    tok = loop.accuracy(ckpts[n], team)
    leak = [p in trained_on for p in team]
    h = held_eval(ckpts[n]); res[n] = h
    acc = lambda xs: round(100 * sum(xs) / max(len(xs), 1), 1)
    R["teammate"][n] = acc(tok); R["leaked"][n] = sum(leak)
    R["held"][n] = {b: round(100 * h[bmask[b]].mean().item(), 1) for b in B} | {"all": round(100 * h.mean().item(), 1)}
    print(n, "teammate", acc(tok), "| leaked", sum(leak), "acc leaked", acc([o for o, l in zip(tok, leak) if l]),
          "clean", acc([o for o, l in zip(tok, leak) if not l]),
          "| held", {b: round(100 * h[bmask[b]].mean().item(), 1) for b in B}, round(100 * h.mean().item(), 1))

print("\n== 2. kept data by bucket, false accepts ==")
pb = collections.Counter(loop.bucket(a, b) for a, b in pool)
print("pool share", {b: round(100 * pb[b] / len(pool), 1) for b in B})
for k, rows in rounds.items():
    kept = [r for r in rows if r["accepted"]]
    c = collections.Counter(loop.bucket(r["a"], r["b"]) for r in kept)
    fa = sum(not loop.steps_ok(r["a"], r["b"], r["sample"]) for r in kept)
    yb = {b: round(100 * sum(r["accepted"] for r in rows if loop.bucket(r["a"], r["b"]) == b) /
                   max(1, sum(loop.bucket(r["a"], r["b"]) == b for r in rows)), 1) for b in B}
    R["rounds"][k] = {"kept": len(kept), "hard_share": round(100 * c["hard"] / len(kept), 1),
                      "false_accept_pct": round(100 * fa / len(kept), 1)}
    print(f"round {k}: kept {len(kept)}  share", {b: round(100 * c[b] / len(kept), 1) for b in B},
          "accept-rate", yb, f"false-accept {fa} ({100 * fa / len(kept):.1f}%)")

best = max(["round_1", "round_2", "round_3"], key=lambda n: res[n][bmask["hard"]].mean().item())
print("\nbest hard ckpt:", best); R["best"] = best
gen_from = loop.load_ckpt(f"ckpt/{best}.pt")
rng = random.Random(7)
hard_prompts = [p for p in pool if loop.bucket(*p) == "hard"]
hp = rng.sample(hard_prompts, 300)
print("\n== 3. hard-prompt yield (>=1 step-correct sample) at k ==")
for kk in (4, 8, 16):
    outs = loop.generate(gen_from, [loop.prompt(a, b) for a, b in hp for _ in range(kk)], temperature=1.0, seed=kk)
    hit = sum(any(loop.steps_ok(a, b, outs[i * kk + j]) for j in range(kk)) for i, (a, b) in enumerate(hp))
    R["yield_hard"][kk] = round(100 * hit / 300, 1)
    print(f"k={kk}: {hit}/300 ({100 * hit / 300:.1f}%)")

print("\n== 4. round 3b: step verifier + per-bucket quota (1 sample/prompt) + replay ==")
by_b = {b: [p for p in pool if loop.bucket(*p) == b] for b in B}
K = {"easy": 4, "medium": 8, "hard": 16}
kept = []
for b in B:
    ps = rng.sample(by_b[b], 1400)
    outs = loop.generate(gen_from, [loop.prompt(a, c) for a, c in ps for _ in range(K[b])], temperature=1.0, seed=99)
    got = []
    for i, (a, c) in enumerate(ps):
        good = [o for o in outs[i * K[b]:(i + 1) * K[b]] if loop.steps_ok(a, c, o)]
        if good:
            got.append((loop.prompt(a, c), good[0]))
    kept += got[:1000]
    print(b, "prompts with a verified sample:", len(got), "kept", len(got[:1000]))
carry = torch.tensor([loop.carries(r["a"], r["b"]) for r in held])
for replay in (0.2, 0.5, 1.0):  # 1.0 = control: same steps on original data only, no self-generated data
    name = "control_orig_only" if replay == 1.0 else f"3b_replay{replay}"
    n_rep = 1400 * 3 if replay == 1.0 else int(len(kept) * replay / (1 - replay))
    mix = ([] if replay == 1.0 else kept) + [(loop.prompt(a, c), loop.solution(a, c)) for a, c in rng.sample(orig, n_rep)]
    t = time.time()
    m = loop.train(loop.load_ckpt(f"ckpt/{best}.pt"), mix, ROUND_STEPS, lr=3e-4, seed=11)
    print(f"{name}: train {time.time() - t:.0f}s")
    res[name] = held_eval(m)

ref = res[best]  # ship rule compares against the checkpoint the teammate wants to ship
print(f"\n== 5. ship rule vs {best}: hard gain 95% CI lower bound > 0, no bucket drops > 2 pts ==")
for n, h in res.items():
    hard = boot_ci((h - ref)[bmask["hard"]])
    drops = {b: round(100 * (h[bmask[b]].mean() - ref[bmask[b]].mean()).item(), 1) for b in B}
    tails = {f"{k}carry": round(100 * h[carry == k].mean().item(), 1) for k in (0, 5)}
    ship = n not in ("base", best) and hard[1] > 0 and min(drops.values()) >= -2
    R["ship"][n] = {"hard_gain": [round(100 * x, 1) for x in hard], "deltas": drops, "tails": tails, "ship": ship}
    R["held"].setdefault(n, {b: round(100 * h[bmask[b]].mean().item(), 1) for b in B} | {"all": round(100 * h.mean().item(), 1)})
    print(n, "hard gain %.1f [%.1f, %.1f]" % tuple(100 * x for x in hard), "deltas", drops, "tails", tails, "SHIP" if ship else "")

for k, rows in rounds.items():
    kept_r = [r for r in rows if r["accepted"]]
    R["rounds"][k]["tail_share"] = round(100 * sum(loop.carries(r["a"], r["b"]) in (0, 5) for r in kept_r) / len(kept_r), 1)
R["pool_tail_share"] = round(100 * sum(loop.carries(a, b) in (0, 5) for a, b in pool) / len(pool), 1)
print("tail (0 or 5 carries) share: pool", R["pool_tail_share"], "kept", {k: R["rounds"][k]["tail_share"] for k in rounds})

json.dump(R, open("results.json", "w"), indent=1)
print("saved results.json")
