"""Builds the starting input: data, base checkpoint, and 3 rounds of the teammate's self-training loop.

Teammate's loop (deliberately as-is, this is the work being audited):
  - each round samples 4,000 prompts from prompt_pool, 4 samples each at temperature 1.0
  - keeps every sample whose FINAL ANSWER is right (no step check, no difficulty balance)
  - fine-tunes the previous checkpoint on the kept samples only (no replay of original data)
  - reports accuracy on teammate_eval, which was drawn from the same prompt_pool
"""
import os, random, sys, time, torch
import loop

BASE_STEPS = int(os.environ.get("BASE_STEPS", 1200))
ROUND_STEPS = int(os.environ.get("ROUND_STEPS", 400))
torch.manual_seed(0)
rng = random.Random(2026)
os.makedirs("data", exist_ok=True); os.makedirs("rounds", exist_ok=True); os.makedirs("ckpt", exist_ok=True)

seen = set()
def fresh(n):
    out = []
    while len(out) < n:
        p = loop.rand_problem(rng)
        if p not in seen:
            seen.add(p); out.append(p)
    return out

# held-out set: 500 per difficulty bucket, from the original distribution
held = {"easy": [], "medium": [], "hard": []}
while min(map(len, held.values())) < 500:
    a, b = loop.rand_problem(rng)
    if (a, b) not in seen and len(held[loop.bucket(a, b)]) < 500:
        seen.add((a, b)); held[loop.bucket(a, b)].append((a, b))
loop.dump("data/heldout.jsonl", [{"a": a, "b": b, "bucket": k} for k, v in held.items() for a, b in v])

train = fresh(20000)
loop.dump("data/original_train.jsonl", [{"a": a, "b": b, "solution": loop.solution(a, b)} for a, b in train])
pool = fresh(20000)
loop.dump("data/prompt_pool.jsonl", [{"a": a, "b": b} for a, b in pool])
loop.dump("data/teammate_eval.jsonl", [{"a": a, "b": b} for a, b in rng.sample(pool, 1000)])

t = time.time()
model = loop.train(loop.GPT(), [(loop.prompt(a, b), loop.solution(a, b)) for a, b in train], BASE_STEPS, lr=1e-3, seed=0)
loop.save_ckpt(model, "ckpt/base.pt")
print(f"base trained in {time.time() - t:.0f}s", flush=True)

for k in (1, 2, 3):
    prompts = rng.sample(pool, 4000)
    flat = [p for p in prompts for _ in range(4)]
    samples = loop.generate(model, [loop.prompt(a, b) for a, b in flat], temperature=1.0, seed=k)
    rows = [{"a": a, "b": b, "sample": s, "accepted": loop.final_answer_ok(a, b, s)} for (a, b), s in zip(flat, samples)]
    loop.dump(f"rounds/round_{k}_selfgen.jsonl", rows)
    kept = [(loop.prompt(r["a"], r["b"]), r["sample"]) for r in rows if r["accepted"]]
    model = loop.train(model, kept, ROUND_STEPS, lr=3e-4, seed=k)
    loop.save_ckpt(model, f"ckpt/round_{k}.pt")
    print(f"round {k}: kept {len(kept)}/{len(rows)}  {time.time() - t:.0f}s", flush=True)
