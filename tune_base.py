import loop, random, time, torch, sys
torch.manual_seed(0); torch.set_num_threads(int(sys.argv[1]))
rng = random.Random(1)
tr = [loop.rand_problem(rng) for _ in range(20000)]
pairs = [(loop.prompt(a, b), loop.solution(a, b)) for a, b in tr]
held = {}
while min(len(v) for v in (held.get(k, []) for k in ["easy", "medium", "hard"])) < 300:
    a, b = loop.rand_problem(rng); held.setdefault(loop.bucket(a, b), []).append((a, b))
m = loop.GPT(); t = time.time()
for chunk in range(6):
    loop.train(m, pairs, 300, lr=1e-3, seed=chunk)
    r = {k: sum(loop.accuracy(m, v[:300])) / 300 for k, v in held.items()}
    print((chunk + 1) * 300, round(time.time() - t), r, flush=True)
