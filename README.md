# selfimprove

Tiny self-training (STaR-style) loop: a 345k-parameter transformer solves multi-digit
addition step by step, generates its own solutions, keeps the ones a verifier accepts,
and is fine-tuned on them each round.

## Setup (Mac)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Files

| Path | What |
|---|---|
| `loop.py` | task, verifiers, model, train / generate |
| `build_starting_input.py` | builds `data/`, `ckpt/base.pt`, rounds 1-3 (`rounds/`, `ckpt/round_k.pt`) |
| `data/heldout.jsonl` | 1,500 held-out problems, 500 per difficulty bucket (carry count) |
| `data/teammate_eval.jsonl` | teammate's 1,000-item eval set (drawn from `prompt_pool`) |
| `answer_key.py` | full analysis + round-3b fine-tunes; writes `results.json` (rehearsal only, not a task input) |
| `placeholders.py` | prints the numbers for the idea placeholders from `results.json` |

## Get the numbers

```bash
python placeholders.py            # uses committed results.json
python answer_key.py && python placeholders.py   # recompute on your machine
```

Rebuild everything from scratch: `python build_starting_input.py` (CPU: ~15-25 min, Apple MPS: faster).
