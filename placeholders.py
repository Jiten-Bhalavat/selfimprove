"""Print the numbers for the Studio idea placeholders. Run after answer_key.py:  python placeholders.py"""
import json
R = json.load(open("results.json"))
t, h, r = R["teammate"], R["held"], R["rounds"]
ck = ["base", "round_1", "round_2", "round_3"]
print("TEAMMATE_ACC      ", " -> ".join(f"{t[c]}%" for c in ck))
print("HELD_HARD_ACC     ", " -> ".join(f"{h[c]['hard']}%" for c in ck))
print("HELD_ALL_ACC      ", " -> ".join(f"{h[c]['all']}%" for c in ck))
print("LEAKED_EVAL_ITEMS ", " -> ".join(str(R["leaked"][c]) for c in ck), "of 1000")
print("HARD_SHARE_KEPT   ", " -> ".join(f"{r[k]['hard_share']}%" for k in r))
print("FALSE_ACCEPT      ", " -> ".join(f"{r[k]['false_accept_pct']}%" for k in r))
print("BEST_HARD_CKPT    ", R["best"])
print("HARD_YIELD_K4/8/16", " / ".join(f"{v}%" for v in R["yield_hard"].values()))
for n, s in R["ship"].items():
    g = s["hard_gain"]
    print(f"SHIP {n:14s} hard gain {g[0]} [{g[1]}, {g[2]}]  deltas {s['deltas']}  {'SHIP' if s['ship'] else 'no'}")
print(f"\nGOAL SENTENCE: A teammate claims accuracy rose in every round "
      f"({t['round_1']}% -> {t['round_2']}% -> {t['round_3']}%) and wants to ship round 3 and run round 4.")
