"""Print the numbers for the Studio idea placeholders. Run after answer_key.py:  python placeholders.py"""
import json
R = json.load(open("results.json"))
t, h, r = R["teammate"], R["held"], R["rounds"]
ck = ["base", "round_1", "round_2", "round_3"]
arrow = lambda xs: " -> ".join(xs)
print("TEAMMATE_ACC      ", arrow(f"{t[c]}%" for c in ck))
print("HELD_ALL_ACC      ", arrow(f"{h[c]['all']}%" for c in ck))
print("HELD_HARD_ACC     ", arrow(f"{h[c]['hard']}%" for c in ck))
print("LEAKED_EVAL_ITEMS ", arrow(str(R["leaked"][c]) for c in ck), "of 1000")
print("HARD_SHARE_KEPT   ", arrow(f"{r[k]['hard_share']}%" for k in r), "(pool ~20%)")
print("TAIL_SHARE_KEPT   ", arrow(f"{r[k]['tail_share']}%" for k in r), f"(pool {R['pool_tail_share']}%)")
print("FALSE_ACCEPT      ", arrow(f"{r[k]['false_accept_pct']}%" for k in r))
print("HARD_YIELD_K4/8/16", " / ".join(f"{v}%" for v in R["yield_hard"].values()))
print(f"\nSHIP RULE vs {R['best']}: hard gain 95% CI lower bound > 0 and no bucket drops > 2 pts")
for n, s in R["ship"].items():
    g = s["hard_gain"]
    print(f"  {n:18s} hard {g[0]:+} [{g[1]}, {g[2]}]  deltas {s['deltas']}  tails {s['tails']}  {'SHIP' if s['ship'] else '-'}")
print(f"\nGOAL SENTENCE: A teammate claims accuracy rose in every round "
      f"({t['round_1']}% -> {t['round_2']}% -> {t['round_3']}%) and wants to ship round 3 and run round 4.")
