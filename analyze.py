"""Full analysis of one results file: outcome tables, hypothesis contrasts with paired
bootstrap intervals, position analysis, per-schema and per-KB breakdowns, and a figure.

    python analyze.py --data data/main --results results_llama33_70b.jsonl
"""
import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

CONDS = ["rebuild", "padding", "R0", "R1", "R4", "R16", "R32"]
LABELS = ["correct", "stale", "irrelevant", "bridge", "other"]
SCHEMAS = ["Team-Office-City", "Project-Analyst-Department", "Product-Vendor-Region"]
PILE_SIZE = 32


def stems(names):
    return {n.split()[-1].lower() for n in names}


def classify(output, rec):
    """correct / stale (old target value) / irrelevant (value from an irrelevant correction) /
    bridge (the intermediate entity b) / other. Outputs matching several groups are 'other'."""
    words = set(re.findall(r"[a-z]+", output.lower()))
    hits = [label for label, group in (("correct", stems([rec["answer"]])),
                                       ("stale", stems(rec["stale_values"])),
                                       ("irrelevant", stems(rec["irrelevant_values"])),
                                       ("bridge", stems([rec["b"]]))) if words & group]
    return hits[0] if len(hits) == 1 else "other"


def bootstrap(pairs, stat, n_boot=10000, seed=0):
    rng = random.Random(seed)
    draws = sorted(stat([rng.choice(pairs) for _ in pairs]) for _ in range(n_boot))
    return stat(pairs), draws[int(0.025 * n_boot)], draws[int(0.975 * n_boot)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--results", default="results.jsonl")
    ap.add_argument("--figure", default=None)
    args = ap.parse_args()
    data = Path(args.data)

    recs = {}
    for line in (data / "contexts.jsonl").open():
        r = json.loads(line)
        recs[r["id"]] = {k: r[k] for k in ("answer", "stale_values", "irrelevant_values", "b", "r_slots", "schema")}
    lab, n_rows = {}, 0
    for line in (data / args.results).open():
        x = json.loads(line)
        n_rows += 1
        lab[(x["kb_id"], x["pair_id"], x["condition"], x["hop"])] = classify(x["output"], recs[x["id"].split("|")[0]])
    all_pairs = sorted({k[:2] for k in lab})
    complete = [p for p in all_pairs if all(p + (c, h) in lab for c in CONDS for h in ("1hop", "2hop"))]
    screened = [p for p in complete if lab[p + ("rebuild", "1hop")] == lab[p + ("rebuild", "2hop")] == "correct"]
    print(f"rows: {n_rows} | pairs: {len(all_pairs)} | complete in all conditions: {len(complete)} | "
          f"passing the pair-level screen: {len(screened)} ({len(screened) / max(len(complete), 1):.1%})")

    def ok(p, cond, hop):
        return lab[p + (cond, hop)] == "correct"

    def acc(ps, cond, hop, label="correct"):
        return sum(lab[p + (cond, hop)] == label for p in ps) / len(ps)

    for title, ps in (("ALL COMPLETE PAIRS", complete), ("SCREENED PAIRS (main analysis)", screened)):
        print(f"\n{title}, n={len(ps)}\ncondition hop   " + " ".join(f"{k:>10s}" for k in LABELS))
        for cond in CONDS:
            for hop in ("1hop", "2hop"):
                print(f"{cond:9s} {hop}  " + " ".join(f"{acc(ps, cond, hop, k):10.1%}" for k in LABELS))

    print("\nCONTRASTS on screened pairs (paired bootstrap over pairs, 95% CI)")
    contrasts = {
        "H1  D = [Acc(2hop,R1)-Acc(2hop,R32)] - [Acc(1hop,R1)-Acc(1hop,R32)]":
            lambda ps: sum((ok(p, "R1", "2hop") - ok(p, "R32", "2hop")) - (ok(p, "R1", "1hop") - ok(p, "R32", "1hop")) for p in ps) / len(ps),
        "    2-hop drop R1 -> R32": lambda ps: sum(ok(p, "R1", "2hop") - ok(p, "R32", "2hop") for p in ps) / len(ps),
        "    1-hop drop R1 -> R32": lambda ps: sum(ok(p, "R1", "1hop") - ok(p, "R32", "1hop") for p in ps) / len(ps),
        "    D with R16 as the endpoint":
            lambda ps: sum((ok(p, "R1", "2hop") - ok(p, "R16", "2hop")) - (ok(p, "R1", "1hop") - ok(p, "R16", "1hop")) for p in ps) / len(ps),
        "H2  I(1hop) = Acc(padding) - Acc(R0)": lambda ps: sum(ok(p, "padding", "1hop") - ok(p, "R0", "1hop") for p in ps) / len(ps),
        "H2  I(2hop) = Acc(padding) - Acc(R0)": lambda ps: sum(ok(p, "padding", "2hop") - ok(p, "R0", "2hop") for p in ps) / len(ps),
        "    2-hop: Acc(rebuild) - Acc(padding)": lambda ps: sum(ok(p, "rebuild", "2hop") - ok(p, "padding", "2hop") for p in ps) / len(ps),
    }
    for name, stat in contrasts.items():
        est, lo, hi = bootstrap(screened, stat)
        print(f"  {name:70s} {est:+.3f}  [{lo:+.3f}, {hi:+.3f}]")

    print("\nPOSITION: accuracy by number of corrections after the latest relevant one (screened, R1/R4/R16 pooled)")
    bins = [(0, 0, "0 (last)"), (1, 3, "1-3"), (4, 15, "4-15"), (16, 31, "16-31")]
    for cond_set, name in ((["R1", "R4", "R16"], "pooled"), (["R1"], "R1 only"), (["R4"], "R4 only")):
        print(f"  {name}")
        for lo, hi, bname in bins:
            cells = [(p, c) for p in screened for c in cond_set
                     if lo <= PILE_SIZE - 1 - recs[f"kb{p[0]}_p{p[1]}_{c}"]["r_slots"][-1] <= hi]
            if cells:
                print(f"    after={bname:9s} n={len(cells):4d}  1-hop {sum(ok(p, c, '1hop') for p, c in cells) / len(cells):6.1%}"
                      f"   2-hop {sum(ok(p, c, '2hop') for p, c in cells) / len(cells):6.1%}")

    print("\nBY SCHEMA (screened): 2-hop accuracy")
    by_schema = defaultdict(list)
    for p in screened:
        by_schema[recs[f"kb{p[0]}_p{p[1]}_rebuild"]["schema"]].append(p)
    print(f"  {'schema':28s} {'n':>4s} " + " ".join(f"{c:>8s}" for c in CONDS[1:]))
    for si, ps in sorted(by_schema.items()):
        print(f"  {SCHEMAS[si]:28s} {len(ps):4d} " + " ".join(f"{acc(ps, c, '2hop'):8.1%}" for c in CONDS[1:]))

    print("\nBY KB (screened): n, then 1-hop / 2-hop accuracy at R1 and R32")
    by_kb = defaultdict(list)
    for p in screened:
        by_kb[p[0]].append(p)
    for kb, ps in sorted(by_kb.items()):
        print(f"  kb{kb}: n={len(ps):3d}  R1 {acc(ps, 'R1', '1hop'):6.1%} / {acc(ps, 'R1', '2hop'):6.1%}"
              f"   R32 {acc(ps, 'R32', '1hop'):6.1%} / {acc(ps, 'R32', '2hop'):6.1%}")

    if args.figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xs, levels = range(5), ["R0", "R1", "R4", "R16", "R32"]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for ax, label, title in ((axes[0], "correct", "Accuracy"), (axes[1], "stale", "Stale-answer rate")):
            for hop, color, marker in (("1hop", "#2a78d6", "o"), ("2hop", "#eb6834", "s")):
                est = [bootstrap(screened, lambda ps, c=c: acc(ps, c, hop, label), n_boot=2000) for c in levels]
                ax.errorbar(xs, [e[0] for e in est], yerr=[[e[0] - e[1] for e in est], [e[2] - e[0] for e in est]],
                            color=color, marker=marker, capsize=3, linewidth=2,
                            label="Single-hop" if hop == "1hop" else "Two-hop")
            if label == "correct":
                for hop, color in (("1hop", "#2a78d6"), ("2hop", "#eb6834")):
                    ax.axhline(acc(screened, "padding", hop), color=color, linestyle=":", linewidth=1.2)
                ax.text(4.05, acc(screened, "padding", "2hop"), "padding", fontsize=8, va="center", color="#555555")
            ax.set_xticks(list(xs))
            ax.set_xticklabels(["0", "1", "4", "16", "32"])
            ax.set_xlabel("Relevant corrections in a pile of 32")
            ax.set_title(f"{title} (screened pairs, n={len(screened)})", fontsize=10)
            ax.set_ylim(-0.03, 1.03)
            ax.grid(axis="y", color="#dddddd", linewidth=0.6)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Proportion of questions")
        axes[0].legend(frameon=False, loc="lower left")
        fig.tight_layout()
        fig.savefig(args.figure, dpi=200)
        print(f"\nfigure saved to {args.figure}")


if __name__ == "__main__":
    main()
