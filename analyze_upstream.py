"""Analysis for Experiment C (corrections to the first fact, a -> b).

    python analyze_upstream.py --data data/upstream --results results_llama33_70b.jsonl --figure results/fig_upstream.png

1-hop labels: correct (latest b) / stale (a stale b) / irrelevant (b from an irrelevant correction) / other.
2-hop labels: correct (c of the latest b) / stale (c of a stale b) / irrelevant (c of an irrelevant b) /
              bridge (names the latest b) / bridge_stale (names a stale b) / other.
"""
import argparse
import json
import re
from pathlib import Path

from analyze import stems

def normal_ci(pairs, stat, z=1.96, **_):
    """95% CI as mean +/- 1.96 * sd / sqrt(n), over per-pair values of a statistic that is a mean over pairs.

    For a 0/1 accuracy this is exactly p +/- 1.96 * sqrt(p(1-p)/n); for a contrast it is the paired version,
    computed on each pair's own difference, so the dependence between conditions of a pair is kept.
    """
    d = [stat([p]) for p in pairs]
    n = len(d)
    m = sum(d) / n
    h = z * (sum((v - m) ** 2 for v in d) / n) ** 0.5 / n ** 0.5
    return m, m - h, m + h


LEVELS = ["R0", "R1", "R2", "R3", "R4", "R8", "R16"]
CONDS = ["rebuild", "padding"] + LEVELS
LABELS = {"1hop": ["correct", "stale", "irrelevant", "other"],
          "2hop": ["correct", "stale", "irrelevant", "bridge", "bridge_stale", "other"]}
PILE_SIZE = 32


def classify(output, rec, hop):
    words = set(re.findall(r"[a-z]+", output.lower()))
    if hop == "1hop":
        groups = (("correct", [rec["answer_1hop"]]), ("stale", rec["stale_b"]), ("irrelevant", rec["irr_b"]))
    else:
        groups = (("correct", [rec["answer_2hop"]]), ("stale", rec["stale_c"]), ("irrelevant", rec["irr_c"]),
                  ("bridge", [rec["b"]]), ("bridge_stale", rec["stale_b"]))
    hits = [label for label, names in groups if words & stems(names)]
    return hits[0] if len(hits) == 1 else "other"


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
        r.pop("base_knowledge")
        recs[r["id"]] = r
    lab = {}
    for line in (data / args.results).open():
        x = json.loads(line)
        lab[(x["kb_id"], x["pair_id"], x["condition"], x["hop"])] = classify(x["output"], recs[x["id"].split("|")[0]], x["hop"])
    pairs = sorted({k[:2] for k in lab})
    complete = [p for p in pairs if all(p + (c, h) in lab for c in CONDS for h in ("1hop", "2hop"))]
    screened = [p for p in complete if lab[p + ("rebuild", "1hop")] == lab[p + ("rebuild", "2hop")] == "correct"]
    print(f"pairs: {len(pairs)} | complete in all conditions: {len(complete)} | "
          f"passing the pair-level screen: {len(screened)} ({len(screened) / max(len(complete), 1):.1%})")
    print(f"rebuild accuracy on all complete pairs: 1-hop "
          f"{sum(lab[p + ('rebuild', '1hop')] == 'correct' for p in complete) / len(complete):.1%}, 2-hop "
          f"{sum(lab[p + ('rebuild', '2hop')] == 'correct' for p in complete) / len(complete):.1%}")

    def rate(ps, cond, hop, label="correct"):
        return sum(lab[p + (cond, hop)] == label for p in ps) / len(ps)

    def ok(p, cond, hop):
        return lab[p + (cond, hop)] == "correct"

    def last(p, cond):
        return recs[f"kb{p[0]}_p{p[1]}_{cond}"]["r_slots"][-1] == PILE_SIZE - 1

    for title, ps in (("ALL COMPLETE PAIRS", complete), ("SCREENED PAIRS (main analysis)", screened)):
        for hop in ("1hop", "2hop"):
            print(f"\n{title}, {hop}, n={len(ps)}\ncondition " + " ".join(f"{k:>12s}" for k in LABELS[hop]))
            for cond in CONDS:
                print(f"{cond:9s} " + " ".join(f"{rate(ps, cond, hop, k):12.1%}" for k in LABELS[hop]))

    def drop(hop, hi, lo):
        return lambda ps: sum(ok(p, hi, hop) - ok(p, lo, hop) for p in ps) / len(ps)

    print("\nCONTRASTS on screened pairs (mean of per-pair values +/- 1.96 SE, 95% CI)")
    contrasts = {
        "D = [Acc(2hop,R1)-Acc(2hop,R16)] - [Acc(1hop,R1)-Acc(1hop,R16)]":
            lambda ps: drop("2hop", "R1", "R16")(ps) - drop("1hop", "R1", "R16")(ps),
        "  2-hop drop R1 -> R16": drop("2hop", "R1", "R16"),
        "  1-hop drop R1 -> R16": drop("1hop", "R1", "R16"),
        "2-hop drop R0 -> R1": drop("2hop", "R0", "R1"),
        "2-hop drop R1 -> R2": drop("2hop", "R1", "R2"),
        "2-hop drop R2 -> R4": drop("2hop", "R2", "R4"),
        "2-hop drop R4 -> R16": drop("2hop", "R4", "R16"),
        "2-hop drop rebuild -> R0": drop("2hop", "rebuild", "R0"),
        "2-hop drop rebuild -> padding": drop("2hop", "rebuild", "padding"),
        "H2  I(2hop) = Acc(padding) - Acc(R0)": drop("2hop", "padding", "R0"),
        "H2  I(1hop) = Acc(padding) - Acc(R0)": drop("1hop", "padding", "R0"),
    }
    for name, stat in contrasts.items():
        est, lo, hi = normal_ci(screened, stat)
        print(f"  {name:66s} {est:+.3f}  [{lo:+.3f}, {hi:+.3f}]")

    print("\nPOSITION of the latest relevant correction (screened)")
    for conds, name in [([c], c) for c in LEVELS[1:]] + [(LEVELS[2:], "R2-R16 pooled")]:
        for lname, want in (("last in pile", True), ("not last", False)):
            cells = [(p, c) for p in screened for c in conds if last(p, c) == want]
            if cells:
                print(f"  {name:14s} {lname:13s} n={len(cells):4d}  1-hop {sum(ok(p, c, '1hop') for p, c in cells) / len(cells):6.1%}"
                      f"   2-hop {sum(ok(p, c, '2hop') for p, c in cells) / len(cells):6.1%}"
                      f"   2-hop bridge {sum(lab[p + (c, '2hop')] == 'bridge' for p, c in cells) / len(cells):6.1%}")

    print("\nGiven a correct 1-hop answer, how often is the 2-hop answer correct? (screened)")
    for cond in LEVELS:
        ps = [p for p in screened if ok(p, cond, "1hop")]
        print(f"  {cond:4s} 1-hop correct on {len(ps):3d}/{len(screened)}; of those, 2-hop correct {rate(ps, cond, '2hop'):6.1%}")

    print("\nBY SCHEMA (screened): 2-hop accuracy")
    names = ["Team-Office-City", "Project-Analyst-Department", "Product-Vendor-Region"]
    for si in range(3):
        ps = [p for p in screened if recs[f"kb{p[0]}_p{p[1]}_rebuild"]["schema"] == si]
        if ps:
            print(f"  {names[si]:28s} n={len(ps):3d} " + " ".join(f"{c}:{rate(ps, c, '2hop'):5.0%}" for c in LEVELS))

    if args.figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xs = range(len(LEVELS))
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), sharey=True)
        ax = axes[0]
        for hop, color, marker, name in (("1hop", "#2a78d6", "o", "Single-hop (asks b)"), ("2hop", "#eb6834", "s", "Two-hop (asks c)")):
            est = [normal_ci(screened, lambda ps, c=c: rate(ps, c, hop)) for c in LEVELS]
            ax.errorbar(xs, [e[0] for e in est], yerr=[[e[0] - e[1] for e in est], [e[2] - e[0] for e in est]],
                        color=color, marker=marker, capsize=3, linewidth=2, label=name)
        ax.set_title(f"Accuracy (screened pairs, n={len(screened)})", fontsize=10)
        ax.set_ylabel("Proportion of questions")
        ax.legend(frameon=False, loc="lower left")
        ax = axes[1]
        for label, color, marker, name in (("bridge", "#7a5fc9", "^", "Stops at the latest b"),
                                           ("stale", "#b8860b", "D", "Follows a stale b to its c"),
                                           ("other", "#888888", "x", "Other")):
            ax.plot(xs, [rate(screened, c, "2hop", label) for c in LEVELS], color=color, marker=marker, linewidth=2, label=name)
        ax.set_title("Two-hop error types", fontsize=10)
        ax.legend(frameon=False, loc="upper left")
        for ax in axes:
            ax.set_xticks(list(xs))
            ax.set_xticklabels([c[1:] for c in LEVELS])
            ax.set_xlabel("Corrections to the first fact (a -> b) in a pile of 32")
            ax.set_ylim(-0.03, 1.03)
            ax.grid(axis="y", color="#dddddd", linewidth=0.6)
            ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(args.figure, dpi=200)
        print(f"\nfigure saved to {args.figure}")


if __name__ == "__main__":
    main()
