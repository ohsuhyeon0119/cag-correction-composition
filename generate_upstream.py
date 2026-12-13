"""Experiment C dataset: corrections change the FIRST fact of the path (a -> b).

    python generate_upstream.py --n-kb 2 --pairs 30 --out data/upstream --tokenizer tok/tokenizer.json

Path a -r1-> b -r2-> c. The corrected fact is (a, r1, b): a's b changes several times and the
latest b is the one whose c is the 2-hop answer. The 1-hop question asks for b, the 2-hop
question asks for c. Every stale b has its own, distinct c, so a 2-hop answer that follows a
stale b is identifiable. Conditions: rebuild, R0, R1, R2, R3, R4, R8, R16 (and R32, kept from the first run) (pile size 32, random slots).
"""
import argparse
import json
import random
from pathlib import Path

from generate_dataset import (EXTRA, FILLER, PILE_SIZE, SCHEMAS, SEED, Names, build_prompt,
                              make_counter, make_padding, render, stem_of)

REL_COUNTS = [1, 4, 16, 32]   # drawn from the shared generator, in this order
EXTRA_COUNTS = [0, 2, 3, 8]    # added later; each has its own generator so the others never change
N_OFF_B = 40   # off-path b entities per schema, each with a unique c (stale b's are drawn here)
N_OFF_A = 32   # off-path a entities per schema (targets of irrelevant corrections)
CORRECTION = {
    "uses": "Update: {s} now uses {o}.",
    "managed_by": "Update: {s} is now managed by {o}.",
    "made_by": "Update: {s} is now made by {o}.",
}
Q_1HOP = ["Which office does {a} use?", "Which analyst manages {a}?", "Which vendor makes {a}?"]


def build_kb(rng, names, count, n_pairs, target_tokens):
    facts, filler, pairs, off_a, off_b, answers = {}, {}, [], {}, {}, {}
    per_schema = -(-n_pairs // len(SCHEMAS))
    for si, sc in enumerate(SCHEMAS):
        off_b[si], off_a[si] = [], []
        for _ in range(N_OFF_B):   # unique c per off-path b
            b = names.new(sc["b"])
            facts[(b, sc["r2"])] = names.new(sc["c"])
            filler[b] = FILLER[sc["b"]](rng)
            off_b[si].append(b)
        for _ in range(N_OFF_A):
            a = names.new(sc["a"])
            facts[(a, sc["r1"])] = rng.choice(off_b[si])
            filler[a] = FILLER[sc["a"]](rng)
            off_a[si].append(a)
        answers[si] = [names.new(sc["c"]) for _ in range(per_schema)]
    for i in range(n_pairs):
        si = i % len(SCHEMAS)
        sc = SCHEMAS[si]
        a, b, c = names.new(sc["a"]), names.new(sc["b"]), answers[si][i // len(SCHEMAS)]
        facts[(a, sc["r1"])] = b
        facts[(b, sc["r2"])] = c
        filler[a], filler[b] = FILLER[sc["a"]](rng), FILLER[sc["b"]](rng)
        pairs.append(dict(pair_id=i, schema=si, a=a, b=b, c=c,
                          q_1hop=Q_1HOP[si].format(a=a), q_2hop=sc["q2"].format(a=a)))
    kb = dict(facts=facts, filler=filler, pairs=pairs, off_a=off_a, off_b=off_b, extras=[])
    while count and count(render(kb, facts)) < target_tokens:
        for _ in range(5):
            kind = rng.choice(list(EXTRA))
            name = names.new(kind)
            kb["extras"].append(f"{name} {EXTRA[kind](rng)}. {name} was registered in {rng.randint(1950, 2020)}.")
    return kb


def make_condition(kb, pair, n_rel, rng):
    si, sc = pair["schema"], SCHEMAS[pair["schema"]]
    a, r1, r2 = pair["a"], sc["r1"], sc["r2"]
    facts, base = kb["facts"], dict(kb["facts"])
    chosen = rng.sample(kb["off_a"][si], PILE_SIZE - n_rel)
    irr_b = [facts[(oa, r1)] for oa in chosen]
    stale = rng.sample([b for b in kb["off_b"][si] if b not in irr_b], n_rel)
    free = [b for b in kb["off_b"][si] if b not in irr_b and b not in stale]
    irr = []
    for oa, cur in zip(chosen, irr_b):
        base[(oa, r1)] = rng.choice(free)
        irr.append(CORRECTION[r1].format(s=oa, o=cur))
    rel = []
    if n_rel:
        base[(a, r1)] = stale[0]
        rel = [CORRECTION[r1].format(s=a, o=b) for b in stale[1:] + [pair["b"]]]
    rng.shuffle(irr)
    r_slots = sorted(rng.sample(range(PILE_SIZE), n_rel))
    irr_iter, rel_iter = iter(irr), iter(rel)
    pile = [("R", next(rel_iter)) if s in r_slots else ("I", next(irr_iter)) for s in range(PILE_SIZE)]
    irr_b = sorted(set(irr_b))
    return dict(base=base, pile=pile, r_slots=r_slots, subjects=chosen + [a],
                stale_b=stale, stale_c=[facts[(b, r2)] for b in stale],
                irr_b=irr_b, irr_c=[facts[(b, r2)] for b in irr_b])


def verify(kb, pair, cond, n_rel):
    sc = SCHEMAS[pair["schema"]]
    r1, r2 = sc["r1"], sc["r2"]
    all_b = kb["off_b"][pair["schema"]] + [pair["b"]]
    lookup = {CORRECTION[r1].format(s=s, o=b): (s, b) for s in cond["subjects"] for b in all_b}
    state = dict(cond["base"])
    for _, sent in cond["pile"]:
        s, b = lookup[sent]
        state[(s, r1)] = b
    assert state == kb["facts"], "pile does not restore the latest KB"
    assert state[(state[(pair["a"], r1)], r2)] == pair["c"]
    assert len(cond["pile"]) == PILE_SIZE and sum(k == "R" for k, _ in cond["pile"]) == n_rel
    assert not n_rel or [t for k, t in cond["pile"] if k == "R"][-1] == CORRECTION[r1].format(s=pair["a"], o=pair["b"])
    values = [pair["c"]] + cond["stale_c"] + cond["irr_c"]
    assert len(set(values)) == len(values), "answer, stale and irrelevant c values must be distinct"
    assert not set(cond["stale_b"]) & set(cond["irr_b"]) and pair["b"] not in cond["stale_b"] + cond["irr_b"]
    assert all(stem_of(b) not in pair["q_2hop"] + pair["q_1hop"] for b in [pair["b"]] + cond["stale_b"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-kb", type=int, default=2)
    ap.add_argument("--pairs", type=int, default=30)
    ap.add_argument("--out", default="data/upstream")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--target-tokens", type=int, default=6000)
    args = ap.parse_args()
    count_tok = make_counter(args.tokenizer)
    count = count_tok or (lambda s: len(s.split()))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lengths, spreads, n_rec = {}, [], 0
    with open(out / "contexts.jsonl", "w") as f:
        for kb_id in range(args.n_kb):
            rng = random.Random(SEED * 1000 + 500 + kb_id)
            names = Names(rng, count_tok)
            kb = build_kb(rng, names, count_tok, args.pairs, args.target_tokens)
            # Padding has its own generator and name source, so adding it leaves everything else unchanged.
            pad_rng = random.Random(f"pad-{kb_id}")
            pad_names = Names(pad_rng, count_tok)
            pad_names.used = set(names.used)
            latest_text = render(kb, kb["facts"])
            for pair in kb["pairs"]:
                conds = {"rebuild": (latest_text, "", {})}
                for n_rel in REL_COUNTS:
                    c = make_condition(kb, pair, n_rel, rng)
                    verify(kb, pair, c, n_rel)
                    conds[f"R{n_rel}"] = (render(kb, c["base"]), "\n".join(s for _, s in c["pile"]),
                                          {k: c[k] for k in ("stale_b", "stale_c", "irr_b", "irr_c", "r_slots")})
                for n_rel in EXTRA_COUNTS:
                    seed = f"r0-{kb_id}-{pair['pair_id']}" if n_rel == 0 else f"r{n_rel}-{kb_id}-{pair['pair_id']}"
                    c = make_condition(kb, pair, n_rel, random.Random(seed))
                    verify(kb, pair, c, n_rel)
                    conds[f"R{n_rel}"] = (render(kb, c["base"]), "\n".join(s for _, s in c["pile"]),
                                          {k: c[k] for k in ("stale_b", "stale_c", "irr_b", "irr_c", "r_slots")})
                padding = make_padding(pad_names, pad_rng, count, count(conds["R0"][1]))
                assert stem_of(pair["a"]) not in padding and stem_of(pair["b"]) not in padding
                conds["padding"] = (latest_text, padding, {})
                pair_lengths = []
                for cname, (base_text, add_text, meta) in conds.items():
                    rec = dict(id=f"kb{kb_id}_p{pair['pair_id']}_{cname}", kb_id=kb_id, pair_id=pair["pair_id"],
                               schema=pair["schema"], condition=cname, a=pair["a"], b=pair["b"],
                               answer_1hop=pair["b"], answer_2hop=pair["c"],
                               q_1hop=pair["q_1hop"], q_2hop=pair["q_2hop"],
                               stale_b=meta.get("stale_b", []), stale_c=meta.get("stale_c", []),
                               irr_b=meta.get("irr_b", []), irr_c=meta.get("irr_c", []),
                               r_slots=meta.get("r_slots", []),
                               base_knowledge=base_text, additional_context=add_text)
                    rec["n_ctx"] = count(build_prompt(rec, "2hop"))
                    lengths.setdefault(cname, []).append(rec["n_ctx"])
                    if cname != "rebuild":
                        pair_lengths.append(rec["n_ctx"])
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n_rec += 1
                spreads.append(max(pair_lengths) - min(pair_lengths))
    print(f"wrote {n_rec} contexts for {args.n_kb * args.pairs} pairs -> {out / 'contexts.jsonl'}")
    for cname, v in lengths.items():
        print(f"  {cname:8s} min={min(v)} max={max(v)}")
    print(f"within-pair spread across R conditions: max={max(spreads)}")


if __name__ == "__main__":
    main()
