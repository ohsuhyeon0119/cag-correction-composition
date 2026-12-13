"""Generate the synthetic dataset: KBs, (1-hop, 2-hop) question pairs, and one context
per (pair, condition). Conditions: rebuild, padding, R0, R1, R4, R16, R32 (pile size 32).

    python generate_dataset.py --n-kb 10 --pairs 30 --out data/main --tokenizer tok/tokenizer.json

With --tokenizer (a Llama-3.1 tokenizer.json), entity names are restricted to a fixed
token count per kind and context lengths are verified. Without it, lengths are in words.
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

SEED = 42
PILE_SIZE = 32
REL_COUNTS = [0, 1, 4, 16, 32]
N_OFFPATH = 40        # off-path hop-2 facts per schema (targets of irrelevant corrections)
N_VALUES = 120        # answer-value pool per schema

INSTRUCTIONS = (
    "Answer using only the provided knowledge.\n"
    "Corrections override earlier facts. If a fact is corrected multiple times,\n"
    "use its latest version. Return only the answer entity."
)

ONSETS = ["b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z"]
VOWELS = ["a", "e", "i", "o", "u"]
CODAS = ["l", "m", "n", "r", "s", "x"]

# Path a -r1-> b -r2-> c. The target fact is (b, r2, c).
SCHEMAS = [
    dict(a="Team", b="Office", c="City", r1="uses", r2="located_in",
         q1="Which city is {b} located in?",
         q2="{a} uses an office. Which city is that office located in?"),
    dict(a="Project", b="Analyst", c="Department", r1="managed_by", r2="belongs_to",
         q1="Which department does {b} belong to?",
         q2="Which department does the analyst who manages {a} belong to?"),
    dict(a="Product", b="Vendor", c="Region", r1="made_by", r2="based_in",
         q1="Which region is {b} based in?",
         q2="In which region is the vendor that makes {a} based?"),
]
TEMPLATES = {
    "uses": ["{s} uses {o}.", "{s} works out of {o}."],
    "located_in": ["{s} is located in {o}.", "The location of {s} is {o}."],
    "managed_by": ["{s} is managed by {o}.", "The manager of {s} is {o}."],
    "belongs_to": ["{s} belongs to {o}.", "{s} is a member of {o}."],
    "made_by": ["{s} is made by {o}.", "The maker of {s} is {o}."],
    "based_in": ["{s} is based in {o}.", "The home region of {s} is {o}."],
}
CORRECTION = {
    "located_in": "Update: {s} is now located in {o}.",
    "belongs_to": "Update: {s} now belongs to {o}.",
    "based_in": "Update: {s} is now based in {o}.",
}
FILLER = {
    "Team": lambda r: f"has {r.randint(3, 40)} members",
    "Office": lambda r: f"opened in {r.randint(1950, 2020)}",
    "Project": lambda r: f"has a budget of {r.randint(10, 900)} thousand credits",
    "Analyst": lambda r: f"has {r.randint(1, 30)} years of service",
    "Product": lambda r: f"weighs {r.randint(1, 80)} kilograms",
    "Vendor": lambda r: f"employs {r.randint(20, 5000)} people",
}
# Entities unrelated to every path: used for length filler and for neutral padding.
EXTRA = {
    "Warehouse": lambda r: f"stores {r.randint(100, 9000)} crates",
    "Committee": lambda r: f"meets every {r.randint(2, 30)} days",
    "Archive": lambda r: f"holds {r.randint(50, 7000)} folders",
}


def make_counter(tokenizer_path):
    if not tokenizer_path:
        return None
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(tokenizer_path)
    return lambda s: len(tk.encode(s, add_special_tokens=False).ids)


class Names:
    """Unique invented 6-letter names; with a tokenizer, a fixed token count per kind."""

    def __init__(self, rng, count):
        self.rng, self.count, self.used, self.tlen = rng, count, set(), {}

    def _stem(self):
        return "".join(self.rng.choice(ONSETS) + self.rng.choice(VOWELS) + self.rng.choice(CODAS)
                       for _ in range(2)).capitalize()

    def new(self, kind):
        if self.count and kind not in self.tlen:
            lens = Counter(self.count(f" {kind} {self._stem()}") for _ in range(80))
            self.tlen[kind] = lens.most_common(1)[0][0]
        while True:
            stem = self._stem()
            name = f"{kind} {stem}"
            if stem in self.used or (self.count and self.count(" " + name) != self.tlen[kind]):
                continue
            self.used.add(stem)
            return name


def stem_of(name):
    return name.split()[-1]


def build_kb(rng, names, count, n_pairs, target_tokens):
    facts, filler, pairs, offpath, pools = {}, {}, [], {}, {}
    for si, sc in enumerate(SCHEMAS):
        pools[si] = [names.new(sc["c"]) for _ in range(N_VALUES)]
        offpath[si] = []
        for _ in range(N_OFFPATH):
            b = names.new(sc["b"])
            facts[(b, sc["r2"])] = rng.choice(pools[si])
            filler[b] = FILLER[sc["b"]](rng)
            offpath[si].append(b)
    for i in range(n_pairs):
        si = i % len(SCHEMAS)
        sc = SCHEMAS[si]
        a, b, c = names.new(sc["a"]), names.new(sc["b"]), rng.choice(pools[si])
        facts[(a, sc["r1"])] = b
        facts[(b, sc["r2"])] = c
        filler[a], filler[b] = FILLER[sc["a"]](rng), FILLER[sc["b"]](rng)
        pairs.append(dict(pair_id=i, schema=si, a=a, b=b, answer=c, target_fact=[b, sc["r2"], c],
                          q_1hop=sc["q1"].format(b=b), q_2hop=sc["q2"].format(a=a)))
    kb = dict(facts=facts, filler=filler, pairs=pairs, offpath=offpath, pools=pools, extras=[])

    def add_extras(n):
        for _ in range(n):
            kind = rng.choice(list(EXTRA))
            name = names.new(kind)
            kb["extras"].append(f"{name} {EXTRA[kind](rng)}. {name} was registered in {rng.randint(1950, 2020)}.")

    if count:
        while count(render(kb, facts)) < target_tokens:
            add_extras(5)
    else:
        add_extras(60)
    return kb


def render(kb, facts, layout_seed=SEED):
    """One short paragraph per subject entity, shuffled. The layout seed fixes templates and
    order, so every condition derived from one KB differs only in the swapped values."""
    rng = random.Random(layout_seed)
    paragraphs = []
    for (s, r), o in facts.items():
        sents = [rng.choice(TEMPLATES[r]).format(s=s, o=o), f"{s} {kb['filler'][s]}."]
        rng.shuffle(sents)
        paragraphs.append(" ".join(sents))
    paragraphs += kb["extras"]
    rng.shuffle(paragraphs)
    return "\n\n".join(paragraphs)


def make_condition(kb, pair, n_rel, rng):
    """Derive the stale base KB and the pile so that replaying the pile gives the latest KB.
    Values in irrelevant corrections never coincide with the answer or its stale versions."""
    si = pair["schema"]
    b, r2, latest = pair["target_fact"]
    pool, base = kb["pools"][si], dict(kb["facts"])
    eligible = [ob for ob in kb["offpath"][si] if kb["facts"][(ob, r2)] != latest]
    chosen = rng.sample(eligible, PILE_SIZE - n_rel)
    irr_values = [kb["facts"][(ob, r2)] for ob in chosen]
    banned = set(irr_values) | {latest}
    irr = []
    for ob, cur in zip(chosen, irr_values):
        old = rng.choice([v for v in pool if v not in banned])
        base[(ob, r2)] = old
        irr.append(CORRECTION[r2].format(s=ob, o=cur))
    olds = {base[(ob, r2)] for ob in chosen}
    stale, rel = [], []
    if n_rel:
        stale = rng.sample([v for v in pool if v not in banned and v not in olds], n_rel)
        base[(b, r2)] = stale[0]
        rel = [CORRECTION[r2].format(s=b, o=v) for v in stale[1:] + [latest]]
    # Every slot is random; relevant corrections only keep their temporal order.
    rng.shuffle(irr)
    r_slots = sorted(rng.sample(range(PILE_SIZE), n_rel))
    irr_iter, rel_iter = iter(irr), iter(rel)
    pile = [("R", next(rel_iter)) if slot in r_slots else ("I", next(irr_iter)) for slot in range(PILE_SIZE)]
    return dict(base=base, pile=pile, stale=stale, irr_values=sorted(set(irr_values)),
                r_slots=r_slots, irr_subjects=chosen)


def verify(kb, pair, cond, n_rel):
    sc = SCHEMAS[pair["schema"]]
    b, r2, latest = pair["target_fact"]
    state = dict(cond["base"])
    subjects = cond["irr_subjects"] + [b]
    lookup = {CORRECTION[r2].format(s=s, o=v): (s, v) for s in subjects for v in kb["pools"][pair["schema"]]}
    for _, sent in cond["pile"]:
        s, v = lookup[sent]
        state[(s, r2)] = v
    assert state == kb["facts"], "pile does not restore the latest KB"
    assert state[(state[(pair["a"], sc["r1"])], r2)] == latest
    assert len(cond["pile"]) == PILE_SIZE
    assert sum(k == "R" for k, _ in cond["pile"]) == n_rel
    rel_sents = [t for k, t in cond["pile"] if k == "R"]
    assert not n_rel or rel_sents[-1] == CORRECTION[r2].format(s=b, o=latest)
    assert not ({latest} | set(cond["stale"])) & set(cond["irr_values"])
    assert len(set(cond["stale"])) == n_rel and latest not in cond["stale"]
    pile_text = "\n".join(s for _, s in cond["pile"])
    assert stem_of(pair["a"]) not in pile_text
    assert stem_of(b) not in pair["q_2hop"] and stem_of(b) in pair["q_1hop"]


def make_padding(names, rng, count, target):
    """Sentences about fresh entities that revise nothing, matched to the pile's length.
    Optional words give sentences of several lengths so the total can land exactly."""
    def sentence():
        kind = rng.choice(list(EXTRA))
        lead = rng.choice(["Note:", "Note that", "For the record,", "As of this entry,"])
        tail = rng.choice(["", " in total", " at present", " according to the registry",
                           " according to the most recent annual registry audit"])
        return f"{lead} {names.new(kind)} {EXTRA[kind](rng)}{tail}."

    sents, misses = [], 0
    while misses < 20:
        gap = target - count("\n".join(sents))
        if gap <= 0:
            break
        sized = [(count("\n".join(sents + [c])), c) for c in (sentence() for _ in range(40))]
        base = target - gap
        lo, hi = min(n for n, _ in sized) - base, max(n for n, _ in sized) - base
        # Keep the remaining gap reachable: zero, one sentence, or at least two sentences.
        good = [c for n, c in sized if target - n == 0 or lo <= target - n <= hi or target - n >= 2 * lo]
        if good:
            sents.append(good[0])
        else:
            misses += 1
    return "\n".join(sents)


def build_prompt(rec, hop):
    return (f"[Instructions]\n{INSTRUCTIONS}\n\n[Base Knowledge]\n{rec['base_knowledge']}\n\n"
            f"[Additional Context]\n{rec['additional_context'] or '(none)'}\n\n"
            f"[Question]\n{rec['q_' + hop]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-kb", type=int, default=10)
    ap.add_argument("--pairs", type=int, default=30)
    ap.add_argument("--out", default="data/main")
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
            rng = random.Random(SEED * 1000 + kb_id)
            names = Names(rng, count_tok)
            kb = build_kb(rng, names, count_tok, args.pairs, args.target_tokens)
            latest_text = render(kb, kb["facts"])
            staged = []
            for pair in kb["pairs"]:
                assert not any(stem_of(pair["a"]) in p for p in latest_text.split("\n\n")
                               if p.count(stem_of(pair["b"])) == 2), "target paragraph mentions a"
                conds = {"rebuild": (latest_text, "", {})}
                for n_rel in REL_COUNTS:
                    c = make_condition(kb, pair, n_rel, rng)
                    verify(kb, pair, c, n_rel)
                    pile_text = "\n".join(s for _, s in c["pile"])
                    conds[f"R{n_rel}"] = (render(kb, c["base"]), pile_text, dict(
                        stale_values=c["stale"], irrelevant_values=c["irr_values"], r_slots=c["r_slots"]))
                staged.append((pair, conds))
            # Padding is drawn after every pair's corrections, so changing it never alters them.
            for pair, conds in staged:
                padding = make_padding(names, rng, count, count(conds["R0"][1]))
                assert stem_of(pair["a"]) not in padding and stem_of(pair["b"]) not in padding
                conds["padding"] = (latest_text, padding, {})
                pair_lengths = {}
                for cname, (base_text, add_text, meta) in conds.items():
                    rec = dict(id=f"kb{kb_id}_p{pair['pair_id']}_{cname}", kb_id=kb_id,
                               pair_id=pair["pair_id"], schema=pair["schema"], condition=cname,
                               a=pair["a"], b=pair["b"], answer=pair["answer"],
                               q_1hop=pair["q_1hop"], q_2hop=pair["q_2hop"],
                               stale_values=meta.get("stale_values", []),
                               irrelevant_values=meta.get("irrelevant_values", []),
                               r_slots=meta.get("r_slots", []),
                               base_knowledge=base_text, additional_context=add_text)
                    rec["n_ctx"] = count(build_prompt(rec, "2hop"))
                    pair_lengths[cname] = rec["n_ctx"]
                    lengths.setdefault(cname, []).append(rec["n_ctx"])
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n_rec += 1
                appended = [v for k, v in pair_lengths.items() if k != "rebuild"]
                spreads.append(max(appended) - min(appended))
    unit = "tokens" if count_tok else "words (no tokenizer)"
    print(f"wrote {n_rec} contexts for {args.n_kb * args.pairs} pairs -> {out / 'contexts.jsonl'}")
    print(f"prompt length in {unit}, 2-hop prompt:")
    for cname, v in lengths.items():
        print(f"  {cname:8s} min={min(v)} max={max(v)}")
    print(f"within-pair spread across padding and R conditions: max={max(spreads)}, "
          f"pairs with spread 0: {sum(s == 0 for s in spreads)}/{len(spreads)}")


if __name__ == "__main__":
    main()
