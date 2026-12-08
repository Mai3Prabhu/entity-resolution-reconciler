"""Is sample_key.csv COMPLETE for the sampled A records?

Stage 3 treats every candidate pair that is not in the key as a negative. That is
only valid if the key lists ALL true B matches of a sampled A record. We cannot
prove it, but we can look for evidence AGAINST it: unlisted candidate pairs that
look unmistakably like the same company. Uses dev A ids only.
"""
import os, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import blocking, normalize, split  # noqa: E402

D = os.path.join(ROOT, "data")
A = normalize.load_register(os.path.join(D, "register_a.csv"))
B = normalize.load_register(os.path.join(D, "register_b.csv"))
ap = {r.id: i for i, r in enumerate(A)}; bp = {r.id: i for i, r in enumerate(B)}
_, pairs = split.read_key(os.path.join(D, "sample_key.csv"))
sp = split.read_split(os.path.join(ROOT, "splits", "split_70_30.csv"))
dev = sorted(ap[a] for a, s in sp.items() if s == "dev")
truth = {(ap[a], bp[b]) for a, b in pairs}

S = blocking.build_strategies(); blocking.build_indexes(B, S)
cands, _ = blocking.generate_candidates(A, S, a_positions=dev)

def dates_conflict(a, b):
    return bool(a.date and b.date and a.date != b.date) or bool(a.year and b.year and a.year != b.year)

# Test 1: same registry digits but not in key
t1 = [(ai, bi) for ai, cs in cands.items() for bi in cs
      if A[ai].ref and A[ai].ref == B[bi].ref and (ai, bi) not in truth]
n1 = sum(1 for ai, cs in cands.items() for bi in cs if A[ai].ref and A[ai].ref == B[bi].ref)
print("1. unlisted pairs with identical registry digits: %d of %d such pairs" % (len(t1), n1))

# Test 2: identical normalized name, no conflicting date/country, but not in key
t2 = [(ai, bi) for ai, cs in cands.items() for bi in cs
      if (ai, bi) not in truth and A[ai].name and A[ai].name == B[bi].name
      and not dates_conflict(A[ai], B[bi])]
n2 = sum(1 for ai, cs in cands.items() for bi in cs
         if A[ai].name and A[ai].name == B[bi].name and not dates_conflict(A[ai], B[bi]))
print("2. unlisted pairs with identical name and no date conflict: %d of %d such pairs" % (len(t2), n2))
for ai, bi in t2[:8]:
    a, b = A[ai], B[bi]
    print("   ", a.name_raw, a.juris, a.city_raw, a.date or a.year, "|", b.name_raw, b.juris, b.city_raw, b.date or b.year)

# Test 3: when the key lists several B for one A, are those B records near-twins of each
# other, and are there other near-twins of them left unlisted?
from rapidfuzz import fuzz
t3 = 0; tw = 0
by_a = {}
for ai, bi in truth:
    if ai in set(dev): by_a.setdefault(ai, []).append(bi)
for ai, bs in by_a.items():
    for bi in bs:
        for bj in cands.get(ai, ()):
            if bj not in bs and fuzz.ratio(B[bi].core, B[bj].core) >= 97 and B[bi].juris == B[bj].juris \
               and not dates_conflict(B[bi], B[bj]):
                t3 += 1
print("3. unlisted candidates that are near-twins (>=97%% name, same country, no date conflict) of a listed match: %d" % t3)
print("   (listed matches checked: %d across %d A records)" % (sum(len(v) for v in by_a.values()), len(by_a)))
