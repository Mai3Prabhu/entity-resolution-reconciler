"""Check 1: does the jurisdiction filter in blocking lose true pairs?

Runs blocking over the 2,500 sampled A records twice (filter on / filter off) and
compares candidate volume, true pairs found and time. Volume and time for all
50,000 A records are extrapolated (x20) from the sample, since an unfiltered
full run is slow; the A sample is the same one used for the recall figures.

    python scripts/ablate_jurisdiction.py
"""
import csv
import os
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import blocking  # noqa: E402
import normalize  # noqa: E402

D = os.path.join(ROOT, "data")
A = normalize.load_register(os.path.join(D, "register_a.csv"))
B = normalize.load_register(os.path.join(D, "register_b.csv"))
ap = {r.id: i for i, r in enumerate(A)}
bp = {r.id: i for i, r in enumerate(B)}
rows = list(csv.DictReader(open(os.path.join(D, "sample_key.csv"), newline="")))
sample = sorted({ap[r["a_record_id"]] for r in rows})
truth = {(ap[r["a_record_id"]], bp[r["b_record_id"]]) for r in rows if r["b_record_id"]}

strategies = blocking.build_strategies()
blocking.build_indexes(B, strategies)
res = {}
for label, aware in (("with filter", True), ("without filter", False)):
    t = time.perf_counter()
    cands, st = blocking.generate_candidates(A, strategies, a_positions=sample, juris_aware=aware)
    dt = time.perf_counter() - t
    found = {p for p in truth if p[1] in cands.get(p[0], ())}
    res[label] = (st.get("_union", 0), found, dt, cands)
    print("%-15s pairs(sample)=%8d  est.all-A=%6.2fM  true pairs found=%d/%d (%.4f)  time(sample)=%.2fs est.all-A=%.0fs" % (
        label, st.get("_union", 0), st.get("_union", 0) * 20 / 1e6, len(found), len(truth),
        len(found) / len(truth), dt, dt * 20))

lost = res["without filter"][1] - res["with filter"][1]
gained = res["with filter"][1] - res["without filter"][1]
print("\ntrue pairs lost because of the filter: %d   (found only without filter)" % len(lost))
print("true pairs found only WITH filter: %d" % len(gained))

# how often do true pairs disagree on jurisdiction at all?
both = [(a, b) for a, b in truth if A[a].juris and B[b].juris]
dis = [(a, b) for a, b in both if A[a].juris != B[b].juris]
print("true pairs with a known country on both sides: %d, of which countries differ: %d" % (len(both), len(dis)))
for a, b in sorted(lost)[:10]:
    print("  LOST:", A[a].name_raw, A[a].juris, "|", B[b].name_raw, B[b].juris)

# what the filter removed: candidate pairs that were cross-country
extra = res["without filter"][0] - res["with filter"][0]
print("candidate pairs removed by the filter: %d (%.1f%% of unfiltered)" % (
    extra, 100.0 * extra / res["without filter"][0]))
