"""Create splits/split_70_30.csv from data/sample_key.csv (run once; commit the file)."""
import os, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import split  # noqa: E402

a_ids, pairs = split.read_key(os.path.join(ROOT, "data", "sample_key.csv"))
s = split.assign_split(a_ids)
split.write_split(s, os.path.join(ROOT, "splits", "split_70_30.csv"))
for name in ("dev", "heldout"):
    ids = {a for a, v in s.items() if v == name}
    p = [x for x in pairs if x[0] in ids]
    print("%-8s A ids=%d  true pairs=%d  A with a match=%d  A without=%d" % (
        name, len(ids), len(p), len({a for a, _ in p}), len(ids) - len({a for a, _ in p})))
# leakage check: every pair's A id is in exactly one split by construction
assert all(a in s for a, _ in pairs)
print("OK: every A id has exactly one split;", len(s), "ids")
