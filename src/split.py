"""split.py - reproducible development / held-out split, by A record id.

Every A id is ranked by sha256(salt + id); the first 70% of that ranking is
'dev', the rest 'heldout'. Properties that matter:
  * deterministic - same ids + same salt -> same split on any machine / Python;
  * independent of file order and of any model or feature;
  * grouped - the unit is the A id, so every B match of one A record (some A
    records have 2-3 matches) lands in the same split. No leakage between splits.
Standard library only.
"""
import csv
import hashlib

SALT = "reconciler-split-v1"


def assign_split(a_ids, dev_fraction=0.7, salt=SALT):
    """-> {a_id: 'dev' | 'heldout'}; exactly round(dev_fraction*n) go to dev."""
    ranked = sorted(set(a_ids), key=lambda i: hashlib.sha256((salt + i).encode()).hexdigest())
    n_dev = round(dev_fraction * len(ranked))
    return {i: ("dev" if k < n_dev else "heldout") for k, i in enumerate(ranked)}


def read_key(path):
    """sample_key.csv -> (set of sampled A ids, set of true (a_id, b_id) pairs).
    Rows with a blank b_record_id mean 'this A has no match'."""
    a_ids, pairs = set(), set()
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            a_ids.add(row["a_record_id"])
            if row["b_record_id"]:
                pairs.add((row["a_record_id"], row["b_record_id"]))
    return a_ids, pairs


def write_split(split, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["a_record_id", "split"])
        for a_id in sorted(split):
            w.writerow([a_id, split[a_id]])


def read_split(path):
    with open(path, newline="", encoding="utf-8") as f:
        return {r["a_record_id"]: r["split"] for r in csv.DictReader(f)}
