"""pipeline.py - the production pipeline: two CSVs in, matches.csv out.

    load + normalize -> build B indexes -> (per chunk of A) candidates -> prune/score
    -> threshold -> write (a_id, b_id) with the ORIGINAL record ids

Uses the shipped model (model/model.json). No labels, no training, no network.
"""
import csv
import json
import os
import sys
import time

import blocking
import matcher
import normalize
import scoring
import features

CHUNK = 4000   # A records handled at a time: keeps candidate memory small


def load_model(path):
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    model = scoring.FSModel.from_dict(doc["model"])
    if tuple(model.features) != tuple(features.FEATURES) or list(model.n_levels) != list(features.N_LEVELS):
        raise SystemExit("model file does not match the feature definitions in features.py")
    return model, float(doc["threshold"]), bool(doc.get("use_registry", True))


def run(a_path, b_path, out_path, model_path, log=None):
    log = log or (lambda msg: print(msg, file=sys.stderr))
    clock = time.perf_counter
    t0 = clock()
    model, threshold, use_registry = load_model(model_path)

    A, sa = normalize.load_register_with_stats(a_path)
    B, sb = normalize.load_register_with_stats(b_path)
    for name, st in (("A", sa), ("B", sb)):
        if st["skipped_no_id"]:
            log("WARNING: register %s: %d row(s) without a record_id cannot be output and were skipped"
                % (name, st["skipped_no_id"]))
        if st["ragged_rows"]:
            log("note: register %s: %d row(s) had a wrong number of fields (kept, missing = unknown)"
                % (name, st["ragged_rows"]))
    t1 = clock()

    strategies = blocking.build_strategies(use_registry=use_registry)
    blocking.build_indexes(B, strategies)
    t2 = clock()

    pairs = []
    n_cand = 0
    t_block = 0.0
    timers = {}
    for start in range(0, len(A), CHUNK):
        c0 = clock()
        cands, _ = blocking.generate_candidates(A, strategies, a_positions=range(start, min(start + CHUNK, len(A))))
        t_block += clock() - c0
        n_cand += sum(len(v) for v in cands.values())
        pairs += matcher.match_pairs(A, B, cands, model, threshold, use_registry, timers)

    # Output: original ids, one row per distinct pair, sorted -> deterministic.
    out = sorted({(A[a].id, B[b].id) for a, b, _ in pairs})
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f, lineterminator="\n").writerows(out)
    t3 = clock()

    log("records: A=%d B=%d | candidate pairs %d | matches written %d" % (len(A), len(B), n_cand, len(out)))
    log("time: load+normalize %.1fs | build indexes %.1fs | candidates %.1fs | "
        "features %.1fs | scoring %.1fs | write %.1fs | total %.1fs" % (
            t1 - t0, t2 - t1, t_block, timers.get("cheap", 0) + timers.get("name", 0),
            timers.get("score", 0), 0.0, t3 - t0))
    return len(out)
