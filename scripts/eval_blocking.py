"""Stage-2 evaluation: how many candidates does blocking produce, how many true
pairs (from sample_key.csv) does it keep, and how long does it take?

    python scripts/eval_blocking.py [--data data] [--no-registry] [--misses 25]
        [--token-df N] [--qgram-df N] [--qgram-min N] [--date-df N] [--city-year-df N]

Recall here means: of the true (A,B) pairs in sample_key.csv, the fraction that
appear among the candidate pairs. A pair blocking misses can never be recovered
by the scorer, so this is an upper bound on final recall.
"""
import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import blocking  # noqa: E402
import normalize  # noqa: E402


def load_key(path):
    """-> list of (a_id, b_id) true pairs; A ids with a blank B have no match."""
    pairs, a_sample = [], set()
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            a_sample.add(row["a_record_id"])
            if row["b_record_id"]:
                pairs.append((row["a_record_id"], row["b_record_id"]))
    return pairs, a_sample


def trigram_jaccard(x, y):
    def g(s):
        s = " " + s + " "
        return {s[i:i + 3] for i in range(len(s) - 2)}
    p, q = g(x), g(y)
    return len(p & q) / max(1, len(p | q))


def why_missed(a, b):
    """Human-readable reason a true pair was not generated."""
    if not a.tokens or not b.tokens:
        return "a name is blank"
    sim = trigram_jaccard(a.core, b.core)
    if sim < 0.3:
        return "names share nothing (sim %.2f)" % sim
    return "similar names (sim %.2f) but no key matched" % sim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(os.path.dirname(__file__), "..", "data"))
    ap.add_argument("--no-registry", action="store_true")
    ap.add_argument("--no-juris", action="store_true", help="disable the country filter")
    ap.add_argument("--misses", type=int, default=25)
    ap.add_argument("--token-df", type=int, default=25)
    ap.add_argument("--qgram-df", type=int, default=60)
    ap.add_argument("--qgram-min", type=int, default=4)
    ap.add_argument("--date-df", type=int, default=30)
    ap.add_argument("--address-df", type=int, default=10)
    ap.add_argument("--city-year-df", type=int, default=30)
    ap.add_argument("--per-strategy", action="store_true", help="also run each strategy alone")
    args = ap.parse_args()

    # ---- 1. normalization timing
    t = time.perf_counter()
    A = normalize.load_register(os.path.join(args.data, "register_a.csv"))
    B = normalize.load_register(os.path.join(args.data, "register_b.csv"))
    t_norm = time.perf_counter() - t

    a_pos = {r.id: i for i, r in enumerate(A)}
    b_pos = {r.id: i for i, r in enumerate(B)}
    true_pairs, a_sample = load_key(os.path.join(args.data, "sample_key.csv"))
    truth = {(a_pos[a], b_pos[b]) for a, b in true_pairs}

    strategies = blocking.build_strategies(
        use_registry=not args.no_registry, token_df=args.token_df, qgram_df=args.qgram_df,
        qgram_min=args.qgram_min, date_df=args.date_df, address_df=args.address_df,
        city_year_df=args.city_year_df)
    juris_aware = not args.no_juris

    # ---- 2. blocking timing (index build and querying reported separately)
    t = time.perf_counter()
    blocking.build_indexes(B, strategies)
    t_build = time.perf_counter() - t
    t = time.perf_counter()
    cands, stats = blocking.generate_candidates(A, strategies, juris_aware=juris_aware)
    t_query = time.perf_counter() - t

    total = stats.get("_union", 0)
    per_a = [len(v) for v in cands.values()]
    hit = {p for p in truth if p[1] in cands.get(p[0], ())}
    a_with = {a for a, _ in truth}
    a_hit = {a for a, b in hit}

    print("records: A=%d B=%d   key: %d true pairs over %d matched A (%d sampled A)" % (
        len(A), len(B), len(truth), len(a_with), len(a_sample)))
    print("\n== TIMING")
    print("  normalization (read+clean 100k rows): %.2fs" % t_norm)
    print("  blocking: build indexes %.2fs + query all A %.2fs = %.2fs" % (
        t_build, t_query, t_build + t_query))
    print("\n== VOLUME")
    print("  distinct candidate pairs: %d  (%.1f per A, max %d; brute force = 2.5e9, reduction x%.0f)" % (
        total, total / len(A), max(per_a), len(A) * len(B) / max(total, 1)))
    print("  A records with zero candidates: %d" % (len(A) - len(cands)))
    print("\n== UNION RECALL on sample_key")
    print("  pair-level: %d/%d = %.4f     A-level (any true B found): %d/%d = %.4f" % (
        len(hit), len(truth), len(hit) / len(truth), len(a_hit), len(a_with), len(a_hit) / len(a_with)))

    print("\n== PER STRATEGY (alone)   proposed pairs over all A | recall | unique recall (lost if removed)")
    for s in strategies:
        if args.per_strategy:
            c_alone, st = blocking.generate_candidates(A, [s], juris_aware=juris_aware)
            h = sum(1 for p in truth if p[1] in c_alone.get(p[0], ()))
            others = [x for x in strategies if x is not s]
            c_oth, _ = blocking.generate_candidates(A, others, a_positions=sorted(a_with), juris_aware=juris_aware)
            h_oth = sum(1 for p in truth if p[1] in c_oth.get(p[0], ()))
            print("  %-13s %9d | %.4f | %d pairs" % (s.name, st.get(s.name, 0), h / len(truth), len(hit) - h_oth))
        else:
            print("  %-13s %9d proposed (use --per-strategy for recall)" % (s.name, stats.get(s.name, 0)))

    missed = sorted(truth - hit)
    print("\n== MISSED PAIRS: %d" % len(missed))
    reasons = {}
    for ai, bi in missed:
        reasons.setdefault(why_missed(A[ai], B[bi]).split(" (")[0], []).append((ai, bi))
    for k, v in sorted(reasons.items(), key=lambda kv: -len(kv[1])):
        print("  %3d  %s" % (len(v), k))
    for ai, bi in missed[:args.misses]:
        a, b = A[ai], B[bi]
        print("  - %s | %s | %s | %s | %s" % (a.id, a.name_raw, a.juris, a.city_raw or "-", a.date or a.year or "-"))
        print("    %s | %s | %s | %s | %s   -> %s" % (b.id, b.name_raw, b.juris, b.city_raw or "-", b.date or b.year or "-", why_missed(a, b)))


if __name__ == "__main__":
    main()
