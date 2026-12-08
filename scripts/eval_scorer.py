"""Stage-3 evaluation of the Fellegi-Sunter scorer.

    python scripts/eval_scorer.py                 # development work only (CV on dev)
    python scripts/eval_scorer.py --timing        # + full 50k x 50k feature/scoring timing
    python scripts/eval_scorer.py --heldout       # + ONE look at the held-out 30%

Everything that is fitted or chosen (m/u probabilities, thresholds) uses DEV rows
only. Held-out rows are scored by the finished dev model, nothing more.
"""
import argparse
import hashlib
import os
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import blocking, decision, features, normalize, scoring, split  # noqa: E402

D = os.path.join(ROOT, "data")


def make_model(use_registry):
    return scoring.FSModel(features.FEATURES, features.N_LEVELS,
                           positive_only=("registry",) if use_registry else ())


def fit_and_threshold(rows, truth, n_true):
    """rows: [(ai, bi, levels)] -> fitted model, threshold, best dev F1 on these rows."""
    pos = [r[2] for r in rows if (r[0], r[1]) in truth]
    neg = [r[2] for r in rows if (r[0], r[1]) not in truth]
    model = make_model(True).fit(pos, neg)
    scores = [model.score(r[2]) for r in rows]
    labels = [1 if (r[0], r[1]) in truth else 0 for r in rows]
    thr, best = decision.pick_threshold(scores, labels, n_true)
    return model, thr, best


def report(tag, tp, n_pred, n_true):
    p, r, f = decision.prf(tp, n_pred, n_true)
    print("  %-34s precision %.4f  recall %.4f  F1 %.4f   (TP %d, predicted %d, true %d)" % (
        tag, p, r, f, tp, n_pred, n_true))
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout", action="store_true")
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    t = time.perf_counter()
    A = normalize.load_register(os.path.join(D, "register_a.csv"))
    B = normalize.load_register(os.path.join(D, "register_b.csv"))
    t_norm = time.perf_counter() - t
    ap_, bp_ = ({r.id: i for i, r in enumerate(R)} for R in (A, B))
    _, key_pairs = split.read_key(os.path.join(D, "sample_key.csv"))
    sp = split.read_split(os.path.join(ROOT, "splits", "split_70_30.csv"))
    truth = {(ap_[a], bp_[b]) for a, b in key_pairs}
    part = {name: {ap_[a] for a, s in sp.items() if s == name} for name in ("dev", "heldout")}
    n_true = {n: sum(1 for a, _ in truth if a in ids) for n, ids in part.items()}
    print("dev: %d A, %d true pairs | held-out: %d A, %d true pairs" % (
        len(part["dev"]), n_true["dev"], len(part["heldout"]), n_true["heldout"]))

    results = {}
    for use_registry in (True, False):
        cfg = "WITH registry" if use_registry else "WITHOUT registry"
        print("\n================ %s ================" % cfg)
        strategies = blocking.build_strategies(use_registry=use_registry)
        blocking.build_indexes(B, strategies)
        sample = sorted(part["dev"] | part["heldout"])
        cands, _ = blocking.generate_candidates(A, strategies, a_positions=sample)
        rows = [(ai, bi, features.pair_levels(A[ai], B[bi], use_registry))
                for ai, cs in cands.items() for bi in sorted(cs)]
        dev_rows = [r for r in rows if r[0] in part["dev"]]
        ho_rows = [r for r in rows if r[0] in part["heldout"]]
        n_pos = sum(1 for r in dev_rows if (r[0], r[1]) in truth)
        print("dev candidate pairs: %d  (positives %d, negatives %d); blocking recall on dev %.4f" % (
            len(dev_rows), n_pos, len(dev_rows) - n_pos, n_pos / n_true["dev"]))

        # ---- grouped k-fold CV inside dev (folds are sets of A ids)
        ranked = sorted(part["dev"], key=lambda a: hashlib.sha256(("cv" + A[a].id).encode()).hexdigest())
        fold_of = {a: i % args.folds for i, a in enumerate(ranked)}
        tp = npred = 0
        fold_f1 = []
        for k in range(args.folds):
            train = [r for r in dev_rows if fold_of[r[0]] != k]
            test = [r for r in dev_rows if fold_of[r[0]] == k]
            n_tr = sum(1 for a, _ in truth if a in part["dev"] and fold_of[a] != k)
            model, thr, _ = fit_and_threshold(train, truth, n_tr)
            pred = {(r[0], r[1]) for r in test if model.score(r[2]) >= thr}
            tru = {p for p in truth if p[0] in part["dev"] and fold_of[p[0]] == k}
            fp_, fr_, ff_, ftp = decision.metrics(pred, tru)
            fold_f1.append(ff_); tp += ftp; npred += len(pred)
        print("DEV, %d-fold grouped CV (fit + threshold chosen on the other folds each time):" % args.folds)
        f_cv = report("pooled over folds", tp, npred, n_true["dev"])
        print("  per-fold F1: %s" % " ".join("%.3f" % x for x in fold_f1))

        # ---- final dev model
        model, thr, best = fit_and_threshold(dev_rows, truth, n_true["dev"])
        pred = {(r[0], r[1]) for r in dev_rows if model.score(r[2]) >= thr}
        print("DEV, final model refit on all dev (optimistic, same data): threshold %.2f" % thr)
        report("dev resubstitution", len(pred & truth), len(pred), n_true["dev"])
        results[use_registry] = dict(model=model, thr=thr, cv=f_cv, ho_rows=ho_rows,
                                     dev_rows=dev_rows, strategies=strategies)

        if use_registry:
            print("\nLearned weights (log2 likelihood ratio; + = evidence for a match):")
            print("  %-13s %-38s %7s %7s %8s" % ("feature", "level", "m", "u", "weight"))
            for f, name in enumerate(features.FEATURES):
                for l in range(1, features.N_LEVELS[f]):
                    if model.m[f][l] < 0.002 and model.u[f][l] < 0.002: continue
                    print("  %-13s %-38s %7.3f %7.4f %+8.2f" % (
                        name, features.LEVELS[name][l], model.m[f][l], model.u[f][l], model.weights[f][l]))
            # one-to-many diagnostic: keep only the best-scoring B per A
            best_b = {}
            for r in dev_rows:
                s = model.score(r[2])
                if s >= thr and (r[0] not in best_b or s > best_b[r[0]][0]):
                    best_b[r[0]] = (s, r[1])
            p1 = {(a, v[1]) for a, v in best_b.items()}
            print("\nDiagnostic - force one-B-per-A (dev, same threshold):")
            report("best-per-A only", len(p1 & truth), len(p1), n_true["dev"])
            report("all pairs >= threshold (ours)", len(pred & truth), len(pred), n_true["dev"])
            multi = sum(1 for a in part["dev"] if sum(1 for p in truth if p[0] == a) > 1)
            print("  (A records with >1 true match in dev: %d)" % multi)

            # error analysis on dev
            fps = [r for r in dev_rows if (r[0], r[1]) not in truth and model.score(r[2]) >= thr]
            fps.sort(key=lambda r: -model.score(r[2]))
            fns = [r for r in dev_rows if (r[0], r[1]) in truth and model.score(r[2]) < thr]
            fns.sort(key=lambda r: -model.score(r[2]))
            print("\nDev errors: %d false positives, %d false negatives among candidates" % (len(fps), len(fns)))
            for tag, lst in (("FALSE POSITIVE", fps[:4]), ("FALSE NEGATIVE", fns[:4])):
                for r in lst:
                    a, b = A[r[0]], B[r[1]]
                    print("  %s score %.1f: %s | %s %s %s || %s | %s %s %s" % (
                        tag, model.score(r[2]), a.name_raw, a.juris, a.city_raw, a.date or a.year or "",
                        b.name_raw, b.juris, b.city_raw, b.date or b.year or ""))

    print("\n================ REGISTRY ABLATION (dev CV F1) ================")
    print("  with registry %.4f | without %.4f | difference %+.4f" % (
        results[True]["cv"], results[False]["cv"], results[True]["cv"] - results[False]["cv"]))

    if args.heldout:
        print("\n================ HELD-OUT 30%% (untouched until now) ================")
        for use_registry in (True, False):
            R = results[use_registry]
            pred = {(r[0], r[1]) for r in R["ho_rows"] if R["model"].score(r[2]) >= R["thr"]}
            report("with registry" if use_registry else "without registry", len(pred & truth), len(pred), n_true["heldout"])

    if args.timing:
        import matcher
        R = results[True]
        S = R["strategies"]; model = R["model"]; thr = R["thr"]
        blocking.build_indexes(B, S)
        tm = {}
        t_cand = 0.0
        accepted = []
        CH = 4000
        for start in range(0, len(A), CH):
            t0 = time.perf_counter()
            cands, _ = blocking.generate_candidates(A, S, a_positions=range(start, min(start + CH, len(A))))
            t_cand += time.perf_counter() - t0
            accepted += matcher.match_pairs(A, B, cands, model, thr, True, tm)
        t_feat = tm["cheap"] + tm["name"]
        print("\n================ FULL-RUN TIMING (50k x 50k, one core) ================")
        print("  normalization %.1fs | candidates %.1fs | feature extraction %.1fs (cheap fields+prune %.1fs, name features %.1fs) | scoring %.1fs" % (
            t_norm, t_cand, t_feat, tm["cheap"], tm["name"], tm["score"]))
        print("  total %.1fs; %d candidate pairs, %d survived pruning (%.0f%% pruned); %d accepted at threshold %.2f" % (
            t_norm + t_cand + t_feat + tm["score"], tm["pairs"], tm["survivors"],
            100 * (1 - tm["survivors"] / tm["pairs"]), len(accepted), thr))
        # losslessness check on the sampled A records: pruned matcher == unpruned scoring
        sample = part["dev"] | part["heldout"]
        un = {(r[0], r[1]) for r in R["dev_rows"] + R["ho_rows"] if model.score(r[2]) >= thr}
        pr = {(a_, b_) for a_, b_, _ in accepted if a_ in sample}
        print("  pruning lossless on the 2,500 sampled A: unpruned %d pairs, pruned %d pairs, identical: %s" % (
            len(un), len(pr), un == pr))


if __name__ == "__main__":
    main()
