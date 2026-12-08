"""Command-line entry point:  python src/main.py register_a.csv register_b.csv matches.csv"""
import argparse
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline  # noqa: E402

DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model", "model.json")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Match company records between two registers.")
    ap.add_argument("register_a")
    ap.add_argument("register_b")
    ap.add_argument("matches_out")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="trained model JSON (default: model/model.json)")
    ap.add_argument("--diagnostics", action="store_true", help="print CPU-time / thread / network-module check")
    args = ap.parse_args(argv)
    for path in (args.register_a, args.register_b):
        if not os.path.isfile(path):
            ap.error("input file not found: %s" % path)
    t = time.perf_counter()
    pipeline.run(args.register_a, args.register_b, args.matches_out, args.model)
    if args.diagnostics:
        wall = time.perf_counter() - t
        print("diagnostics: wall %.1fs | process CPU time %.1fs | active threads %d | "
              "network modules imported: %s" % (
                  wall, time.process_time(), threading.active_count(),
                  [m for m in ("socket", "ssl", "urllib.request", "http.client", "requests") if m in sys.modules] or "none"),
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
