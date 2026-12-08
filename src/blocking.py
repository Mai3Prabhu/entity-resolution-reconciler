"""blocking.py - candidate generation ("which B records are worth comparing to this A?").

Idea: instead of comparing 50k x 50k, build an inverted index on B
(key -> list of B record positions) and, for every A record, look up only the
B records that share at least one key with it. Several different keys are used
because each one fails on different kinds of damage; the UNION of their answers
is the candidate set. Candidates found by several keys are counted once.

Everything works with list POSITIONS (0..n-1) internally; the original record
ids are kept on the Record objects, so callers translate back with records[i].id.

Standard library only.
"""
from collections import Counter, defaultdict


class KeyStrategy:
    """One blocking strategy = a key function + how to use its index.

    key_fn(record) -> iterable of hashable keys (empty if the record has no usable
                      value for this strategy - that record is simply not blocked
                      by it, never wrongly paired).
    max_df         a (jurisdiction, key) bucket with more than this many B records
                   is ignored: a key shared by that many records says almost
                   nothing (like the word 'exports'). Keeps volume bounded.
    min_shared     how many different keys a pair must share (1 for exact keys,
                   >1 for q-grams so one lucky chunk does not create a pair).
    """

    def __init__(self, name, key_fn, max_df=100, min_shared=1):
        self.name = name
        self.key_fn = key_fn
        self.max_df = max_df
        self.min_shared = min_shared
        self.index = {}

    def build(self, b_records):
        """index[key][jurisdiction] -> [B positions].

        Partitioning by jurisdiction is what makes the 'countries must agree'
        rule free: at query time we only walk the A's own country's list plus
        the list of B records with unknown country ('')."""
        index = defaultdict(lambda: defaultdict(list))
        for pos, rec in enumerate(b_records):
            for key in self.key_fn(rec):
                index[key][rec.juris].append(pos)
        self.index = index

    def _postings(self, key, juris, juris_aware):
        by_juris = self.index.get(key)
        if not by_juris:
            return
        if juris_aware and juris:
            lists = (by_juris.get(juris), by_juris.get(""))   # same country or unknown
        else:
            lists = by_juris.values()                          # unknown A: every country
        for lst in lists:
            if lst and len(lst) <= self.max_df:
                yield lst

    def candidates(self, a_rec, juris_aware=True):
        """Set of B positions that share >= min_shared keys with `a_rec`."""
        if self.min_shared <= 1:
            out = set()
            for key in self.key_fn(a_rec):
                for lst in self._postings(key, a_rec.juris, juris_aware):
                    out.update(lst)
            return out
        counts = Counter()
        for key in set(self.key_fn(a_rec)):
            for lst in self._postings(key, a_rec.juris, juris_aware):
                counts.update(lst)
        return {pos for pos, c in counts.items() if c >= self.min_shared}


# ------------------------------------------------------------- key functions

def token_keys(r):
    """Words of the core name: {'pelika','pigments'} for 'Pelika Pigments SARL'."""
    return set(r.tokens)


def qgram_keys(r, q=4):
    """Overlapping q-letter chunks of the core name with spaces removed.
    'pelika' -> {'peli','elik','lika'}. A typo spoils at most q chunks."""
    s = r.core.replace(" ", "")
    if len(s) < q:
        return {s} if s else set()
    return {s[i:i + q] for i in range(len(s) - q + 1)}


def date_keys(r):
    """Canonical unordered full date, e.g. '1962-02-04'. Only full dates."""
    return (r.date,) if r.date else ()


def registry_keys(r):
    """Registry digits ('65319832'). Optional evidence - see build_strategies()."""
    return (r.ref,) if r.ref else ()


def address_keys(r):
    """Whole normalized address text, e.g. '400 business park dusseldorf'."""
    return (r.addr,) if r.addr else ()


def city_year_keys(r):
    """(first 3 letters of city, year): catches pairs whose name AND full date
    are unusable but city and year survive."""
    return ((r.city_key, r.year),) if r.city_key and r.year else ()


def build_strategies(use_registry=True, token_df=25, qgram_df=60, qgram_min=4,
                     date_df=30, address_df=10, city_year_df=30):
    """The default strategy list. Every cap is a parameter so it can be tuned
    against BOTH recall and candidate volume (see scripts/eval_blocking.py)."""
    strategies = [
        KeyStrategy("name_token", token_keys, max_df=token_df),
        KeyStrategy("name_qgram", qgram_keys, max_df=qgram_df, min_shared=qgram_min),
        KeyStrategy("full_date", date_keys, max_df=date_df),
        KeyStrategy("address", address_keys, max_df=address_df),
        KeyStrategy("city_year", city_year_keys, max_df=city_year_df),
    ]
    if use_registry:      # configurable on/off for the ablation experiment
        strategies.append(KeyStrategy("registry_ref", registry_keys, max_df=5))
    return strategies


# ----------------------------------------------------------------- driver

def build_indexes(b_records, strategies):
    for s in strategies:
        s.build(b_records)


def generate_candidates(a_records, strategies, a_positions=None, juris_aware=True):
    """Run every strategy for every A record and union (de-duplicate) the results.

    Returns (candidates, stats)
      candidates: {a_position: set of b_positions}   (A records with none are absent)
      stats: {strategy_name: total pairs that strategy proposed}  (before de-dup);
             the key '_union' holds the number of distinct pairs after de-dup.
    Indexes must already be built (build_indexes)."""
    positions = range(len(a_records)) if a_positions is None else a_positions
    stats = Counter()
    candidates = {}
    for ai in positions:
        a = a_records[ai]
        union = set()
        for s in strategies:
            found = s.candidates(a, juris_aware)
            stats[s.name] += len(found)
            union |= found
        if union:
            candidates[ai] = union
            stats["_union"] += len(union)
    return candidates, dict(stats)
