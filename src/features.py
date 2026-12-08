"""features.py - turn a candidate pair (A record, B record) into 6 small categorical
'comparison levels', one per field (name and word-overlap are one joint feature).

Why categorical levels and not raw similarity numbers? The Fellegi-Sunter model
asks, for each field, "how much more likely is this LEVEL of agreement among true
matches than among non-matches?". Levels make that question countable.

Level 0 ALWAYS means "missing / cannot compare" (either side blank or junk). It is
a different thing from "differs", and scoring gives it zero weight (no evidence).
The cut-offs below were fixed in advance from what we saw in the data profile
(typo-level similarity ~90+, abbreviations, etc.); they are NOT tuned on labels.
"""
from rapidfuzz import fuzz

FEATURES = ("name+words", "city", "address", "jurisdiction", "date", "registry")

# Name edit-similarity band x word-overlap band are ONE joint feature ("name+words"),
# because the two move together (an exact name has the same word set): scoring them
# as separate independent features would count the same evidence twice.
NAME_BANDS = ("exact", "very close (>=92)", "close (>=85)", "similar (>=75)",
              "weak (>=60)", "different (<60)")
WORD_BANDS = ("same word set", "most words shared (>=0.67)", "some words shared (>=0.34)",
              "one word shared", "no word shared")
_JOINT = ["missing"] + ["name %s + %s" % (n, w) for n in NAME_BANDS for w in WORD_BANDS]

# human-readable label of each level, index = level number
LEVELS = {
    "name+words": tuple(_JOINT),
    "city": ("missing", "same city", "same 3-letter prefix (abbreviation)", "different city"),
    "address": ("missing", "same address", "similar address (>=85)", "different address"),
    "jurisdiction": ("missing", "same country", "different country"),
    "date": ("missing", "same full date", "same year (one side year-only)",
             "same year, different day/month", "different year"),
    "registry": ("missing", "same digits", "different digits"),
}
N_LEVELS = [len(LEVELS[f]) for f in FEATURES]


def _name_band(a, b):
    """Edit-distance similarity (0-100) of the CORE names (legal suffix removed).
    fuzz.ratio = normalized Indel distance: catches typos like 'Txetiles'.
    Returns band 0..5 (see NAME_BANDS)."""
    r = fuzz.ratio(a.core, b.core, score_cutoff=60)   # below 60 -> 0 -> band 5 anyway
    if r >= 100: return 0
    if r >= 92: return 1
    if r >= 85: return 2
    if r >= 75: return 3
    if r >= 60: return 4
    return 5


def _is_subsequence(short, long_):
    it = iter(long_)
    return all(ch in it for ch in short)


def _words_match(x, y):
    """Do two DIFFERENT words plausibly mean the same word?
      prefix        'pharma' ~ 'pharmaceuticals', 'infra' ~ 'infrastructure'
      abbreviation  'bros' ~ 'brothers', 'intl' ~ 'international', 'engg' ~ 'engineering'
                    (shorter word's letters appear in order, same first letter)
      typo          'txetiles' ~ 'textiles' (edit similarity >= 85)
    Words shorter than 3 letters must be equal (too ambiguous otherwise)."""
    if len(x) > len(y):
        x, y = y, x
    if len(x) < 3:
        return False
    if y.startswith(x):
        return True
    if x[0] == y[0] and _is_subsequence(x, y):
        return True
    return len(y) >= 5 and fuzz.ratio(x, y, score_cutoff=85) >= 85


def _word_band(a, b):
    """Soft Jaccard of the word sets: shared / total, where a word counts as shared
    if equal or _words_match. Fast path: exactly equal words first; only leftover
    words are compared softly. Returns band 0..4 (see WORD_BANDS)."""
    sa, sb = set(a.tokens), set(b.tokens)
    common = sa & sb
    ra, rb = [w for w in sa if w not in common], [w for w in sb if w not in common]
    matched = len(common)
    for w in ra:
        for i, v in enumerate(rb):
            if _words_match(w, v):
                matched += 1
                del rb[i]
                break
    j = matched / (len(sa) + len(sb) - matched)
    if j >= 1: return 0
    if j >= 0.67: return 1
    if j >= 0.34: return 2
    if j > 0: return 3
    return 4


def _name_level(a, b):
    """Joint level 1..30, or 0 if either name is blank."""
    if not a.core or not b.core:
        return 0
    return 1 + _name_band(a, b) * len(WORD_BANDS) + _word_band(a, b)


def _city_level(a, b):
    if not a.city or not b.city:
        return 0
    if a.city == b.city: return 1
    if a.city_key == b.city_key: return 2      # 'sin' vs 'singapore'
    return 3


def _address_level(a, b):
    if not a.addr or not b.addr:
        return 0
    if a.addr == b.addr: return 1
    if fuzz.ratio(a.addr, b.addr, score_cutoff=85) >= 85: return 2
    return 3


def _juris_level(a, b):
    if not a.juris or not b.juris:
        return 0
    return 1 if a.juris == b.juris else 2


def _date_level(a, b):
    if not a.year or not b.year:
        return 0
    if a.year != b.year: return 4
    if a.date and b.date:
        return 1 if a.date == b.date else 3
    return 2


def _registry_level(a, b):
    if not a.ref or not b.ref:
        return 0
    return 1 if a.ref == b.ref else 2


def cheap_levels(a, b, use_registry=True):
    """The five inexpensive fields: (city, address, jurisdiction, date, registry).
    Split out so the matcher can look at them BEFORE paying for name similarity."""
    return (_city_level(a, b), _address_level(a, b), _juris_level(a, b),
            _date_level(a, b), _registry_level(a, b) if use_registry else 0)


def pair_levels(a, b, use_registry=True):
    """Tuple of 6 level numbers, in FEATURES order. use_registry=False forces the
    registry feature to 'missing' (the ablation switch)."""
    return (_name_level(a, b),) + cheap_levels(a, b, use_registry)
