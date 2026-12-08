"""normalize.py - turn raw CSV rows into clean, comparable Record objects.

Design rule: NON-DESTRUCTIVE. We never overwrite the raw text. Every Record keeps
the original values (`name_raw`, `city_raw`, ...) next to the normalized ones, and
a missing/junk value becomes an empty string / 0 meaning "unknown" (never a value
that could be mistaken for a real mismatch).

Standard library only.
"""
import csv
import io
import re
import unicodedata
from collections import namedtuple

# One row of a register, after normalization. Fields:
#   id        original record_id (preserved untouched, e.g. "A000123")
#   name_raw  original name text
#   name      full normalized name  ("reliance industries ltd")
#   tokens    tuple of core words, legal suffix removed ("reliance", "industries")
#   core      tokens joined by space
#   legal     tuple of canonical legal-form tokens (("ltd",))
#   juris     2-letter upper-case country code, or "" if unknown
#   city      normalized city (falls back to the city found in address_line)
#   city_key  first 3 letters of city - makes "SIN" and "Singapore" equal
#   addr      normalized address text, or ""
#   year      incorporation year as int, or 0 if unknown
#   date      canonical full date "YYYY-lo-hi" (see parse_date), or ""
#   ref       registry-reference digits only, or "" if missing/meaningless
Record = namedtuple(
    "Record",
    "id name_raw name tokens core legal juris city_raw city city_key addr year date ref",
)

# ---------------------------------------------------------------- helpers

def ascii_lower(text):
    """'Düsseldorf ' -> 'dusseldorf'. Strips accents, lower-cases."""
    text = unicodedata.normalize("NFKD", text)
    return text.encode("ascii", "ignore").decode("ascii").lower().strip()


# ------------------------------------------------------------------ names

# Legal-form words, mapped to one canonical spelling so "Limited" == "Ltd".
# These are NOT removed from `name`; they are only split off into `legal`,
# because they carry little identity ("... Ltd" is on thousands of companies).
LEGAL_CANON = {
    "ltd": "ltd", "limited": "ltd",
    "pvt": "pvt", "private": "pvt",
    "pte": "pte",
    "llc": "llc", "sa": "sa", "ltda": "ltda", "gmbh": "gmbh", "plc": "plc",
    "sarl": "sarl", "fze": "fze", "nv": "nv", "bv": "bv",
    "ag": "ag", "aktiengesellschaft": "ag",
    "kk": "kk", "kabushiki": "kk", "kaisha": "kk",
    "inc": "inc", "incorporated": "inc",
    "corp": "corp", "corporation": "corp",
    "co": "co",
}


def normalize_name(raw):
    """Return (full_name, core_tokens, legal_tuple).

    Steps (each one is reversible information-wise because raw is kept):
      1. fold accents + lower-case                "ORVORN" -> "orvorn"
      2. '&' -> 'and', 'O/S' -> 'overseas'
      3. delete dots so initials collapse         "P.L.C." -> "plc", "Corp." -> "corp"
      4. other punctuation -> space, squeeze      "Mahenust  and Sons" -> one space
      5. peel legal-form words off the END only   "... pte ltd" -> legal=("pte","ltd")
         (only at the end, so 'Co' inside "Zalyer & Co Alloys" is kept in the core)
    """
    s = ascii_lower(raw)
    s = s.replace("&", " and ")
    s = re.sub(r"\bo/s\b", "overseas", s)
    s = s.replace(".", "")
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    words = s.split()
    legal = []
    while words and words[-1] in LEGAL_CANON:
        legal.append(LEGAL_CANON[words.pop()])
    legal.reverse()
    # collapse repeats produced by two-word forms ("kabushiki kaisha" -> kk kk -> kk)
    dedup = [t for i, t in enumerate(legal) if i == 0 or t != legal[i - 1]]
    return s, tuple(words), tuple(dedup)


# ------------------------------------------------------------ jurisdiction

def normalize_jurisdiction(raw):
    s = raw.strip().upper()
    return s if len(s) == 2 and s.isalpha() else ""


# ------------------------------------------------------------ city/address

def normalize_address(raw):
    """Lower-case, no accents, punctuation -> space. '' stays ''."""
    s = re.sub(r"[^a-z0-9]+", " ", ascii_lower(raw)).strip()
    return s


def city_from_address(raw):
    """Addresses look like '241 Industrial Estate, Tokyo' - the city is the part
    after the last comma. A bare word with no digits ('Fukuoka') is also a city.
    Anything else (a street with a number but no comma) gives ''."""
    raw = raw.strip()
    if not raw:
        return ""
    if "," in raw:
        return normalize_address(raw.rsplit(",", 1)[1])
    return "" if any(ch.isdigit() for ch in raw) else normalize_address(raw)


def normalize_city(city_raw, address_raw):
    """City from the city column; if empty, try the address. Returns normalized text."""
    c = normalize_address(city_raw)
    return c or city_from_address(address_raw)


# ------------------------------------------------------------------- dates

MONTHS = {m: i + 1 for i, m in enumerate(
    "jan feb mar apr may jun jul aug sep oct nov dec".split())}


def parse_date(raw):
    """Return (year, canonical_full_date).  Unknown parts are 0 / "".

    Formats seen: '1960', '1960-08-08', '08/08/1960', '8 Nov 1959'; junk: '-', 'N/A'.

    The slash format mixes DD/MM and MM/DD (even inside one country), so for any
    full date we store (year, smaller_of(a,b), larger_of(a,b)) - i.e. month and day
    as an UNORDERED pair. 02/04/1962 and 1962-04-02 both become '1962-02-04'.
    Measured on the sample: month/day never conflicted for true pairs this way.
    The price: 1962-02-04 and 1962-04-02 would also look equal (rare, acceptable).
    """
    s = raw.strip().lower()
    year = a = b = 0
    m = re.fullmatch(r"(\d{4})", s)
    if m:
        year = int(m[1])
    else:
        m = re.fullmatch(r"(\d{4})-(\d\d)-(\d\d)", s)
        if m:
            year, a, b = int(m[1]), int(m[2]), int(m[3])
        else:
            m = re.fullmatch(r"(\d\d)/(\d\d)/(\d{4})", s)
            if m:
                year, a, b = int(m[3]), int(m[1]), int(m[2])
            else:
                m = re.fullmatch(r"(\d{1,2}) ([a-z]{3}) (\d{4})", s)
                if m and m[2] in MONTHS:
                    year, a, b = int(m[3]), MONTHS[m[2]], int(m[1])
    if not (1800 <= year <= 2100):
        return 0, ""
    if a and b:
        lo, hi = min(a, b), max(a, b)
        if lo < 1 or lo > 12 or hi > 31:   # impossible month/day -> keep year only
            return year, ""
        return year, "%04d-%02d-%02d" % (year, lo, hi)
    return year, ""


# ---------------------------------------------------------- registry digits

def normalize_ref(raw, min_digits=6):
    """Keep only the digits ('B65319832' -> '65319832').

    The A/B prefix letter is registry-specific so we drop it. A value is only
    'meaningful' if it has >= min_digits digits and is not one repeated digit
    ('00000000'); otherwise we return '' (= unknown, never a mismatch)."""
    d = re.sub(r"\D", "", raw)
    if len(d) < min_digits or len(set(d)) == 1:
        return ""
    return d


# ------------------------------------------------------------------ records

def _field(row, key):
    """Value of a column as a string. A missing column, a short row (None) or
    surrounding whitespace all become '' / stripped text - never an exception."""
    v = row.get(key)
    return v.strip() if isinstance(v, str) else ""


def normalize_record(row):
    """Build one Record from a csv.DictReader row (tolerates missing columns)."""
    name_raw = _field(row, "name")
    city_raw = _field(row, "city")
    address_raw = _field(row, "address_line")
    name, tokens, legal = normalize_name(name_raw)
    city = normalize_city(city_raw, address_raw)
    year, date = parse_date(_field(row, "incorporated"))
    return Record(
        id=_field(row, "record_id"),
        name_raw=name_raw,
        name=name,
        tokens=tokens,
        core=" ".join(tokens),
        legal=legal,
        juris=normalize_jurisdiction(_field(row, "jurisdiction")),
        city_raw=city_raw,
        city=city,
        city_key=city[:3],
        addr=normalize_address(address_raw),
        year=year,
        date=date,
        ref=normalize_ref(_field(row, "registry_ref")),
    )


def load_register_with_stats(path):
    """Read a register CSV defensively. Returns (records, stats).

    Robustness: a UTF-8 BOM is accepted; undecodable bytes become U+FFFD instead
    of crashing; NUL bytes are dropped; rows shorter/longer than the header are
    kept (missing fields = unknown). The ONLY rows dropped are rows with a blank
    record_id, because they cannot be written to the output at all; they are
    counted in stats['skipped_no_id'] so the caller can warn - never silent."""
    csv.field_size_limit(10 ** 7)
    with open(path, "rb") as f:
        text = f.read().decode("utf-8-sig", errors="replace").replace("\x00", "")
    records, skipped, ragged = [], 0, 0
    for row in csv.DictReader(io.StringIO(text, newline="")):
        if None in row or None in row.values():
            ragged += 1
        rec = normalize_record(row)
        if not rec.id:
            skipped += 1
            continue
        records.append(rec)
    return records, {"rows": len(records) + skipped, "skipped_no_id": skipped, "ragged_rows": ragged}


def load_register(path):
    """Records only (list position = record index). See load_register_with_stats."""
    return load_register_with_stats(path)[0]
