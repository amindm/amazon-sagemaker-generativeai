"""Raw Amazon Reviews 2023 metadata -> the flat dict every prompt renders from, plus the
text-shaping helpers the notebook uses to screen and decontaminate those records. None of this
decides what the model sees or how it is judged; it is record plumbing."""

import re

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_GARBLED_RUN_RE = re.compile(r"(?:\b[A-Za-z0-9]{1,2}[-.]){3,}[A-Za-z0-9]{1,2}\b")


def shingle_hash(text, k=5):
    """A text's set of k-word shingles, lowercased. k=5 rather than 8: a relist rarely changes more
    than a handful of words, but on a short product block each changed word knocks out up to k
    consecutive shingles, so a longer k makes the overlap collapse below any usable threshold on
    exactly the near-duplicates this is meant to catch."""
    toks = _TOKEN_RE.findall(text.lower())
    return {" ".join(toks[i:i + k]) for i in range(max(len(toks) - k + 1, 1))}


def overlap(a, b):
    """Overlap coefficient: shared shingles as a share of the smaller set. Robust to one block
    being longer than the other, which is the common relist shape, where Jaccard would read the
    length difference as dissimilarity and let the twin through."""
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def garbled_ratio(text):
    """Share of tokens that look like noise: a run of single characters joined by hyphens/dots
    (RPG-D-G-J-N-M), or an alnum string with no vowel and mixed digits and letters (bng5n0xbyp1).
    Real words and normal model numbers stay well under any useful threshold; corrupted placeholder
    fields spike it. A run of short hyphen/dot groups is weighted more, being strong evidence."""
    toks = _TOKEN_RE.findall(text)
    if not toks:
        return 1.0
    bad = sum(1 for t in toks
              if len(t) >= 6 and any(c.isdigit() for c in t)
              and not any(v in t.lower() for v in "aeiou"))
    bad += len(_GARBLED_RUN_RE.findall(text)) * 3
    return bad / max(len(toks), 1)


def normalize(rec):
    """One raw metadata record -> the flat dict every prompt renders from. Empty details and blank
    features are dropped here so that "the record does not state it" means exactly that downstream:
    a key present with an empty value would be indistinguishable from a stated attribute to the
    teacher, and the Groundedness tenet turns on that difference."""
    return {
        "asin": rec.get("parent_asin"),
        "title": (rec.get("title") or "").strip(),
        "store": rec.get("store"),
        "price": rec.get("price"),
        "avg_rating": rec.get("average_rating"),
        "rating_count": rec.get("rating_number"),
        "features": [f.strip() for f in (rec.get("features") or []) if f and f.strip()],
        "description": " ".join(rec.get("description") or []).strip(),
        "details": {k.strip(): str(v).strip()
                    for k, v in (rec.get("details") or {}).items() if v not in (None, "", [])},
    }


def richness(r):
    """How much of a record there is to reason about. Structured details are weighted double
    because a fit question is answered from attributes with values, not from marketing prose, and
    a thin record cannot support a tension between two of its own attributes at all."""
    return (2 * len(r["details"])
            + min(len(r["features"]), 5)
            + (2 if r["description"] else 0)
            + (1 if r["price"] not in (None, "") else 0))
