"""Deterministic text helpers shared by the agent tools, the claim check and the evaluation metrics.

They live here (not in agents/) so guardrails and evaluation can use them without importing the agent package, which would
create an import cycle (agents -> graph -> guardrails).
"""
import re

# ------------------------------------------------------------------------------ text analysis ---
STOP = frozenset(
    "a an the of and or to in on at for with as by is are was were be been being it its this that these those from into than then "
    "which who whom what when where how why does do did has have had can could should would may might will not no also such more most "
    "their there they them we our you your i he she his her but if so over under about between across per via using use used".split()
)
NEGATIONS = frozenset(
    "not no never cannot cant doesnt dont isnt arent wasnt werent fails failed fail without worse unable none neither nor lacks lack "
    "decrease decreased decreases reduces reduced drops dropped declined declines mixed limited limits inconsistent unreliable".split()
)
_WORD = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokens(text: str) -> set[str]:
    """Lower-cased content words with a crude plural/-ing/-ed stem, so 'improves' matches 'improve'."""
    out = set()
    for w in _WORD.findall(text.lower().replace("'", "")):
        if w in STOP or len(w) < 2:
            continue
        for suf in ("ing", "ed", "es", "s"):
            if len(w) > len(suf) + 3 and w.endswith(suf):
                w = w[: -len(suf)]
                break
        out.add(w)
    return out


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def term_list(text: str) -> list[str]:
    """Like `tokens` but keeps repeats and order (what BM25 needs for term frequencies)."""
    return [_stem(w) for w in _WORD.findall(text.lower().replace("'", "")) if w not in STOP and len(w) >= 2]


def numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", text))


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if len(p.strip()) >= 20]


def is_negative(text: str) -> bool:
    return bool(set(_WORD.findall(text.lower().replace("'", ""))) & NEGATIONS)


def coverage(claim: set[str], other: set[str]) -> float:
    """Share of the claim's content words that also appear in `other` (0..1)."""
    return len(claim & other) / len(claim) if claim else 0.0
