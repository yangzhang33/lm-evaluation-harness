"""Greek -> Greeklish (Latin-script Greek) converter used to build GreekMMLU-Greeklish.

Two modes:
  fixed  - the first VARIANTS entry everywhere (αυ/ευ/ηυ follow the voicing rule).
  noisy  - a uniformly random VARIANTS entry for every occurrence, drawn from a
           random.Random passed in by the caller (see row_rng for per-row seeding).

convert_row() is the entry point for a benchmark row: on top of the letter mapping it
handles Greek punctuation and answer-label letters (A. B. C. D. by position).
"""
import hashlib
import random
import re
import unicodedata
from collections import Counter

# first entry = default; the rest are variants seen in real Greeklish (capital Θ also appears as Q)
VARIANTS = {
    "α": ["a"], "β": ["v", "b"], "γ": ["g", "y", "gh"], "δ": ["d", "dh"],
    "ε": ["e"], "ζ": ["z"], "η": ["i", "h"], "θ": ["th", "8", "0", "u"],
    "ι": ["i"], "κ": ["k"], "λ": ["l"], "μ": ["m"], "ν": ["n"],
    "ξ": ["ks", "x", "3"], "ο": ["o"], "π": ["p"], "ρ": ["r"], "σ": ["s"],
    "ς": ["s"], "τ": ["t"], "υ": ["y", "u", "i"], "φ": ["f", "ph"],
    "χ": ["x", "h", "ch", "kh"], "ψ": ["ps", "c"], "ω": ["o", "w"],
    "ϊ": ["i"], "ϋ": ["y", "u", "i"],
    "ου": ["ou", "u", "oy"], "αυ": ["av", "af", "au", "ay"], "ευ": ["ev", "ef", "eu", "ey"],
    "ηυ": ["iv", "if", "hy"], "αι": ["ai", "e"], "ει": ["ei", "i"], "οι": ["oi", "i"],
    "υι": ["yi", "ui", "i"], "μπ": ["mp", "b"], "ντ": ["nt", "d"], "γκ": ["gk", "g"],
    "γγ": ["gg", "ng"], "τσ": ["ts"], "τζ": ["tz"],
}
VOICELESS = set("θκξπστφχψ")
GLOBAL_SEED = 12345


def is_greek(ch: str) -> bool:
    o = ord(ch)
    return 0x0370 <= o <= 0x03FF or 0x1F00 <= o <= 0x1FFF


def _is_greek_letter(ch: str) -> bool:
    return is_greek(ch) and unicodedata.category(ch).startswith("L")


def _strip_greek_marks(text: str) -> str:
    """Drop accents/breathings from Greek letters but keep the diaeresis: it blocks digraphs
    (αϋπνία -> aypnia). Non-Greek characters (e.g. Latin é) are left untouched."""
    out, prev_greek = [], False
    for ch in unicodedata.normalize("NFC", text):
        if unicodedata.combining(ch):
            if not prev_greek or ch == "\u0308":
                out.append(ch)
            continue
        prev_greek = is_greek(ch)
        if prev_greek:
            nfd = unicodedata.normalize("NFD", ch)
            ch = unicodedata.normalize("NFC", "".join(c for c in nfd if not unicodedata.combining(c) or c == "\u0308"))
        out.append(ch)
    return unicodedata.normalize("NFC", "".join(out))


def to_greeklish(text: str, mode: str = "fixed", rng: random.Random | None = None) -> str:
    """Letter-level transliteration.
    fixed: default variant everywhere; αυ/ευ/ηυ -> af/ef/if before voiceless or word end, else av/ev/iv.
    noisy: uniform choice among VARIANTS[key] for every occurrence (voicing rule ignored)."""
    if mode not in ("fixed", "noisy"):
        raise ValueError(f"unknown mode {mode!r}")
    if mode == "noisy" and rng is None:
        raise ValueError("noisy mode needs a random.Random instance")
    s = _strip_greek_marks(text)
    out, i = [], 0
    while i < len(s):
        step = 2 if s[i:i + 2].lower() in VARIANTS else 1
        key = s[i:i + step].lower()
        if key not in VARIANTS:
            g = s[i]
        elif mode == "noisy":
            g = rng.choice(VARIANTS[key])
        elif key in ("αυ", "ευ", "ηυ"):
            after = s[i + 2].lower() if i + 2 < len(s) else ""
            g = VARIANTS[key][1] if after in VOICELESS or not after.isalpha() else VARIANTS[key][0]
        else:
            g = VARIANTS[key][0]
        if s[i].isupper():  # ALL-CAPS words stay all caps, Title case stays Title
            caps = s[i + step:i + step + 1].isupper() or (i > 0 and s[i - 1].isupper())
            g = g.upper() if caps else g.capitalize()
        out.append(g)
        i += step
    return "".join(out)


# ---------------------------------------------------------------- punctuation
QUOTES = set("\"'«»“”„‘’‚‹›")
BRACKETS = set("()[]{}")
CLOSERS = set("\"'»”’›)]}")
KERAIA = ("\u0374", "\u0384")  # Greek numeral sign, tonos used as keraia
_CODE = re.compile(r"#include|printf\s*\(|\bcout\b|\breturn\b|\bint\s|\b(?:for|while|if)\s*\(|[{}]|=="
                   r"|\b[A-Za-z_]\w*\s*[-+*/]?=\s*[^;=]*;$")


def _code_like(line: str) -> bool:
    """A code line (`x = 5;`, `printf(...);`, `{ ... }`). Lines with Greek letters never count: in GreekMMLU
    the only matches with Greek on the line are math questions (`Α={1,2,3}`, `m=6;`, `$f=150MHz$;`)."""
    return not any(_is_greek_letter(ch) for ch in line) and bool(_CODE.search(line))


def _punct_spans(text: str, counts: Counter) -> list[tuple[int, int, str]]:
    """Fixed replacements for Greek punctuation, computed on the raw (un-normalised) text."""
    spans = []
    for i, ch in enumerate(text):
        if ch == ";":
            j = i - 1
            while j >= 0 and (text[j].isspace() or text[j] in QUOTES or text[j] in BRACKETS):
                j -= 1
            nxt = text[i + 1] if i + 1 < len(text) else ""
            if j >= 0 and _is_greek_letter(text[j]) and (nxt == "" or nxt.isspace() or nxt in CLOSERS):
                spans.append((i, i + 1, "?"))
                counts["semicolon->?"] += 1
            elif i == len(text.rstrip()) - 1 and any(_is_greek_letter(c) for c in text) \
                    and not _code_like(text[text.rfind("\n", 0, i) + 1:i + 1]):
                # last character of a Greek string ("Τι είναι το tracking;", "νόμου 4727/2020;")
                spans.append((i, i + 1, "?"))
                counts["final semicolon->?"] += 1
            else:
                counts["semicolon kept"] += 1
        elif ch == "\u037e":  # Greek question mark
            spans.append((i, i + 1, "?"))
            counts["U+037E->?"] += 1
        elif ch == "\u0387":  # ano teleia
            spans.append((i, i + 1, ";"))
            counts["U+0387->;"] += 1
        elif ch == "\u00b7":
            # ano teleia stored as middle dot: word· word (math like π·r² or Α·Β is left alone)
            if i > 0 and _is_greek_letter(text[i - 1]) and re.match(r"\s+[^\W\d_]", text[i + 1:]) \
                    and _is_greek_letter(text[i + 1:].lstrip()[0]):
                spans.append((i, i + 1, ";"))
                counts["U+00B7->;"] += 1
            else:
                counts["U+00B7 kept"] += 1
        elif ch in KERAIA:
            spans.append((i, i + 1, "'"))
            counts[f"U+{ord(ch):04X}->'"] += 1
    return spans


# ---------------------------------------------------------------- answer labels
UPPER = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"
LOWER = "αβγδεζηθικλμνξοπρστυφχψω"
POSITIONAL = {**dict(zip(UPPER[:8], "ABCDEFGH")), **dict(zip(LOWER[:8], "abcdefgh"))}
SIXTH = ("ΣΤ", "Στ", "στ")  # the 6th label (Greek numeral 6) in Α, Β, Γ, Δ, Ε, ΣΤ, Ζ … lists
APOSTROPHES = set("'`\u2019\u00b4\u02b9\u0374\u0384")
_SINGLE = re.compile(r"(?<!\w)([Α-ΡΣ-Ωα-ρσ-ω])(?!\w)")  # standalone single Greek letter (no ς)
_PURE_LABELS = re.compile(
    r"\s*(?:(?:Μόνο|μόνο)\s+(?:το|τα|η|οι|ο)\s+)?"
    r"(?:ΣΤ|Στ|στ|[Α-Ωα-ω])(?:\s*(?:,|και|ή|-|–)\s*(?:ΣΤ|Στ|στ|[Α-Ωα-ω]))+\s*\.?\s*")
_LETTER_LIST = re.compile(r"(?<!\w)[Α-Ω](?:\s*(?:,|και|ή)\s*[Α-Ω])+(?!\w)")  # "Α και Β", "Α, Β ή Γ"
_CHOICE_PREFIX = re.compile(r"\s*\(?([Α-Ωα-ω])[.)]\s")


def _alpha(letter: str) -> str:
    return UPPER if letter in UPPER else LOWER


def _label_like(text: str, i: int) -> bool:
    """False for ordinals/elisions (α΄, Β', σ'), abbreviations (Ε.Ε., π.Χ.) and hyphen compounds (β-καροτίνη)."""
    nxt, prv = text[i + 1:i + 2], text[i - 1:i]
    if nxt and nxt in APOSTROPHES:
        return False
    if nxt == "." and text[i + 2:i + 3].isalpha():
        return False
    if prv == "." and text[i - 2:i - 1].isalpha():
        return False
    m = re.match(r"-([^\W\d_]{2,})", text[i + 1:])
    if m and m.group(1) not in SIXTH:
        return False
    m = re.search(r"(?<!\w)([^\W\d_]{2,})-$", text[:i])
    if m and m.group(1) not in SIXTH:
        return False
    return True


def _is_article(text: str, i: int) -> bool:
    """Η/η followed by a word is the article, not the 7th label."""
    if text[i] not in "Ηη":
        return False
    m = re.match(r"\s+([^\W\d_]{2,})", text[i + 1:])
    return bool(m) and m.group(1) not in ("και", "έως")


def _enum_markers(q: str) -> list[tuple[int, str, str]]:
    """Option markers in the question: 'Α)', '(Α)' or 'Α. ' (the last only after punctuation/start)."""
    found = []
    for m in _SINGLE.finditer(q):
        i, x = m.start(), m.group(1)
        if not _label_like(q, i):
            continue
        prv, nxt = q[i - 1:i], q[i + 1:i + 2]
        if prv == "(" and nxt == ")":
            found.append((i, x, "(X)"))
        elif nxt == ")":
            k = max(q.rfind("(", 0, i), q.rfind(")", 0, i))
            if k < 0 or q[k] == ")":  # this ')' does not close an earlier '(' as in "(Ομάδα Α)"
                found.append((i, x, "X)"))
        elif nxt == "." and (i + 2 == len(q) or q[i + 2].isspace()):
            before = q[:i].rstrip()
            if not before or not before[-1].isalpha():
                found.append((i, x, "X."))
    return found


def label_context(question: str, choices: list[str]) -> dict:
    """Decide which standalone letters of a row are option-label references.

    A row is a label row if its question enumerates options ('Α) … Β) …', '(Α) … (Β)', 'α. … β. …')
    or a choice is made only of label letters ('Α και Β', 'Γ-Α-Β', 'Μόνο το Γ' next to such choices),
    or a choice refers to other choices by letter ('Τα Α και Β σωστά').
    In label rows the label alphabet runs from Α/α up to the highest enumerated or referenced letter.
    Separately, in any row, choices that carry their own label prefix ('α) …', 'δ. …') are mapped
    when at least two choices do so with distinct letters from Α–Θ."""
    ctx = {"enum": False, "pure": False, "xref": False, "prefix": False, "labels": set(), "prefix_spans": {}}
    tops = {}
    by_style = {}
    for i, x, style in _enum_markers(question):
        by_style.setdefault((style, _alpha(x)), []).append((i, x))
    for (style, alpha), ms in by_style.items():
        first_a = min((i for i, x in ms if x == alpha[0]), default=None)
        if first_a is not None and any(x == alpha[1] and i > first_a for i, x in ms):
            have, n = {x for _, x in ms}, 0
            while n < len(alpha) and alpha[n] in have:
                n += 1
            tops[alpha] = max(tops.get(alpha, 0), n)
            ctx["enum"] = True
    pure_letters = set()
    for c in choices:
        if _PURE_LABELS.fullmatch(c):
            pure_letters |= {m.group(1) for m in _SINGLE.finditer(c)}
    for alpha in (UPPER, LOWER):
        used = pure_letters & set(alpha)
        if alpha[0] in used and len(used) >= 2:
            ctx["pure"] = True
            tops[alpha] = max(tops.get(alpha, 0), max(alpha.index(x) for x in used) + 1)
    # otherwise, a choice that points at other choices ("Τα Α και Β σωστά"): the n option labels
    for c in choices if not tops else ():
        for m in _LETTER_LIST.finditer(c):
            used = set(re.findall(r"[Α-Ω]", m.group(0)))
            if "Α" in used and used <= set(UPPER[:len(choices)]):
                ctx["xref"] = True
                tops[UPPER] = max(tops.get(UPPER, 0), len(choices))
    for alpha, n in tops.items():
        ctx["labels"] |= set(alpha[:n])
    pref = [_CHOICE_PREFIX.match(c) for c in choices]
    letters = [m.group(1) for m in pref if m]
    if len(letters) >= 2 and len(set(letters)) == len(letters) and \
            (set(letters) <= set(UPPER[:8]) or set(letters) <= set(LOWER[:8])):
        ctx["prefix"] = True
        ctx["prefix_spans"] = {k: m.start(1) for k, m in enumerate(pref) if m}
    return ctx


def _label_spans(text: str, ctx: dict, prefix_at: int | None) -> list[tuple[int, int, str]]:
    spans = []
    for m in _SINGLE.finditer(text):
        i, x = m.start(), m.group(1)
        if i == prefix_at or (x in ctx["labels"] and _label_like(text, i) and not _is_article(text, i)):
            spans.append((i, i + 1, POSITIONAL.get(x) or to_greeklish(x)))
    return spans


# ---------------------------------------------------------------- rows
def _render(text: str, spans: list[tuple[int, int, str]], mode: str, rng) -> str:
    out, pos = [], 0
    for start, end, rep in sorted(spans):
        out.append(to_greeklish(text[pos:start], mode, rng))
        out.append(rep)
        pos = end
    out.append(to_greeklish(text[pos:], mode, rng))
    return "".join(out)


def convert_text(text: str, mode: str = "fixed", rng: random.Random | None = None,
                 counts: Counter | None = None) -> str:
    """Free text (no label handling): punctuation rules + letter mapping."""
    return _render(text, _punct_spans(text, counts if counts is not None else Counter()), mode, rng)


def convert_row(question: str, choices: list[str], mode: str = "fixed", rng: random.Random | None = None,
                counts: Counter | None = None, labels: bool = True):
    """Convert one benchmark row. Returns (question, choices, label_context).
    Label letters are identical in both modes; the question is converted before the choices
    so that a seeded rng gives the same output for the same row."""
    counts = counts if counts is not None else Counter()
    ctx = label_context(question, list(choices)) if labels else \
        {"enum": False, "pure": False, "xref": False, "prefix": False, "labels": set(), "prefix_spans": {}}
    texts = [question, *choices]
    out = []
    for k, t in enumerate(texts):
        prefix_at = ctx["prefix_spans"].get(k - 1) if k else None
        lab = _label_spans(t, ctx, prefix_at)
        counts["label tokens"] += len(lab)
        out.append(_render(t, _punct_spans(t, counts) + lab, mode, rng))
    return out[0], out[1:], ctx


def row_rng(split: str, question: str, choices, seed: int = GLOBAL_SEED) -> random.Random:
    """Per-row RNG from a stable hash of the original row, so a row gets the same noise in every config."""
    key = f"{seed}\x1e{split}\x1e{question}\x1e" + "\x1f".join(choices)
    return random.Random(int(hashlib.sha256(key.encode("utf-8")).hexdigest(), 16))
