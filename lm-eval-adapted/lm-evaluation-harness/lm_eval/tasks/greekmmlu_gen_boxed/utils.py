"""Generative GreekMMLU with an explicit answer-format instruction, for 0-shot use.

Without exemplars a base model has nothing telling it to answer with a letter: at 0-shot under the plain prompt
it often answers in a sentence, fails to parse, and scores below its own log-likelihood on the same items. This
instruction removes that format penalty.
The wording is the one used for the earlier boxed-answer runs on this benchmark, so numbers are comparable
with those."""

import re
import unicodedata

from lm_eval.tasks.greekmmlu.utils import LABELS, subjects_gr

TO_GREEK = {**dict(zip("ABCD", "ΑΒΓΔ")), **dict(zip("abcd", "ΑΒΓΔ")), **dict(zip("αβγδ", "ΑΒΓΔ")),
            **dict(zip("ΑΒΓΔ", "ΑΒΓΔ"))}
# The letter inside a \boxed{...}: Greek or Latin, either case.
BOXED = re.compile(r"\\boxed\{\s*([ΑΒΓΔαβγδABCDabcd])\s*\}")
MARKDOWN_MARKS = "*_`"


def extract_answer(response):
    """(letter, boxed): the option letter a response gives, as a Greek capital, and whether it came from a box.

    1. The letter inside the first \\boxed{...} (the only rule until version 2.0).
    2. Without such a box: the response counts if, once whitespace, punctuation and the Markdown marks * _ ` are
       removed, it is exactly one option letter: "Α", "Α.", "**Β**", "(Γ)", "d)".
    Anything else is (None, False). A letter inside a sentence is not guessed at: "Η σωστή απάντηση είναι το Α"
    does not count. Latin letters are mapped onto Greek by position (A -> Α, ..., D -> Δ)."""
    if not isinstance(response, str):
        return None, False
    box = BOXED.search(response)
    if box:
        return TO_GREEK[box.group(1)], True
    bare = "".join(c for c in response
                   if not (c.isspace() or c in MARKDOWN_MARKS or unicodedata.category(c).startswith("P")))
    return (TO_GREEK[bare], False) if bare in TO_GREEK else (None, False)


def doc_to_text(doc):
    letters = [LABELS[i][0] for i in range(len(doc["choices"]))]
    options = "\n".join(f"{LABELS[i]} {choice}" for i, choice in enumerate(doc["choices"]))
    forms = " ή ".join(f"\\boxed{{{letter}}}" for letter in letters)
    return (
        f"Αυτό είναι μια ερώτηση {subjects_gr.get(doc['subject'], doc['subject'])}. Επίλεξε τη σωστή απάντηση.\n\n"
        f"Ερώτηση: {doc['question']}\n{options}\n\n"
        "Απάντησε μόνο με το γράμμα της σωστής επιλογής μέσα σε πλαίσιο. "
        f"Χρησιμοποίησε ακριβώς μία από τις εξής μορφές: {forms}. Μην προσθέσεις άλλο κείμενο.\n\n"
        "Απάντηση:"
    )


def doc_to_target(doc):
    return LABELS[doc["answer"]][0]


def score(response, target):
    """The four metrics of one response. exact_match / parsed: a box or a bare letter (version 2.0);
    exact_match_boxed_only / parsed_boxed_only: a box only (the rule of version 1.0)."""
    letter, boxed = extract_answer(response)
    return {
        "exact_match": float(letter == target),
        "parsed": float(letter is not None),
        "exact_match_boxed_only": float(boxed and letter == target),
        "parsed_boxed_only": float(boxed),
    }


def process_results(doc, results):
    return score(results[0], doc_to_target(doc))
