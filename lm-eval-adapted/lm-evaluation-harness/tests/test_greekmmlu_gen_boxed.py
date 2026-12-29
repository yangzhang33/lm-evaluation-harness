"""The answer extraction of greekmmlu_gen_boxed (version 2.0): a box, or a response that is one bare letter."""

import pytest

from lm_eval.tasks.greekmmlu_gen_boxed.utils import extract_answer, process_results, score


@pytest.mark.parametrize(
    "response, expected",
    [
        # a box: the rule of version 1.0, unchanged
        ("\\boxed{Α}", ("Α", True)),
        (" \\boxed{Γ}", ("Γ", True)),
        ("\\boxed{ β }", ("Β", True)),
        ("Η σωστή απάντηση είναι \\boxed{Δ}.", ("Δ", True)),
        # Latin letters are mapped onto Greek by position
        ("\\boxed{A}", ("Α", True)),
        ("\\boxed{b}", ("Β", True)),
        ("\\boxed{C}", ("Γ", True)),
        ("\\boxed{D}", ("Δ", True)),
        # two boxes: the first wins
        ("\\boxed{Β} ή \\boxed{Γ}", ("Β", True)),
        # a box wins over everything around it
        ("Α. \\boxed{Γ}", ("Γ", True)),
        # no box: a response that is nothing but one option letter
        ("Α", ("Α", False)),
        (" Α\n", ("Α", False)),
        ("Α.", ("Α", False)),
        ("**Β**", ("Β", False)),
        ("(Γ)", ("Γ", False)),
        ("Δ)", ("Δ", False)),
        ("`γ`", ("Γ", False)),
        ("_Α_", ("Α", False)),
        ("A", ("Α", False)),
        ("b.", ("Β", False)),
        ("(C)", ("Γ", False)),
        ("**d**", ("Δ", False)),
        # no box and other text: not accepted, no guessing
        ("Η σωστή απάντηση είναι το Α", (None, False)),
        ("Α. Η ευθύνη των μετόχων είναι περιορισμένη", (None, False)),
        ("Απάντηση: Α", (None, False)),
        ("Α Β", (None, False)),
        ("ΑΒ", (None, False)),
        ("Α ή Β", (None, False)),
        # not an option letter, a box that holds no option letter, an unclosed box
        ("Ε", (None, False)),
        ("\\boxed{Ε}", (None, False)),
        ("\\boxed{Α", (None, False)),
        ("\\boxed{}", (None, False)),
        # empty
        ("", (None, False)),
        ("   \n", (None, False)),
        ("...", (None, False)),
    ],
)
def test_extract_answer(response, expected):
    assert extract_answer(response) == expected


def test_extract_answer_not_a_string():
    assert extract_answer(None) == (None, False)


def test_score_boxed_and_bare():
    assert score("\\boxed{Α}", "Α") == {
        "exact_match": 1.0, "parsed": 1.0, "exact_match_boxed_only": 1.0, "parsed_boxed_only": 1.0}
    assert score("\\boxed{Β}", "Α") == {
        "exact_match": 0.0, "parsed": 1.0, "exact_match_boxed_only": 0.0, "parsed_boxed_only": 1.0}
    # a bare letter counts under the new rule only
    assert score("**Α**", "Α") == {
        "exact_match": 1.0, "parsed": 1.0, "exact_match_boxed_only": 0.0, "parsed_boxed_only": 0.0}
    assert score("Β.", "Α") == {
        "exact_match": 0.0, "parsed": 1.0, "exact_match_boxed_only": 0.0, "parsed_boxed_only": 0.0}
    for response in ("Η σωστή απάντηση είναι το Α", ""):
        assert score(response, "Α") == {
            "exact_match": 0.0, "parsed": 0.0, "exact_match_boxed_only": 0.0, "parsed_boxed_only": 0.0}


def test_process_results_uses_the_doc_answer():
    doc = {"question": "q", "choices": ["x", "y", "z", "w"], "answer": 2, "subject": "s"}
    assert process_results(doc, ["(Γ)"])["exact_match"] == 1.0
    assert process_results(doc, ["\\boxed{C}"])["exact_match_boxed_only"] == 1.0
    assert process_results(doc, ["Α"])["exact_match"] == 0.0
