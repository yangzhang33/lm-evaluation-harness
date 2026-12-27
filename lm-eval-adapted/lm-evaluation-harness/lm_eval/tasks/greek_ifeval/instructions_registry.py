# coding=utf-8
# Copyright 2024 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Greek-IFEval for lm-eval: part of the reference implementation of the Greek-IFEval
# v1.3 checkers, derived from instructions_registry.py of the Greek-IFEval code that
# scored the v1.3 release (2026-12-26; source sha256
# 165a940ea2cca9720f0768810f5d7aba6956546564f96ebec6bb63d908d5ec34). The repository
# with the full generation pipeline will be released later.
# Built on Google's IFEval (Zhou et al., 2023, arXiv:2311.07911) and M-IFEval
# (Dussolle et al., 2025, arXiv:2502.04688; lightblue-tech/M-IFEval); Apache
# License 2.0, as above.
# Modified for lm-eval: only the Greek part is kept, i.e. the group prefixes,
# EL_INSTRUCTION_DICT (copied unchanged) and its "el:" entries of
# INSTRUCTION_DICT. Left out: the en/ja/es/fr dicts, and the conflict and
# ID sets that only the prompt generator uses (the comments "see V2_OF" and
# "see HARD_NEW_IDS" below refer to the original file).

"""Registry of the Greek-IFEval instructions (IDs prefixed "el:")."""
from lm_eval.tasks.greek_ifeval import el_instructions

_KEYWORD = "keywords:"

_LANGUAGE = "language:"

_LENGTH = "length_constraints:"

_CONTENT = "detectable_content:"

_FORMAT = "detectable_format:"

_MULTITURN = "multi-turn:"

_COMBINATION = "combination:"

_STARTEND = "startend:"

_CHANGE_CASES = "change_case:"

_PUNCTUATION = "punctuation:"

_LETTERS = "letters:"

_SPECIAL_CHARACTER = "special_character:"

EL_INSTRUCTION_DICT = {
    _KEYWORD + "existence": el_instructions.KeywordChecker,
    _KEYWORD + "frequency": el_instructions.KeywordFrequencyChecker,
    _KEYWORD + "forbidden_words": el_instructions.ForbiddenWords,
    _KEYWORD + "letter_frequency": el_instructions.LetterFrequencyChecker,
    _LANGUAGE + "response_language": el_instructions.ResponseLanguageChecker,
    _LENGTH + "number_sentences": el_instructions.NumberOfSentences,
    _LENGTH + "number_paragraphs": el_instructions.ParagraphChecker,
    _LENGTH + "number_words": el_instructions.NumberOfWords,
    _LENGTH + "nth_paragraph_first_word": el_instructions.ParagraphFirstWordCheck,
    _CONTENT + "number_placeholders": el_instructions.PlaceholderChecker,
    _CONTENT + "postscript": el_instructions.PostscriptChecker,
    _FORMAT + "number_bullet_lists": el_instructions.BulletListChecker,
    _FORMAT + "constrained_response": el_instructions.ConstrainedResponseChecker,
    _FORMAT + "number_highlighted_sections": (
        el_instructions.HighlightSectionChecker),
    _FORMAT + "multiple_sections": el_instructions.SectionChecker,
    _FORMAT + "json_format": el_instructions.JsonFormat,
    _FORMAT + "title": el_instructions.TitleChecker,
    _COMBINATION + "two_responses": el_instructions.TwoResponsesChecker,
    _COMBINATION + "repeat_prompt": el_instructions.RepeatPromptThenAnswer,
    _STARTEND + "end_checker": el_instructions.EndChecker,
    _CHANGE_CASES
    + "capital_word_frequency": el_instructions.CapitalWordFrequencyChecker,
    # EL: english_capital / english_lowercase renamed (fr/es pattern).
    _CHANGE_CASES
    + "greek_capital": el_instructions.CapitalLettersGreekChecker,
    _CHANGE_CASES
    + "greek_lowercase": el_instructions.LowercaseLettersGreekChecker,
    _PUNCTUATION + "no_comma": el_instructions.CommaChecker,
    _STARTEND + "quotation": el_instructions.QuotationChecker,
    # Greek addition (Step 2)
    _SPECIAL_CHARACTER + "final_sigma": el_instructions.FinalSigmaChecker,
    _CHANGE_CASES
    + "greek_capital_no_tonos": el_instructions.CapitalLettersNoTonosChecker,
    _SPECIAL_CHARACTER + "final_nu": el_instructions.FinalNuChecker,
    _SPECIAL_CHARACTER + "oti": el_instructions.OtiChecker,
    _CONTENT + "polite_address": el_instructions.PoliteAddressChecker,
    _PUNCTUATION
    + "greek_question_mark": el_instructions.GreekQuestionMarkChecker,
    # Greek addition, batch 2 (Step 2b)
    _SPECIAL_CHARACTER + "dialytika": el_instructions.DialytikaChecker,
    _PUNCTUATION + "ano_teleia": el_instructions.AnoTeleiaChecker,
    _SPECIAL_CHARACTER + "no_latin": el_instructions.NoLatinChecker,
    _FORMAT
    + "greek_letter_numbering": el_instructions.GreekLetterNumberingChecker,
    _CONTENT + "date_genitive": el_instructions.DateGenitiveChecker,
    _LANGUAGE + "greeklish": el_instructions.GreeklishChecker,
    _LANGUAGE + "greek_script": el_instructions.GreekScriptChecker,
    # EL: v2 (ablation) IDs, see V2_OF.
    _SPECIAL_CHARACTER + "final_nu_strict": el_instructions.FinalNuStrictChecker,
    _CONTENT + "date_ordinal_genitive": el_instructions.DateOrdinalGenitiveChecker,
    # EL: hard tasks (2026-12-01), see HARD_NEW_IDS.
    _SPECIAL_CHARACTER + "double_accent": el_instructions.DoubleAccentChecker,
    _CONTENT + "vocative": el_instructions.VocativeChecker,
    _CONTENT + "genitive_plural": el_instructions.GenitivePluralChecker,
    _CONTENT + "no_digits": el_instructions.NoDigitsChecker,
    _SPECIAL_CHARACTER + "diminutives": el_instructions.DiminutiveChecker,
}

INSTRUCTION_DICT = {}
INSTRUCTION_DICT.update({"el:" + k: v for k, v in EL_INSTRUCTION_DICT.items()})
