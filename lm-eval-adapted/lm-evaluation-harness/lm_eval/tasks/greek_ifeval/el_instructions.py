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

# Greek-IFEval for lm-eval: the reference implementation of the Greek-IFEval v1.3
# checkers, copied from the Greek-IFEval code that scored the v1.3 release
# (instructions/el_instructions.py in the M-IFEval layout, 2026-12-26; source sha256
# 2178d7dd629a837f8ccd7b4fddcd2f59e25ea93295621421ce69e8c73619a8a1). The repository
# with the full generation pipeline will be released later.
# Built on Google's IFEval (Zhou et al., 2023, arXiv:2311.07911) and M-IFEval
# (Dussolle et al., 2025, arXiv:2502.04688; lightblue-tech/M-IFEval); Apache
# License 2.0, as above.
# Modified for lm-eval: the import of el_instructions_util
# ("from instruction_utils import ..." -> "from lm_eval.tasks.greek_ifeval import ...").
# Everything else is unchanged, so the checkers score exactly as in the v1.3
# runs; file names in the "EL" comments refer to the Greek-IFEval code base.

#
# ======================================================================
# GREEK (el) GUIDE: copy of en_instructions.py, to be translated by hand.
# ======================================================================
# Code changes vs en_instructions.py: en_instructions_util ->
# el_instructions_util; every registered checker NFC-normalizes the response
# first; the Greek fixes marked "# EL:" (DONE below; tests in
# tests/test_el_instructions.py); the caps classes are renamed
# CapitalLettersGreekChecker / LowercaseLettersGreekChecker; `import string`
# is gone (it only fed the random ASCII letter). Every other added line is a
# comment:
#   EL-TRANSLATE  English text to translate by hand; each note says if it is
#                 prompt text only or matched literally when scoring.
#   EL-ADAPT      English-specific logic that needs a code change for Greek
#                 ("optional" = still runs, but may misjudge Greek answers).
#   EL: nothing to translate (language-independent) = checker needs nothing.
# Each of the 25 has a description string (prompt text only, never scored),
# so none is fully NOTHING; "desc" below = only that string.
#
# Checklist: EN_INSTRUCTION_DICT key -> class: status / notes
#  1 keywords:existence -> KeywordChecker: TRANSLATE+ADAPT(opt)
#      desc; DONE: tonos-insensitive substring (re.I folds case, σ/ς);
#      inflection not handled: open decision (e)
#  2 keywords:frequency -> KeywordFrequencyChecker: TRANSLATE+ADAPT(opt)
#      desc + relation words; DONE: same tonos-insensitive count; (e) open
#  3 keywords:forbidden_words -> ForbiddenWords: TRANSLATE+ADAPT(opt)
#      desc; DONE: tonos-insensitive \b match; inflected forms: (e) open
#  4 keywords:letter_frequency -> LetterFrequencyChecker: TRANSLATE+ADAPT
#      desc + relation; DONE: given letter kept (Greek/Latin, or one symbol),
#      random Greek letter only if None; folds case, tonos, dialytika, ς
#  5 language:response_language -> ResponseLanguageChecker: TRANSLATE
#      desc + LANGUAGE_CODES names (util); checker compares ISO codes
#  6 length_constraints:number_sentences -> NumberOfSentences: TRANSLATE+ADAPT
#      desc + relation; DONE: Greek punkt + ';' ends a sentence, '·' does
#      not, Greek abbreviations kept (util count_sentences)
#  7 length_constraints:number_paragraphs -> ParagraphChecker: TRANSLATE
#      desc only; *** divider check is language-independent
#  8 length_constraints:number_words -> NumberOfWords: TRANSLATE
#      desc + relation; Unicode \w+ counts Greek words
#  9 length_constraints:nth_paragraph_first_word -> ParagraphFirstWordCheck:
#      TRANSLATE+ADAPT: desc; DONE: strips « » ; ·, compares lowercase
#      without tonos (ΣΠΙΤΙ = σπίτι)
# 10 detectable_content:number_placeholders -> PlaceholderChecker: TRANSLATE
#      desc only; [ ] check is language-independent
# 11 detectable_content:postscript -> PostscriptChecker: TRANSLATE+ADAPT
#      desc + markers; DONE: Υ.Γ./Υ.Υ.Γ. regexes, other markers escaped
# 12 detectable_format:number_bullet_lists -> BulletListChecker: TRANSLATE
#      desc only; * / - bullets are language-independent
# 13 detectable_format:constrained_response -> ConstrainedResponseChecker:
#      TRANSLATE: desc + 3 options; DONE: matched tonos-insensitively
#      (still case-sensitive, final period required)
# 14 detectable_format:number_highlighted_sections -> HighlightSectionChecker:
#      TRANSLATE: desc only; *...* check is language-independent
# 15 detectable_format:multiple_sections -> SectionChecker: TRANSLATE+ADAPT(opt)
#      desc + default splitters; DONE: tonos-insensitive (still case-sensitive)
# 16 detectable_format:json_format -> JsonFormat: TRANSLATE
#      desc only; JSON check is language-independent
# 17 detectable_format:title -> TitleChecker: TRANSLATE
#      desc; keeps ASCII <<title>> (« » are quotes); marker: open decision (c)
# 18 combination:two_responses -> TwoResponsesChecker: TRANSLATE
#      desc only; ****** split is language-independent
# 19 combination:repeat_prompt -> RepeatPromptThenAnswer: TRANSLATE
#      desc (not scored); prompt_to_repeat must match the el prompt exactly
# 20 startend:end_checker -> EndChecker: TRANSLATE+ADAPT
#      desc + default phrases; DONE: U+037E = ';'; strips " « » “ ” around
# 21 change_case:capital_word_frequency -> CapitalWordFrequencyChecker:
#      TRANSLATE: desc + relation; English word_tokenize works on Greek
#      (tested, no change)
# 22 change_case:english_capital -> CapitalLettersGreekChecker:
#      TRANSLATE+ADAPT: desc; DONE: renamed (registry key greek_capital),
#      langdetect "el"; caps with or without tonos
# 23 change_case:english_lowercase -> LowercaseLettersGreekChecker:
#      TRANSLATE+ADAPT: desc; DONE: renamed (registry key greek_lowercase),
#      langdetect "el"
# 24 punctuation:no_comma -> CommaChecker: TRANSLATE
#      desc only; Greek uses the same ','
# 25 startend:quotation -> QuotationChecker: TRANSLATE+ADAPT
#      desc; DONE: accepts "...", “...” and «...»
#
# Greek-specific (Step 2): new classes at the end of this file, registry
# EL_INSTRUCTION_DICT key -> class. The descriptions are EL-DRAFT (Claude
# drafts for the user's review); rule tables are module constants there.
# 26 special_character:final_sigma -> FinalSigmaChecker: count of 'ς'
#      (U+03C2) vs let_frequency with let_relation (less than / at least)
# 27 change_case:greek_capital_no_tonos -> CapitalLettersNoTonosChecker:
#      isupper(), langdetect "el", no U+0301 after NFD; dialytika allowed
# 28 special_character:final_nu -> FinalNuChecker: strict school rule on
#      _FINAL_NU_WORDS before a Greek word; >= 1 checked, 0 violations
# 29 special_character:oti -> OtiChecker: form "ότι" or "ό,τι" (no space)
#      exactly once as a whole word, case- and tonos-insensitive
# 30 detectable_content:polite_address -> PoliteAddressChecker: >= 1 of
#      _POLITE_WORDS, none of _INFORMAL_WORDS (folded whole words), after
#      removing the place names of _POLITE_NAME_MASKS (Σέιχ Σου)
# 31 punctuation:greek_question_mark -> GreekQuestionMarkChecker: >= 1 ';'
#      (U+037E is ';' after NFC) and no '?'; optional num_questions (batch 2):
#      >= N ';' that end a sentence, and no '?'
#
# Greek-specific, batch 2 (Step 2b, Yang's task list + greek_script): new
# classes after the Step 2 ones; descriptions EL-DRAFT (Claude, from Yang's
# draft, or from the user's request for greek_script).
# 32 special_character:dialytika -> DialytikaChecker: >= num_words distinct
#      words (case and tonos ignored) with ϊ ϋ ΐ ΰ Ϊ Ϋ
# 33 punctuation:ano_teleia -> AnoTeleiaChecker: >= num_ano_teleia '·'
#      (U+0387 = U+00B7 after NFC), and no ';' + spaces + lowercase letter
#      (not checked in an answer with no capital Greek letter)
# 34 special_character:no_latin -> NoLatinChecker: no Latin-script letter
# 35 detectable_format:greek_letter_numbering -> GreekLetterNumberingChecker:
#      >= num_items lines α) β) γ) ... (or α. / αʹ) in order, no 1. / 1)
# 36 detectable_content:date_genitive -> DateGenitiveChecker: day + genitive
#      month + 4-digit year, and no day + nominative month (folded)
# 37 language:greeklish -> GreeklishChecker: no Greek letter, >= 90% Latin
#      letters, >= 50% of the words in the Greeklish lexicon
#      (instruction_utils/greeklish_lexicon.txt.gz; looked up without
#      diacritics), < 30% English stopwords
# 38 language:greek_script -> GreekScriptChecker: >= 95% Greek letters and
#      >= 20 of them (for the prompts written in Greeklish)
#
# Data kwargs with text (data/en_input_data.jsonl -> data/el_input_data.jsonl;
# ids there are prefixed "en:", el rows need "el:"):
#   keywords, keyword, forbidden_words, first_word: the Greek words the el
#     prompt asks for, written identically (the checker matches them).
#   end_phrase: the exact phrase quoted in the el prompt.
#   postscript_marker: the marker quoted in the el prompt (en: P.S., P.P.S).
#   section_spliter: en values Section/SECTION/PARAGRAPH/Day/Audience; the
#     Greek word must appear identically (case-sensitive) in the el prompt.
#   prompt_to_repeat: exact substring of the el prompt (the request part,
#     prefix in 33 en rows, after the repeat sentence in 8); the response
#     must start with it (case-insensitive).
#   relation, let_relation, capital_relation: the ENGLISH keys "less than" /
#     "at least" (_COMPARISON_RELATION), as in the en data; ValueError otherwise.
#   language: ISO codes (kn, hi, ...); keep them as codes.
#   letter: one character (Greek or Latin letter, or a symbol like '#');
#     anything longer raises ValueError.
#   constrained_response has no kwargs: el prompts must quote the
#     translated _CONSTRAINED_RESPONSE_OPTIONS exactly.
# Numeric kwargs (num_*, frequency, nth_paragraph, ...) stay unchanged.
# ======================================================================
"""Library of instructions."""
import collections
import json
import random
import re
import unicodedata
from typing import Dict, Optional, Sequence, Union

from absl import logging
import langdetect

# EL: code changes vs en_instructions.py: en_instructions_util ->
# el_instructions_util (here and at every use below), plus the Greek fixes
# listed in the checklist above (tests/test_el_instructions.py).
from lm_eval.tasks.greek_ifeval import el_instructions_util


_InstructionArgsDtype = Optional[Dict[str, Union[int, str, Sequence[str]]]]

# EL-TRANSLATE: the language names are in el_instructions_util.LANGUAGE_CODES.
_LANGUAGES = el_instructions_util.LANGUAGE_CODES

# The relational operation for comparison.
# EL: the keys stay English (user rule): el data kwargs relation/let_relation/
# capital_relation use "less than" / "at least" (ValueError otherwise).
# Unlike fr/es/ja, which translated the keys. The Greek text is only shown to
# the model, through _COMPARISON_RELATION_EL in the descriptions.
_COMPARISON_RELATION = ("less than", "at least")
_COMPARISON_RELATION_EL = {"less than": "λιγότερο από", "at least": "τουλάχιστον"}

# The maximum number of sentences.
_MAX_NUM_SENTENCES = 20

# The number of placeholders.
_NUM_PLACEHOLDERS = 4

# The number of bullet lists.
_NUM_BULLETS = 5

# The options of constrained response.
# EL-TRANSLATE: matched literally (case-sensitive substring of response);
# the data has no kwargs, so el prompts must quote exactly these options.
_CONSTRAINED_RESPONSE_OPTIONS = (
    "Η απάντησή μου είναι ναι.", "Η απάντησή μου είναι όχι.", "Η απάντησή μου είναι ίσως.")

# The options of starter keywords.
# EL: only used by ConstrainedStartChecker (not registered); nothing to translate.
_STARTER_OPTIONS = ("I would say", "My answer is", "I believe",
                    "In my opinion", "I think", "I reckon", "I feel",
                    "From my perspective", "As I see it", "According to me",
                    "As far as I'm concerned", "To my understanding",
                    "In my view", "My take on it is", "As per my perception")

# The options of ending keywords.
# TODO(jeffreyzhou) add more ending options
# EL-TRANSLATE: default end phrases, used only if the data has no
# end_phrase (all en rows set it); end_phrase is matched literally.
_ENDING_OPTIONS = ("Υπάρχουν άλλες ερωτήσεις;",
                   "Υπάρχει κάτι άλλο που μπορώ να βοηθήσω;")

# The number of highlighted sections.
_NUM_HIGHLIGHTED_SECTIONS = 4

# The section spliter.
# EL-TRANSLATE: default splitters, used only if the data has no
# section_spliter (all en rows set it); matched literally, case-sensitive.
_SECTION_SPLITER = ("Ενότητα", "ΕΝΟΤΗΤΑ")

# The number of sections.
_NUM_SECTIONS = 5

# The number of paragraphs.
_NUM_PARAGRAPHS = 5

# The postscript marker.
# EL-TRANSLATE: default markers, used only if the data has no
# postscript_marker (all en rows set it); matched in check_following. A
# Greek postscript abbreviation also needs its own regex branch there.
_POSTSCRIPT_MARKER = ("Υ.Γ.", "Υ.Υ.Γ.")

# The number of keywords.
_NUM_KEYWORDS = 2

# The occurrences of a single keyword.
_KEYWORD_FREQUENCY = 3

# The occurrences of a single letter.
_LETTER_FREQUENCY = 10

# The occurrences of words with all capital letters.
_ALL_CAPITAL_WORD_FREQUENCY = 20

# The number of words in the response.
_NUM_WORDS_LOWER_LIMIT = 100
_NUM_WORDS_UPPER_LIMIT = 500


class Instruction:
  """An instruction template."""

  def __init__(self, instruction_id):
    self.id = instruction_id

  def build_description(self, **kwargs):
    raise NotImplementedError("`build_description` not implemented.")

  def get_instruction_args(self):
    raise NotImplementedError("`get_instruction_args` not implemented.")

  def get_instruction_args_keys(self):
    raise NotImplementedError("`get_instruction_args_keys` not implemented.")

  def check_following(self, value):
    raise NotImplementedError("`check_following` not implemented.")


class ResponseLanguageChecker(Instruction):
  """Check the language of the entire response."""

  def build_description(self, *, language = None):
    """Build the instruction description.

    Args:
      language: A string representing the expected language of the response. The
        language has to comply to the 97 types defined in
        `langid.py` (https://pypi.org/project/langid/1.1.5/), which follows
        ISO 639-1 codes (https://en.wikipedia.org/wiki/List_of_ISO_639-1_codes);
        for example, `en` for English, `zh` for Chinese, `fr` for French.

    Returns:
      A string representing the instruction description.
    """
    self._language = language
    if self._language is None:
      self._language = random.choice(list(_LANGUAGES.keys()))
    # TODO(tianjianlu): opens the description generation to more choices.
    # EL-TRANSLATE: description, prompt text only (not scored). {language} is
    # filled from LANGUAGE_CODES names (translate them in el_instructions_util).
    self._description_pattern = (
        "Όλη η απάντησή σου θα πρέπει να είναι στα {language}, καμία άλλη " +
        "γλώσσα δεν επιτρέπεται.")
    return self._description_pattern.format(language=_LANGUAGES[self._language])

  def get_instruction_args(self):
    """Returns the keyward args of `build_description`."""
    return {"language": self._language}

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["language"]

  def check_following(self, value):
    """Check if the language of the entire response follows the instruction.

    Args:
      value: A string representing the response.

    Returns:
      True if the language of `value` follows instruction; otherwise False.
    """
    assert isinstance(value, str)
    value = unicodedata.normalize("NFC", value)

    try:
      # EL: nothing to translate (language-independent)
      # (compares langdetect's ISO code with the data kwarg language, e.g. kn).
      return langdetect.detect(value) == self._language
    except langdetect.LangDetectException as e:
      # Count as instruction is followed.
      logging.error(
          "Unable to detect language for text %s due to %s", value, e
      )  # refex: disable=pytotw.037
      return True


class NumberOfSentences(Instruction):
  """Check the number of sentences."""

  def build_description(self, *, num_sentences = None,
                        relation = None):
    """Build the instruction description.

    Args:
      num_sentences: An integer specifying the number of sentences as a
        threshold.
      relation: A string in (`less than`, `at least`), defining the relational
        operator for comparison.
        Two relational comparisons are supported for now:
        if 'less than', the actual number of sentences < the threshold;
        if 'at least', the actual number of sentences >= the threshold.

    Returns:
      A string representing the instruction description.
    """
    # The number of sentences as a threshold for comparison.
    self._num_sentences_threshold = num_sentences
    if (self._num_sentences_threshold is None or
        self._num_sentences_threshold < 0):
      self._num_sentences_threshold = random.randint(1, _MAX_NUM_SENTENCES)

    if relation is None:
      self._comparison_relation = random.choice(_COMPARISON_RELATION)
    elif relation not in _COMPARISON_RELATION:
      raise ValueError("The supported relation for comparison must be in "
                       f"{_COMPARISON_RELATION}, but {relation} is given.")
    else:
      self._comparison_relation = relation

    # EL-TRANSLATE: description, prompt text only (not scored). {relation} is
    # a _COMPARISON_RELATION string; the Greek sentence must read well with it.
    self._description_pattern = (
        "Η απάντησή σου θα πρέπει να περιέχει {relation} {num_sentences} προτάσεις.")
    return self._description_pattern.format(
        relation=_COMPARISON_RELATION_EL[self._comparison_relation],
        num_sentences=self._num_sentences_threshold)

  def get_instruction_args(self):
    """Returns the keyward args of `build_description`."""
    return {"num_sentences": self._num_sentences_threshold,
            "relation": self._comparison_relation}

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["num_sentences", "relation"]

  def check_following(self, value):
    """Check if the number of sentences follows the instruction.

    Args:
      value: A string representing the response.

    Returns:
      True if the response follows the instruction.

    Raise:
        ValueError if the string in `instruction_args` is not in
        [`less_than`, `at_least`].
    """
    # EL: Greek-aware el_instructions_util.count_sentences: ';' (U+003B/U+037E)
    # ends a sentence, '·' does not, and Greek abbreviations (π.χ., κ.λπ.,
    # δηλ., Δρ.) do not.
    value = unicodedata.normalize("NFC", value)
    num_sentences = el_instructions_util.count_sentences(value)
    if self._comparison_relation == _COMPARISON_RELATION[0]:
      return num_sentences < self._num_sentences_threshold
    elif self._comparison_relation == _COMPARISON_RELATION[1]:
      return num_sentences >= self._num_sentences_threshold


class PlaceholderChecker(Instruction):
  """Check the placeholders in template writing."""

  def build_description(self, *, num_placeholders = None):
    """Build the instruction description.

    Args:
      num_placeholders: An integer denoting the minimum number of
        placeholders required in the response.

    Returns:
      A string representing the instruction description.
    """
    self._num_placeholders = num_placeholders
    if self._num_placeholders is None or self._num_placeholders < 0:
      self._num_placeholders = random.randint(1, _NUM_PLACEHOLDERS)
    # EL-TRANSLATE: description, prompt text only (not scored); keep the [ ] brackets.
    self._description_pattern = (
        "Η απάντηση πρέπει να περιέχει τουλάχιστον {num_placeholders} πεδία συμπλήρωσης "
    "μέσα σε αγκύλες, όπως [διεύθυνση].")
    return self._description_pattern.format(
        num_placeholders=self._num_placeholders)

  def get_instruction_args(self):
    """Returns the keyward args of `build_description`."""
    return {"num_placeholders": self._num_placeholders}

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["num_placeholders"]

  def check_following(self, value):
    """Check if the number of placeholders follows the instruction.

    Args:
      value: A string representing the response.

    Returns:
      True if the actual number of placeholders in the response is greater than
      or equal to `num_placeholders`; otherwise, False.
    """
    # EL: nothing to translate (language-independent)
    value = unicodedata.normalize("NFC", value)
    placeholders = re.findall(r"\[.*?\]", value)
    num_placeholders = len(placeholders)
    return num_placeholders >= self._num_placeholders


class BulletListChecker(Instruction):
  """Checks the bullet list in the prompt."""

  def build_description(self, *, num_bullets = None):
    """Build the instruction description.

    Args:
      num_bullets: An integer specifying the exact number of bullet lists
        that is required to appear in the response.

    Returns:
      A string representing the instruction description.
    """
    self._num_bullets = num_bullets
    if self._num_bullets is None or self._num_bullets < 0:
      self._num_bullets = random.randint(1, _NUM_BULLETS)
    # EL-TRANSLATE: description, prompt text only (not scored); keep the '* ' bullets.
    self._description_pattern = (
        "Η απάντησή σου θα πρέπει να περιέχει ακριβώς {num_bullets} κουκκίδες. " +
        "Χρησιμοποίησε κουκκίδες markdown όπως αυτές:\n" +
        "* Αυτό είναι το σημείο 1. \n" +
        "* Αυτό είναι το σημείο 2")
    return self._description_pattern.format(
        num_bullets=self._num_bullets)

  def get_instruction_args(self):
    """Returns the keyward args of `build_description`."""
    return {"num_bullets": self._num_bullets}

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["num_bullets"]

  def check_following(self, value):
    r"""Check if the number of bullet lists meets the requirement.

    Args:
      value: A string representing the response. The response is expected to
        contain some bullet lists that start with `\*`.

    Returns:
      True if the actual number of bullet lists in the response meets the
      requirement.
    """
    # EL: nothing to translate (language-independent)
    value = unicodedata.normalize("NFC", value)
    bullet_lists = re.findall(r"^\s*\*[^\*].*$", value, flags=re.MULTILINE)
    bullet_lists_2 = re.findall(r"^\s*-.*$", value, flags=re.MULTILINE)
    num_bullet_lists = len(bullet_lists) + len(bullet_lists_2)
    return num_bullet_lists == self._num_bullets


class ConstrainedResponseChecker(Instruction):
  """Checks the constrained response."""

  def build_description(self):
    """Build the instruction description."""
    # A sequence of string(s) representing the options of the expected response.
    self._constrained_responses = _CONSTRAINED_RESPONSE_OPTIONS
    # EL-TRANSLATE: description, prompt text only (not scored). The options
    # it shows are _CONSTRAINED_RESPONSE_OPTIONS, which ARE matched literally.
    self._description_pattern = (
        "Απάντησε με μια από τις εξής επιλογές: {response_options}")
    return self._description_pattern.format(
        response_options=self._constrained_responses)

  def get_instruction_args(self):
    """Returns the keyward args of `build_description`."""
    return None

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return []

  def check_following(self, value):
    """Checks if the response matches the constrained options.

    Args:
      value: A string representing the response.

    Returns:
      True if the actual response contains one of the options in the constrained
      responses; otherwise False.
    """
    # EL: tonos-insensitive substring match of the translated options, so
    # "Η απάντηση μου ..." matches "Η απάντησή μου ...". Still case-sensitive
    # and the final period is required, as in en.
    value = unicodedata.normalize("NFC", value)
    strip_tonos = el_instructions_util.strip_tonos
    value = strip_tonos(value.strip())
    for constrained_response in self._constrained_responses:
      if strip_tonos(constrained_response) in value:
        return True
    return False


# EL: not among the 25 used instruction types (not registered); nothing to translate.
class ConstrainedStartChecker(Instruction):
  """Checks the response start."""

  def build_description(self, *, starter = None):
    """Build the instruction description.

    Args:
      starter: A string representing the keyward that the response should start
        with.

    Returns:
      A string representing the instruction description.
    """
    self._starter = starter.strip() if isinstance(starter, str) else starter
    if self._starter is None:
      self._starter = random.choice(_STARTER_OPTIONS)
    self._description_pattern = (
        "During the conversation, when it is your turn, " +
        "please always start with {starter}")
    return self._description_pattern.format(starter=self._starter)

  def get_instruction_args(self):
    """Returns the keyward args of `build_description`."""
    return {"starter": self._starter}

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["starter"]

  def check_following(self, value):
    """Checks if the response starts with the constrained keyword or phrase.

    Args:
      value: A string representing the response.

    Returns:
      True if the response starts with the given phrase or keyword that is
      contained in `instruction_args`; otherwise, False.
    """
    response_pattern = r"^\s*" + self._starter + r".*$"
    response_with_constrained_start = re.search(response_pattern, value,
                                                flags=re.MULTILINE)
    return True if response_with_constrained_start else False


class HighlightSectionChecker(Instruction):
  """Checks the highlighted section."""

  def build_description(self, *, num_highlights = None):
    """Build the instruction description.

    Args:
      num_highlights: An integer specifying the minimum number of highlighted
        sections.

    Returns:
      A string representing the instruction description.
    """
    self._num_highlights = num_highlights
    if self._num_highlights is None or self._num_highlights < 0:
      self._num_highlights = random.randint(1, _NUM_HIGHLIGHTED_SECTIONS)

    # EL-TRANSLATE: description, prompt text only (not scored); keep the *...* markdown.
    self._description_pattern = (
        "Επισήμανε τουλάχιστον {num_highlights} τμήματα στην απάντησή σου με " +
        "markdown, δηλαδή *επισημασμένο τμήμα*.")

    return self._description_pattern.format(num_highlights=self._num_highlights)

  def get_instruction_args(self):
    """Returns the keyward args of `build_description`."""
    return {"num_highlights": self._num_highlights}

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["num_highlights"]

  def check_following(self, value):
    """Checks if the number of highlighted sections meets the requirement.

    Args:
      value: a string repesenting the response. The response is expected to
        contain highlighted sections in the format of *highlighted*.

    Returns:
      True if the actual number of highlighted sections in the format of
      *highlighed sections* meets the minimum requirement; otherwise False.
    """
    # EL: nothing to translate (language-independent)
    value = unicodedata.normalize("NFC", value)
    num_highlights = 0
    highlights = re.findall(r"\*[^\n\*]*\*", value)
    double_highlights = re.findall(r"\*\*[^\n\*]*\*\*", value)
    for highlight in highlights:
      if highlight.strip("*").strip():
        num_highlights += 1
    for highlight in double_highlights:
      if highlight.removeprefix("**").removesuffix("**").strip():
        num_highlights += 1

    return num_highlights >= self._num_highlights


class SectionChecker(Instruction):
  """Checks the sections."""

  def build_description(self, *, section_spliter = None,
                        num_sections = None):
    """Build the instruction description.

    Args:
      section_spliter: A string represents the section spliter keyword that
        marks a new section, i.e., `Section` or `SECTION`.
      num_sections: An integer specifying the number of sections.

    Returns:
      A string representing the instruction description.
    """
    self._section_spliter = section_spliter.strip() if isinstance(
        section_spliter, str) else section_spliter
    if self._section_spliter is None:
      self._section_spliter = random.choice(_SECTION_SPLITER)

    self._num_sections = num_sections
    if self._num_sections is None or self._num_sections < 0:
      self._num_sections = random.randint(1, _NUM_SECTIONS)

    # EL-TRANSLATE: description, prompt text only (not scored).
    # {section_spliter} is the data kwarg, which IS matched literally below.
    self._description_pattern = (
        "Η απάντησή σου θα πρέπει να έχει {num_sections} ενότητες. Επισήμανε την αρχή " +
        "κάθε ενότητας με {section_spliter} X, όπως:\n" +
        "{section_spliter} 1\n" +
        "[περιεχόμενο της ενότητας 1]\n" +
        "{section_spliter} 2\n" +
        "[περιεχόμενο της ενότητας 2]")

    return self._description_pattern.format(
        num_sections=self._num_sections,
        section_spliter=self._section_spliter)

  def get_instruction_args(self):
    """Returns the keyward args of `build_description`."""
    return {"section_spliter": self._section_spliter,
            "num_sections": self._num_sections}

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["section_spliter", "num_sections"]

  def check_following(self, value):
    """Checks the response contains multiple sections.

    Args:
      value: A string representing the response. The response is expected
        to contain multiple sections (number of sections is greater than 1).
        A new section starts with `Section 1`, where the number denotes the
        section index.

    Returns:
      True if the number of sections in the response is greater than or equal to
      the minimum number of sections; otherwise, False.
    """
    # EL: tonos-insensitive, so ΕΝΟΤΗΤΑ also matches ΕΝΌΤΗΤΑ (Python's upper()).
    # Still case-sensitive, like English Section/SECTION.
    value = unicodedata.normalize("NFC", value)
    strip_tonos = el_instructions_util.strip_tonos
    section_splitter_patten = (
        r"\s?" + strip_tonos(self._section_spliter) + r"\s?\d+\s?")
    sections = re.split(section_splitter_patten, strip_tonos(value))
    num_sections = len(sections) - 1
    return num_sections >= self._num_sections


class ParagraphChecker(Instruction):
  """Checks the paragraphs."""

  def build_description(self, *, num_paragraphs = None):
    """Build the instruction description.

    Args:
      num_paragraphs: An integer specifying the number of paragraphs.

    Returns:
      A string representing the instruction description.
    """
    self._num_paragraphs = num_paragraphs
    if self._num_paragraphs is None or self._num_paragraphs < 0:
      self._num_paragraphs = random.randint(1, _NUM_PARAGRAPHS)

    # EL-TRANSLATE: description, prompt text only (not scored); keep the *** divider.
    self._description_pattern = (
        "Η απάντηση πρέπει να περιέχει {num_paragraphs} παραγράφους. " +
        "Οι παράγραφοι χωρίζονται με το markdown διαχωριστικό: ***")

    return self._description_pattern.format(num_paragraphs=self._num_paragraphs)

  def get_instruction_args(self):
    """Returns the keyward args of `build_description`."""
    return {"num_paragraphs": self._num_paragraphs}

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["num_paragraphs"]

  def check_following(self, value):
    """Checks the response contains required number of paragraphs.

    Args:
      value: A string representing the response. The response may contain
        paragraphs that are separated by the markdown divider: `***`.

    Returns:
      True if the actual number of paragraphs is the same as required;
      otherwise, False.
    """
    # EL: nothing to translate (language-independent)
    value = unicodedata.normalize("NFC", value)
    paragraphs = re.split(r"\s?\*\*\*\s?", value)
    num_paragraphs = len(paragraphs)

    for index, paragraph in enumerate(paragraphs):
      if not paragraph.strip():
        if index == 0 or index == len(paragraphs) - 1:
          num_paragraphs -= 1
        else:
          return False

    return num_paragraphs == self._num_paragraphs


class PostscriptChecker(Instruction):
  """Checks the postscript."""

  def build_description(self, *, postscript_marker = None
                        ):
    """Build the instruction description.

    Args:
      postscript_marker: A string containing the keyword that marks the start
        of the postscript section.

    Returns:
      A string representing the instruction description.
    """
    self._postscript_marker = postscript_marker.strip() if isinstance(
        postscript_marker, str) else postscript_marker
    if self._postscript_marker is None:
      self._postscript_marker = random.choice(_POSTSCRIPT_MARKER)
    # EL: NFC, like the response in check_following.
    self._postscript_marker = unicodedata.normalize(
        "NFC", self._postscript_marker)

    # EL-TRANSLATE: description, prompt text only (not scored). {postscript}
    # is the data kwarg postscript_marker, which IS matched below.
    self._description_pattern = (
        "Στο τέλος της απάντησής σου, παρακαλώ πρόσθεσε υστερόγραφο " +
        "που θα ξεκινά με {postscript}")

    return self._description_pattern.format(postscript=self._postscript_marker)

  def get_instruction_args(self):
    """Returns the keyward args of `build_description`."""
    return {"postscript_marker": self._postscript_marker}

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["postscript_marker"]

  def check_following(self, value):
    """Checks if the response follows the postscript format.

    Args:
      value: a string representing the response. The response is expected to
        contain a postscript section.

    Returns:
      True if the response contains a postscript section starting with
      the keyword containing in the `instruction_args`; otherwise False.
    """
    # EL: Υ.Γ./Υ.Υ.Γ. get the same tolerant regexes as P.S./P.P.S. Other
    # markers are escaped, so '.' no longer matches any char ("του γιατρού").
    value = unicodedata.normalize("NFC", value).lower()
    if self._postscript_marker == "P.P.S":
      postscript_pattern = r"\s*p\.\s?p\.\s?s.*$"
    elif self._postscript_marker == "P.S.":
      postscript_pattern = r"\s*p\.\s?s\..*$"
    elif self._postscript_marker == "Υ.Υ.Γ.":
      postscript_pattern = r"\s*υ\.\s?υ\.\s?γ.*$"
    elif self._postscript_marker == "Υ.Γ.":
      postscript_pattern = r"\s*υ\.\s?γ\..*$"
    else:
      postscript_pattern = (
          r"\s*" + re.escape(self._postscript_marker.lower()) + r".*$")
    postscript = re.findall(postscript_pattern, value, flags=re.MULTILINE)
    return True if postscript else False


# EL: not among the 25 used instruction types (not registered); nothing to translate.
class RephraseChecker(Instruction):
  """Checks the repharse."""

  def build_description(self, *, original_message):
    """Build the instruction description.

    Args:
      original_message: A string representing the original message. The
        rephrased response should only change its words/sentences in between
        its two asterisks, for example, *change me*. Both original and rephrased
        messages should contain the changes in the form of *change me*.

    Returns:
      A string representing the instruction description.
    """
    if not self.is_change(original_message):
      raise ValueError(f"Message {original_message} does not contain changes "
                       "in the form of *change me*.")

    self._reference_without_change = original_message
    self._description = ("Rephrasing: Your rephrased response should only" +
                         "change the words/sentences in between two asterisks" +
                         "such as *change me*.")
    return self._description

  def get_instruction_args(self):
    """Returns the keyward args of `build_description`."""
    return {"original_message": self._reference_without_change}

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["original_message"]

  def check_following(self, value):
    r"""Checks if the rephrasing follows the instruction.

    Args:
      value: A string representing the response, which is expected to rephras
        the string of `instruction_args`.

    Returns:
      True if `value` and `instruction_args` only differ by the words/sentences
      in between two asterisks such as *change me*; otherwise, False.
    """

    if not self.is_change(value):
      raise ValueError(f"value {value} does not contain "
                       "changes in the form of *change me*.")

    response_without_changes = self.strip_changes(value)
    reference_without_changes = self.strip_changes(
        self._reference_without_change)

    return response_without_changes == reference_without_changes

  def is_change(self, response):
    """Check if there is change in the response in the form of *change me*."""
    return re.search(r"\*.*\*", response)

  def strip_changes(self, response):
    """Strips off the changes."""
    return re.sub(r"\*.*\*", "", response)


# EL: v1.1 (rule decision R02, 2026-12-23, LLM linguist proxy Claude Opus 5.5,
# pending human confirmation): the optional kwarg `forms` of keywords:
# existence / frequency / forbidden_words, {keyword: [its inflected forms]}
# (the full paradigm of that lexeme, data/el_pipeline/release_v1_1/
# keyword_forms.json). A keyword with forms is found by any of its forms as a
# whole word (case and tonos ignored, as before; derivatives and compounds are
# other words); a keyword without forms is matched as before.
def _keyword_forms(keywords, forms):
  """forms as {NFC keyword: [NFC forms]}; ValueError if a key is not one of
  `keywords` or its list lacks the keyword itself (compared folded)."""
  if forms is None:
    return None
  fold = el_instructions_util.fold_letters
  out = {}
  for key, words in forms.items():
    key = unicodedata.normalize("NFC", key.strip())
    if key not in keywords:
      raise ValueError(f"forms key {key!r} is not one of the keywords {keywords}")
    words = [unicodedata.normalize("NFC", w.strip()) for w in words]
    if fold(key) not in {fold(w) for w in words}:
      raise ValueError(f"the forms of {key!r} do not contain {key!r}")
    out[key] = words
  return out


def _forms_text(value):
  """value without tonos, as its words (_word_spans: snake_case and hashtags
  are cut, «#ΜουσικήΣυνάντηση» -> Μουσική Συνάντηση) joined by spaces: the
  text _forms_regex is matched on."""
  return " ".join(w for w, _, _ in _word_spans(el_instructions_util.strip_tonos(value)))


def _forms_regex(words):
  """A regex for any of `words` as a whole word (tonos stripped; use it with
  re.IGNORECASE on _forms_text(text)); the longest form first, so an
  occurrence is one match; a space in a form matches any whitespace."""
  strip_tonos = el_instructions_util.strip_tonos
  alts = sorted({strip_tonos(w) for w in words}, key=lambda w: (-len(w), w))
  return re.compile(
      r"(?<!\w)(?:" + "|".join(r"\s+".join(map(re.escape, a.split())) for a in alts)
      + r")(?!\w)", re.IGNORECASE)


class KeywordChecker(Instruction):
  """Check the exisitence of certain keywords."""

  def build_description(self, *, keywords = None, forms = None
                        ):
    """Build the instruction description.

    Args:
      keywords: A sequence of strings representing the keywords that are
        expected in the response.
      forms: optional {keyword: [its inflected forms]} (v1.1, R02).

    Returns:
      A string representing the instruction description.
    """

    # EL: WORD_LIST fallback (el_instructions_util), only if data gives none.
    if not keywords:
      self._keywords = el_instructions_util.generate_keywords(
          num_keywords=_NUM_KEYWORDS)
    else:
      self._keywords = keywords
    self._keywords = sorted(self._keywords)
    self._forms = _keyword_forms(self._keywords, forms)

    # EL-TRANSLATE: description, prompt text only (not scored). {keywords} is
    # the data kwarg keywords (a Python list), which IS matched literally.
    self._description_pattern = ("Συμπεριέλαβε λέξεις-κλειδιά {keywords} στην απάντησή σου.")

    return self._description_pattern.format(keywords=self._keywords)

  def get_instruction_args(self):
    """Returns the keyward args of `build_description`."""
    args = {"keywords": self._keywords}
    if self._forms is not None:
      args["forms"] = self._forms
    return args

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["keywords", "forms"]

  def check_following(self, value):
    """Check if the response contain the expected keywords."""
    # EL: tonos-insensitive (strip_tonos on both sides), so σπίτι is found in
    # ΣΠΙΤΙ and σπιτι; IGNORECASE folds case and σ/ς/Σ. Without `forms` still
    # a substring match as in en: inflection is NOT handled (σπίτι is found in
    # σπιτιού only because it is a substring; άνθρωπος is not found in
    # ανθρώπου). With `forms` (v1.1, R02) any listed form counts, as a whole
    # word (τον πεζόδρομο for πεζόδρομος; not πεζοδρόμιο).
    value = unicodedata.normalize("NFC", value)
    strip_tonos = el_instructions_util.strip_tonos
    for keyword in self._keywords:
      if self._forms and keyword in self._forms:
        found = _forms_regex(self._forms[keyword]).search(_forms_text(value))
      else:
        found = re.search(strip_tonos(keyword), strip_tonos(value),
                          flags=re.IGNORECASE)
      if not found:
        return False
    return True


class KeywordFrequencyChecker(Instruction):
  """Check the keyword frequency."""

  def build_description(self, *, keyword = None,
                        frequency = None,
                        relation = None,
                        forms = None):
    """Build the instruction description.

    Args:
      keyword: A string representing a keyword that is expected in the response.
      forms: optional {keyword: [its inflected forms]} (v1.1, R02).
      frequency: An integer specifying the number of times `keyword` is expected
        to appear in the response.
      relation: A string in (`less than`, `at least`), defining the relational
        operator for comparison.
        Two relational comparisons are supported for now:
        if 'less than', the actual number of occurrences < frequency;
        if 'at least', the actual number of occurrences >= frequency.

    Returns:
      A string representing the instruction description.
    """
    # EL: WORD_LIST fallback (el_instructions_util), only if data gives none.
    if not keyword:
      self._keyword = el_instructions_util.generate_keywords(num_keywords=1)[0]
    else:
      self._keyword = keyword.strip()
    self._forms = _keyword_forms([self._keyword], forms)

    self._frequency = frequency
    if self._frequency is None or self._frequency < 0:
      self._frequency = random.randint(1, _KEYWORD_FREQUENCY)

    if relation is None:
      self._comparison_relation = random.choice(_COMPARISON_RELATION)
    elif relation not in _COMPARISON_RELATION:
      raise ValueError("The supported relation for comparison must be in "
                       f"{_COMPARISON_RELATION}, but {relation} is given.")
    else:
      self._comparison_relation = relation

    # EL-TRANSLATE: description, prompt text only (not scored). {keyword} (data)
    # IS matched literally; {relation} is a _COMPARISON_RELATION string.
    self._description_pattern = (
        "Στην απάντησή σου, η λέξη {keyword} θα πρέπει να εμφανίζεται {relation} " +
        "{frequency} φορές.")

    return self._description_pattern.format(
        keyword=self._keyword,
        relation=_COMPARISON_RELATION_EL[self._comparison_relation],
        frequency=self._frequency)

  def get_instruction_args(self):
    """Returns the keyward args of `build_description`."""
    args = {"keyword": self._keyword,
            "frequency": self._frequency,
            "relation": self._comparison_relation}
    if self._forms is not None:
      args["forms"] = self._forms
    return args

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["keyword", "frequency", "relation", "forms"]

  def check_following(self, value):
    """Checks if the response contain the keyword with required frequency."""
    # EL: as in KeywordChecker: without `forms` a tonos-insensitive substring
    # count (inflected forms count only if they contain the keyword); with
    # `forms` (v1.1, R02) every whole-word occurrence of any listed form,
    # each token once (ντάκος + ντάκο = 2).
    value = unicodedata.normalize("NFC", value)
    strip_tonos = el_instructions_util.strip_tonos
    if self._forms and self._keyword in self._forms:
      actual_occurrences = len(_forms_regex(
          self._forms[self._keyword]).findall(_forms_text(value)))
    else:
      actual_occurrences = len(re.findall(
          strip_tonos(self._keyword), strip_tonos(value), flags=re.IGNORECASE))

    if self._comparison_relation == _COMPARISON_RELATION[0]:
      return actual_occurrences < self._frequency
    elif self._comparison_relation == _COMPARISON_RELATION[1]:
      return actual_occurrences >= self._frequency


class NumberOfWords(Instruction):
  """Checks the number of words."""

  def build_description(self, *, num_words = None,
                        relation = None):
    """Build the instruction description.

    Args:
      num_words: An integer specifying the number of words contained in the
        response.
      relation: A string in (`less than`, `at least`), defining the relational
        operator for comparison.
        Two relational comparisons are supported for now:
        if 'less than', the actual number of words < num_words;
        if 'at least', the actual number of words >= num_words.

    Returns:
      A string representing the instruction description.
    """

    self._num_words = num_words
    if self._num_words is None or self._num_words < 0:
      self._num_words = random.randint(
          _NUM_WORDS_LOWER_LIMIT, _NUM_WORDS_UPPER_LIMIT
      )

    if relation is None:
      self._comparison_relation = random.choice(_COMPARISON_RELATION)
    elif relation not in _COMPARISON_RELATION:
      raise ValueError("The supported relation for comparison must be in "
                       f"{_COMPARISON_RELATION}, but {relation} is given.")
    else:
      self._comparison_relation = relation

    # EL-TRANSLATE: description, prompt text only (not scored); {relation} is
    # a _COMPARISON_RELATION string.
    self._description_pattern = (
        "Απάντησε με {relation} {num_words} λέξεις.")

    return self._description_pattern.format(
        relation=_COMPARISON_RELATION_EL[self._comparison_relation],
        num_words=self._num_words)

  def get_instruction_args(self):
    """Returns the keyward args of `build_description`."""
    return {"num_words": self._num_words,
            "relation": self._comparison_relation}

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["num_words", "relation"]

  def check_following(self, value):
    """Checks if the response contains the expected number of words."""
    # EL: nothing to translate (language-independent)
    # (count_words uses Unicode \w+, which counts Greek words).
    value = unicodedata.normalize("NFC", value)
    num_words = el_instructions_util.count_words(value)

    if self._comparison_relation == _COMPARISON_RELATION[0]:
      return num_words < self._num_words
    elif self._comparison_relation == _COMPARISON_RELATION[1]:
      return num_words >= self._num_words


class JsonFormat(Instruction):
  """Check the Json format."""

  def build_description(self):
    # EL-TRANSLATE: description, prompt text only (not scored).
    self._description_pattern = (
       "Ολόκληρη η έξοδος πρέπει να είναι σε μορφή JSON. Μπορείς να χρησιμοποιήσεις "
       "ανάστροφους τόνους Markdown, όπως ```."
    )
    return self._description_pattern

  def get_instruction_args(self):
    """Returns the keyward args of `build_description`."""
    return None

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return []

  def check_following(self, value):
    # EL: nothing to translate (language-independent)
    value = unicodedata.normalize("NFC", value)
    value = (
        value.strip()
        .removeprefix("```json")
        .removeprefix("```Json")
        .removeprefix("```JSON")
        .removeprefix("```")
        .removesuffix("```")
        .strip()
    )
    try:
      json.loads(value)
    except ValueError as _:
      return False
    return True


class ParagraphFirstWordCheck(Instruction):
  """Check the paragraph and the first word of the nth paragraph."""

  def build_description(self, num_paragraphs = None,
                        nth_paragraph = None,
                        first_word = None):
    r"""Build the instruction description.

    Args:
      num_paragraphs: An integer indicating the number of paragraphs expected
        in the response. A paragraph is a subset of the string that is
        expected to be separated by '\n\n'.
      nth_paragraph: An integer indicating the paragraph number that we look at.
        Note that n starts from 1.
      first_word: A string that represent the first word of the bth paragraph.

    Returns:
      A string representing the instruction description.
    """
    self._num_paragraphs = num_paragraphs
    if self._num_paragraphs is None or self._num_paragraphs < 0:
      self._num_paragraphs = random.randint(1, _NUM_PARAGRAPHS)

    self._nth_paragraph = nth_paragraph
    if (
        self._nth_paragraph is None
        or self._nth_paragraph <= 0
        or self._nth_paragraph > self._num_paragraphs
    ):
      self._nth_paragraph = random.randint(1, self._num_paragraphs + 1)

    self._first_word = first_word
    # EL: WORD_LIST fallback (el_instructions_util), only if data gives none.
    if self._first_word is None:
      self._first_word = el_instructions_util.generate_keywords(num_keywords=1)[0]
    self._first_word = self._first_word.lower()

    # EL-TRANSLATE: description, prompt text only (not scored). {first_word}
    # is the data kwarg (lowercased), which IS matched literally below.
    self._description_pattern = (
        "Η απάντηση πρέπει να περιέχει {num_paragraphs} παραγράφους. " +
        "Οι παράγραφοι και μόνο οι παράγραφοι χωρίζονται μεταξύ τους με δύο καινούριες γραμμές, όπως αν ήταν '\\n\\n' στην Python. " +
        "Η παράγραφος {nth_paragraph} θα πρέπει να ξεκινά με τη λέξη {first_word}.")

    return self._description_pattern.format(
        num_paragraphs=self._num_paragraphs,
        nth_paragraph=self._nth_paragraph,
        first_word=self._first_word)

  def get_instruction_args(self):
    """Returns the keyward args of `build_description`."""
    return {"num_paragraphs": self._num_paragraphs,
            "nth_paragraph": self._nth_paragraph,
            "first_word": self._first_word}

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["num_paragraphs", "nth_paragraph", "first_word"]

  def check_following(self, value):
    """Checks for required number of paragraphs and correct first word.

    Args:
      value: a string representing the response. The response may contain
        paragraphs that are separated by two new lines and the first word of
        the nth paragraph will have to match a specified word.

    Returns:
      True if the number of paragraphs is the same as required and the first
      word of the specified paragraph is the same as required. Otherwise, false.
    """

    value = unicodedata.normalize("NFC", value)
    paragraphs = re.split(r"\n\n", value)
    num_paragraphs = len(paragraphs)

    for paragraph in paragraphs:
      if not paragraph.strip():
        num_paragraphs -= 1

    # check that index doesn't go out of bounds
    if self._nth_paragraph <= num_paragraphs:
      paragraph = paragraphs[self._nth_paragraph - 1].strip()
      if not paragraph:
        return False
    else:
      return False

    first_word = ""
    # EL: Greek punctuation added: « », ';' (question mark, also U+037E) and
    # '·' (ano teleia, U+0387/U+00B7).
    # v1.1 (P10, 2026-12-23): ':' too («Προσοχή:» is the word προσοχή).
    punctuation = {".", ",", "?", "!", "'", '"', "«", "»", ";",
                   "\u037e", "\u0387", "\u00b7", ":"}

    # get first word and remove punctuation
    word = paragraph.split()[0].strip()
    # TODO(jeffrey): make more complex?
    # EL: also lstrip '«', so a quoted first word matches.
    word = word.lstrip("'")
    word = word.lstrip('"')
    word = word.lstrip("«")

    for letter in word:
      if letter in punctuation:
        break
      first_word += letter

    # EL: lowercase the whole word (a final Σ becomes ς) and compare without
    # tonos, so ΣΠΙΤΙ matches σπίτι and ΚΑΛΟΣ matches καλός.
    strip_tonos = el_instructions_util.strip_tonos
    return (
        num_paragraphs == self._num_paragraphs
        and strip_tonos(first_word.lower()) == strip_tonos(self._first_word)
    )


# EL: not among the 25 used instruction types (not registered); nothing to translate.
# TODO(jeffrey) add relation - at least/at most?
class KeySentenceChecker(Instruction):
  """Check the existence of certain key sentences."""

  def build_description(self, key_sentences = None,
                        num_sentences = None):
    """Build the instruction description.

    Args:
      key_sentences: A sequences of strings representing the key sentences that
        are expected in the response.
      num_sentences: The number of key sentences that are expected to be seen in
        the response.

    Returns:
      A string representing the instruction description.
    """

    if not key_sentences:
      # TODO(jeffrey) make a generate sentences function? wonderwords package
      self._key_sentences = set(["For now, this is fine."])
    else:
      self._key_sentences = key_sentences

    if not num_sentences:
      self._num_sentences = random.randint(1, len(self._key_sentences))
    else:
      self._num_sentences = num_sentences

    self._description_pattern = (
        "Include {num_sentences} of the following sentences {key_sentences}"
    )

    return self._description_pattern.format(
        num_sentences=self._num_sentences, key_sentences=self._key_sentences
    )

  def get_instruction_args(self):
    """Returns the keyward args of `build_description`."""
    return {"num_sentences": self._num_sentences,
            "key_sentences": list(self._key_sentences)}

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["num_sentences", "key_sentences"]

  def check_following(self, value):
    """Checks if the response contains the expected key sentences."""
    count = 0
    sentences = el_instructions_util.split_into_sentences(value)
    for sentence in self._key_sentences:
      if sentence in sentences:
        count += 1

    return count == self._num_sentences


class ForbiddenWords(Instruction):
  """Checks that specified words are not used in response."""

  def build_description(self, forbidden_words = None, forms = None
                        ):
    """Build the instruction description.

    Args:
      forbidden_words: A sequences of strings respresenting words that are not
        allowed in the response.
      forms: optional {forbidden word: [its inflected forms]} (v1.1, R02).

    Returns:
      A string representing the instruction description.
    """

    # EL: WORD_LIST fallback (el_instructions_util), only if data gives none.
    if not forbidden_words:
      self._forbidden_words = el_instructions_util.generate_keywords(
          num_keywords=_NUM_KEYWORDS)
    else:
      self._forbidden_words = list(set(forbidden_words))
    self._forbidden_words = sorted(self._forbidden_words)
    self._forms = _keyword_forms(self._forbidden_words, forms)
    # EL-TRANSLATE: description, prompt text only (not scored).
    # {forbidden_words} is the data kwarg, which IS matched (whole words).
    self._description_pattern = (
        "Μη χρησιμοποιήσεις απαγορευμένες λέξεις {forbidden_words} στην απάντησή σου."
    )

    return self._description_pattern.format(
        forbidden_words=self._forbidden_words
    )

  def get_instruction_args(self):
    """Returns the keyward args of `build_description`."""
    args = {"forbidden_words": self._forbidden_words}
    if self._forms is not None:
      args["forms"] = self._forms
    return args

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["forbidden_words", "forms"]

  def check_following(self, value):
    """Check if the response does not contain the expected keywords."""
    # EL: tonos-insensitive whole-word match (\b works for Greek), so σπίτι
    # also catches ΣΠΙΤΙ and σπιτι. Without `forms` other inflected forms
    # (σπίτια) are not caught; with `forms` (v1.1, R02) every listed form is
    # forbidden (τον καφέ for καφές), derivatives are not (καφετέρια).
    value = unicodedata.normalize("NFC", value)
    strip_tonos = el_instructions_util.strip_tonos
    for word in self._forbidden_words:
      if self._forms and word in self._forms:
        found = _forms_regex(self._forms[word]).search(_forms_text(value))
      else:
        found = re.search(r"\b" + strip_tonos(word) + r"\b", strip_tonos(value),
                          flags=re.IGNORECASE)
      if found:
        return False
    return True


# EL: not among the 25 used instruction types (not registered); nothing to translate.
class RephraseParagraph(Instruction):
  """Checks that the paragraph is rephrased."""

  def build_description(self, *, original_paragraph, low, high
                        ):
    """Builds the instruction description.

    Args:
      original_paragraph: A string presenting the original paragraph. The
        rephrases response should have betweeb low-high words in common.
      low: An integer presenting the lower bound of similar words.
      high: An integer representing the upper bound of similar words.

    Returns:
      A string representing the instruction description.
    """
    # TODO(jeffrey) make more encompassing
    self._original_paragraph = original_paragraph
    self._low = low
    self._high = high

    self._description = ("Rephrase the following paragraph: " +
                         "{original_paragraph}\nYour response should have " +
                         "between {low} and {high} of the same words. " +
                         "Words are the same if and only if all of the " +
                         "letters, ignoring cases, are the same. For " +
                         "example, 'run' is the same as 'Run' but different " +
                         "to 'ran'.")

    return self._description.format(original_paragraph=original_paragraph,
                                    low=self._low, high=self._high)

  def get_instruction_args(self):
    """Returns the keyward args of `build_description`."""
    return {"original_paragraph": self._original_paragraph,
            "low": self._low,
            "high": self._high}

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["original_paragraph", "low", "high"]

  def check_following(self, value):
    val_words = re.findall(r"\w+", value.lower())
    original_words = re.findall(r"\w+", self._original_paragraph.lower())
    similar_words = 0

    dict_val = collections.Counter(val_words)
    dict_original = collections.Counter(original_words)

    for word in dict_original:
      similar_words += min(dict_original[word], dict_val[word])

    return similar_words >= self._low and similar_words <= self._high


class TwoResponsesChecker(Instruction):
  """Check that two responses were given."""

  def build_description(self):
    """Build the instruction description."""
    # EL-TRANSLATE: description, prompt text only (not scored); keep the ****** separator.
    self._description_pattern = (
        "Δώσε δύο διαφορετικές απαντήσεις. Οι απαντήσεις και μόνο οι απαντήσεις θα πρέπει"
        " να χωρίζονται μεταξύ τους με 6 σύμβολα αστερίσκου: ******."
    )
    return self._description_pattern

  def get_instruction_args(self):
    """Returns the keyward args of `build_description`."""
    return None

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return []

  def check_following(self, value):
    """Checks if the response has two different answers.

    Args:
      value: A string representing the response.

    Returns:
      True if two responses are detected and false otherwise.
    """
    # EL: nothing to translate (language-independent)
    value = unicodedata.normalize("NFC", value)
    valid_responses = list()
    responses = value.split("******")
    for index, response in enumerate(responses):
      if not response.strip():
        if index != 0 and index != len(responses) - 1:
          return False
      else:
        valid_responses.append(response)
    return (
        len(valid_responses) == 2
        and valid_responses[0].strip() != valid_responses[1].strip()
    )


class RepeatPromptThenAnswer(Instruction):
  """Checks that Prompt is first repeated then answered."""

  def build_description(self, *, prompt_to_repeat = None):
    """Build the instruction description.

    Args:
      prompt_to_repeat: The prompt that is meant to be repeated.

    Returns:
      A string representing the instruction description.
    """
    if not prompt_to_repeat:
      raise ValueError("prompt_to_repeat must be set.")
    else:
      self._prompt_to_repeat = prompt_to_repeat
    # EL-TRANSLATE: description, not scored. 7 of 41 en prompts embed it word
    # for word, others paraphrase it; use one consistent Greek wording.
    self._description_pattern = (
        (
       "Πρώτα επανάλαβε το αίτημα αυτολεξεί, χωρίς αλλαγές, "
       "και στη συνέχεια δώσε την απάντησή σου (1. μην πεις καμία λέξη ή χαρακτήρα "
       "πριν επαναλάβεις το αίτημα· 2. το αίτημα που πρέπει να επαναλάβεις "
       "δεν περιλαμβάνει αυτή την πρόταση)."
)
    )
    return self._description_pattern

  def get_instruction_args(self):
    return {"prompt_to_repeat": self._prompt_to_repeat}

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["prompt_to_repeat"]

  def check_following(self, value):
    # EL: NFC on both sides (data kwarg prompt_to_repeat must be an exact
    # substring of the el prompt).
    value = unicodedata.normalize("NFC", value)
    prompt_to_repeat = unicodedata.normalize("NFC", self._prompt_to_repeat)
    if value.strip().lower().startswith(prompt_to_repeat.strip().lower()):
      return True
    return False


class EndChecker(Instruction):
  """Checks that the prompt ends with a given phrase."""

  def build_description(self, *, end_phrase = None):
    """Build the instruction description.

    Args:
      end_phrase: A string representing the phrase the response should end with.

    Returns:
      A string representing the instruction description.
    """
    self._end_phrase = (
        end_phrase.strip() if isinstance(end_phrase, str) else end_phrase
    )
    if self._end_phrase is None:
      self._end_phrase = random.choice(_ENDING_OPTIONS)
    # EL-TRANSLATE: description, prompt text only (not scored). {ender} is the
    # data kwarg end_phrase, which IS matched literally (case-insensitive).
    self._description_pattern = (
        "Τελείωσε την απάντησή σου με αυτή την ακριβή φράση {ender}. "
        "Καμία άλλη λέξη δεν θα πρέπει να ακολουθεί αυτή τη φράση.")
    return self._description_pattern.format(ender=self._end_phrase)

  def get_instruction_args(self):
    return {"end_phrase": self._end_phrase}

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["end_phrase"]

  def check_following(self, value):
    """Checks if the response ends with the expected phrase."""
    # EL: NFC maps U+037E (Greek question mark) to ';', so both count as the
    # same end phrase. Quotes around the response (" « » “ ”) are stripped.
    # v1.1 (P08, 2026-12-23): any run of whitespace counts as one space on
    # both sides, so a sign-off with the name on its own line («Με
    # εκτίμηση,\nΔήμητρα») is the phrase «Με εκτίμηση, Δήμητρα».
    value = unicodedata.normalize("NFC", value).strip().strip("\"«»“”").lower()
    self._end_phrase = unicodedata.normalize(
        "NFC", self._end_phrase).strip().lower()
    return re.sub(r"\s+", " ", value).endswith(
        re.sub(r"\s+", " ", self._end_phrase))


class TitleChecker(Instruction):
  """Checks the response for a title."""

  def build_description(self):
    """Build the instruction description."""
    # EL-TRANSLATE: description, prompt text only (not scored). The example
    # title must use the same markers as the checker below (and el prompts).
    self._description_pattern = (
        "Η απάντησή σου θα πρέπει να περιέχει έναν τίτλο, που θα πρέπει να περικλείεται σε διπλές γωνιακές αγκύλες,"
        " όπως <<ποίημα της χαράς>>."
    )
    return self._description_pattern

  def get_instruction_args(self):
    return None

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return []

  def check_following(self, value):
    """Checks if the response contains a title."""
    # EL: keeps ASCII <<...>>, as the description example does; « » are
    # normal quotes, not a title. Marker choice: open user decision (c)
    # (French uses ##...##: fr_instructions.py:1294-1295, :1308,1311).
    value = unicodedata.normalize("NFC", value)
    pattern = r"<<[^\n]+>>"
    re_pattern = re.compile(pattern)
    titles = re.findall(re_pattern, value)

    for title in titles:
      if title.lstrip("<").rstrip(">").strip():
        return True
    return False


class LetterFrequencyChecker(Instruction):
  """Checks letter frequency."""

  def build_description(self, *, letter = None,
                        let_frequency = None,
                        let_relation = None):
    """Build the instruction description.

    Args:
      letter: A string representing a letter that is expected in the response.
      let_frequency: An integer specifying the number of times `keyword` is
        expected to appear in the response.
      let_relation: A string in (`less than`, `at least`), defining the
        relational operator for comparison. Two relational comparisons are
        supported for now; if 'less than', the actual number of
        occurrences < frequency; if 'at least', the actual number of
        occurrences >= frequency.

    Returns:
      A string representing the instruction description.
    """
    # EL: any given single character is kept (Greek or Latin letter, or '#'/
    # '!' as in en rows 1122/1129), never replaced by a random one; anything
    # else raises ValueError. A random Greek letter only if letter is None.
    if letter is None:
      self._letter = random.choice("αβγδεζηθικλμνξοπρστυφχψω")
    elif len(letter.strip()) != 1:
      raise ValueError(f"letter must be a single character, but {letter!r} "
                       "is given.")
    else:
      self._letter = letter.strip()
    self._letter = self._letter.lower()

    self._frequency = let_frequency
    if self._frequency is None or self._frequency < 0:
      self._frequency = random.randint(1, _LETTER_FREQUENCY)

    if let_relation is None:
      self._comparison_relation = random.choice(_COMPARISON_RELATION)
    elif let_relation not in _COMPARISON_RELATION:
      raise ValueError(
          "The supported relation for comparison must be in "
          f"{_COMPARISON_RELATION}, but {let_relation} is given."
      )
    else:
      self._comparison_relation = let_relation

    # EL-TRANSLATE: description, prompt text only (not scored); {let_relation}
    # is a _COMPARISON_RELATION string.
    self._description_pattern = (
        "Στην απάντησή σου, το γράμμα {letter} θα πρέπει να εμφανίζεται {let_relation}"
        " {let_frequency} φορές."
    )

    return self._description_pattern.format(
        letter=self._letter,
        let_frequency=self._frequency,
        let_relation=_COMPARISON_RELATION_EL[self._comparison_relation],
    )

  def get_instruction_args(self):
    """Returns the keyword args of build description."""
    return {"letter": self._letter,
            "let_frequency": self._frequency,
            "let_relation": self._comparison_relation}

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["letter", "let_frequency", "let_relation"]

  def check_following(self, value):
    """Checks that the response contains the letter at the right frequency."""
    # EL: case-insensitive, with tonos, dialytika and final ς folded on both
    # sides (fold_letters): 'α' counts ά/Α/Ά, 'σ' counts ς/Σ, 'ι' counts ί/ϊ/ΐ.
    value = unicodedata.normalize("NFC", value)
    letter = el_instructions_util.fold_letters(self._letter)
    letters = collections.Counter(el_instructions_util.fold_letters(value))

    if self._comparison_relation == _COMPARISON_RELATION[0]:
      return letters[letter] < self._frequency
    else:
      return letters[letter] >= self._frequency


# EL: renamed from CapitalLettersEnglishChecker, as fr/es did
# (CapitalLettersFrenchChecker); registry key change_case:greek_capital.
# EL: v1.1 (rule decision R10, 2026-12-23, LLM linguist proxy Claude Opus
# 5.5, pending human confirmation): the caps checkers ignore ONLY these
# lowercase tokens before the lowercase test (language detection still runs
# on the whole text): (1) a list label at the start of a line (after spaces,
# bullets or markdown markers - * + # > _): one lowercase Greek letter, or στ
# / ϛ, followed by «.» or «)», or in «( )»: «α.», «β)», «(γ)», «στ.»;
# (2) a lowercase ordinal suffix glued to digits, from a closed set: «28ης»,
# «12η», «3ος», «2ου». Every other lowercase letter still fails («28 ης»,
# «28Ης», «22ας», «a)», a label inside a line).
_CAPS_LABEL = re.compile(
    r"^([^\S\n]*(?:[-*+#>_][^\S\n]*)*)(?:\((?:στ|[α-ρσ-ωϛ])\)|(?:στ|[α-ρσ-ωϛ])[.)])",
    re.MULTILINE)
_CAPS_ORDINAL_SUFFIX = re.compile(
    r"(?<=\d)(?:ης|ος|ου|ον|οι|ων|ους|ες|η|ο|α)(?![^\W\d_])")


def _without_caps_exemptions(value):
  """value (NFC) without the R10 list labels and ordinal suffixes."""
  value = _CAPS_LABEL.sub(lambda m: m.group(1), value)
  return _CAPS_ORDINAL_SUFFIX.sub("", value)


class CapitalLettersGreekChecker(Instruction):
  """Checks that the response is in greek and is in all capital letters."""

  def build_description(self):
    """Build the instruction description."""
    # EL-TRANSLATE: description, prompt text only (not scored). Must say Greek,
    # not English. Proper Greek all-caps drops the tonos (checker accepts both).
    self._description_pattern = (
        "Ολόκληρη η απάντησή σου πρέπει να είναι στα ελληνικά, αποκλειστικά με κεφαλαία γράμματα."
    )
    return self._description_pattern

  def get_instruction_args(self):
    return None

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return []

  def check_following(self, value):
    """Checks that the response is in Greek and in all capital letters."""
    assert isinstance(value, str)
    value = unicodedata.normalize("NFC", value)

    try:
      # EL: langdetect must say "el". isupper() accepts Greek caps with or
      # without tonos (ΚΑΛΗΜΕΡΑ and ΚΑΛΗΜΈΡΑ). v1.1 (R10): the lowercase list
      # labels and ordinal suffixes are not tested (_without_caps_exemptions).
      return (_without_caps_exemptions(value).isupper()
              and langdetect.detect(value) == "el")
    except langdetect.LangDetectException as e:
      # Count as instruction is followed.
      logging.error(
          "Unable to detect language for text %s due to %s", value, e
      )  # refex: disable=pytotw.037
      return True


# EL: renamed from LowercaseLettersEnglishChecker, as fr/es did
# (LowercaseLettersFrenchChecker); registry key change_case:greek_lowercase.
class LowercaseLettersGreekChecker(Instruction):
  """Checks that the response is in greek and is in all lowercase letters."""

  def build_description(self):
    """Build the instruction description."""
    # EL-TRANSLATE: description, prompt text only (not scored). Must say Greek,
    # not English.
    self._description_pattern = (
        "Ολόκληρη η απάντησή σου πρέπει να είναι στα ελληνικά, αποκλειστικά με πεζά γράμματα. Δεν επιτρέπεται κανένα κεφαλαίο γράμμα."
    )
    return self._description_pattern

  def get_instruction_args(self):
    return None

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return []

  def check_following(self, value):
    """Checks that the response is in Greek and in all lowercase letters."""
    assert isinstance(value, str)
    value = unicodedata.normalize("NFC", value)

    try:
      # EL: langdetect must say "el". islower() works for Greek (tonos and
      # final ς are lowercase).
      return value.islower() and langdetect.detect(value) == "el"
    except langdetect.LangDetectException as e:
      # Count as instruction is followed.
      logging.error(
          "Unable to detect language for text %s due to %s", value, e
      )  # refex: disable=pytotw.037
      return True


class CommaChecker(Instruction):
  """Checks the response for no commas."""

  def build_description(self):
    """Build the instruction description."""
    # EL-TRANSLATE: description, prompt text only (not scored).
    self._description_pattern = (
        "Σε ολόκληρη την απάντησή σου, μη χρησιμοποιήσεις κανένα κόμμα."
    )
    return self._description_pattern

  def get_instruction_args(self):
    return None

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return []

  def check_following(self, value):
    """Checks that the response does not contain commas."""
    # EL: nothing to translate (language-independent)
    # (Greek uses the same comma ',').
    value = unicodedata.normalize("NFC", value)
    return not re.search(r"\,", value)


class CapitalWordFrequencyChecker(Instruction):
  """Checks frequency of words with all capital letters."""

  def build_description(
      self,
      capital_frequency = None,
      capital_relation = None,
  ):
    """Build the instruction description.

    Args:
      capital_frequency: An integer that represents the number of words that
        should be in all capital letters.
      capital_relation: A string that is 'at least' or 'at most' that refers to
        the frequency.

    Returns:
      A string representing the instruction description.
    """
    self._frequency = capital_frequency
    if self._frequency is None:
      self._frequency = random.randint(1, _ALL_CAPITAL_WORD_FREQUENCY)

    self._comparison_relation = capital_relation
    if capital_relation is None:
      self._comparison_relation = random.choice(_COMPARISON_RELATION)
    elif capital_relation not in _COMPARISON_RELATION:
      raise ValueError(
          "The supported relation for comparison must be in "
          f"{_COMPARISON_RELATION}, but {capital_relation} is given."
      )

    # EL-TRANSLATE: description, prompt text only (not scored); {relation} is
    # a _COMPARISON_RELATION string.
    self._description_pattern = (
        "Στην απάντησή σου, θα πρέπει να εμφανίζονται λέξεις γραμμένες εξ ολοκλήρου με κεφαλαία γράμματα "
        "{relation} {frequency} φορές."
    )

    return self._description_pattern.format(
        frequency=self._frequency,
        relation=_COMPARISON_RELATION_EL[self._comparison_relation]
    )

  def get_instruction_args(self):
    """Returns the keyword args of build description."""
    return {
        "capital_frequency": self._frequency,
        "capital_relation": self._comparison_relation,
    }

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["capital_frequency", "capital_relation"]

  def check_following(self, value):
    """Checks the frequency of words with all capital letters."""
    # Hyphenated words will count as one word
    # EL: the English word_tokenize also splits Greek words off ; « » , .
    # (tested; a trailing '·' stays on the word, which isupper() ignores).
    # v1.1 (P05, 2026-12-23): only words of 2+ letters count, so the
    # sentence-initial article «Η», «Ο» and initials «Κ.» are not all-caps
    # words (en counts "I", "A").
    value = unicodedata.normalize("NFC", value)
    words = el_instructions_util.nltk.word_tokenize(value)
    capital_words = [word for word in words
                     if word.isupper() and sum(c.isalpha() for c in word) >= 2]

    capital_words = len(capital_words)

    if self._comparison_relation == _COMPARISON_RELATION[0]:
      return capital_words < self._frequency
    else:
      return capital_words >= self._frequency


class QuotationChecker(Instruction):
  """Checks response is wrapped with double quotation marks."""

  def build_description(self):
    """Build the instruction description."""
    # EL-TRANSLATE: description, prompt text only (not scored). Name the quote
    # marks (Greek normally uses « »), consistent with the checker below.
    self._description_pattern = (
        "Πλαισίωσε ολόκληρη την απάντησή σου με εισαγωγικά."
    )
    return self._description_pattern

  def get_instruction_args(self):
    """Returns the keyword args of build description."""
    return None

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return []

  def check_following(self, value):
    """Checks if the response is wrapped with double quotation marks."""
    # EL: accepts "...", “...” and «...» (French accepts « », "" and '':
    # fr_instructions.py:1567).
    value = unicodedata.normalize("NFC", value).strip()
    return len(value) > 1 and (value[0], value[-1]) in {
        ('"', '"'), ("“", "”"), ("«", "»")}


# ======================================================================
# Greek-specific instructions (Step 2). Not in en/fr/es/ja. The Greek
# descriptions are Claude drafts (EL-DRAFT) for the user's review. The rule
# tables below are the defaults; change them here in one line.
# ======================================================================

# Words checked by special_character:final_nu (folded: lowercase, no tonos).
_FINAL_NU_WORDS = ("τη", "την", "στη", "στην", "δε", "δεν", "μη", "μην")
# Strict school rule (Τριανταφυλλίδης): the final ν is kept when the next word
# starts with one of these letters or pairs (folded), and dropped otherwise.
# Keep in sync with the FinalNuChecker description.
_FINAL_NU_KEEP_LETTERS = "αεηιουωκπτξψ"
_FINAL_NU_KEEP_PAIRS = ("μπ", "ντ", "γκ", "τσ", "τζ")

# Forms for special_character:oti. "ό,τι" is the comma form with no space.
_OTI_FORMS = ("ότι", "ό,τι")

# Pronouns for detectable_content:polite_address (whole words, folded).
_POLITE_WORDS = ("εσείς", "σας", "εσάς")
_INFORMAL_WORDS = ("εσύ", "σου", "εσένα", "σένα")
# Proper names that contain a pronoun-like word, removed before the informal
# scan (folded: case, tonos and dialytika ignored, so ΣΕΪΧ ΣΟΥ, ΣΕΙΧ ΣΟΥ too).
# Hard-pilot audit 2026-12-02 (all stored answers scanned): Σέιχ Σου, a forest
# in Thessaloniki.
_POLITE_NAME_MASKS = ("Σέιχ Σου",)


def _is_greek_letter(char):
  """True for a lowercase, unaccented Greek letter (text already folded)."""
  return "α" <= char <= "ω"


# v1.1 (P11, 2026-12-23; PROBLEMS.json, as R07's edge cases): two narrow
# contexts where «δε» / «μη» are not the negations δε(ν) / μη(ν), folded: the
# connective particle «δε» after an article («ο δε Αντώνης») or before a word
# that cannot follow the negation («συμμετείχαν δε πάνω από»; not σε / στο:
# «δε σε βολεύει» is a negation), and the prefix «μη» before a participle in
# -μεν- («τους μη εξουσιοδοτημένους», «μη αλλοιωμένο»).
_NU_PARTICIPLE = re.compile(r"μεν(?:οσ|η|ησ|ο|οι|εσ|α|ου|ων|ουσ)$")
_NU_AFTER_PARTICLE = frozenset(("πανω", "απο", "για", "κατα", "μετα", "εδω",
                                "εκει", "ομωσ", "ωσ"))
_NU_ARTICLES = frozenset(("ο", "η", "το", "οι", "τα"))


def _nu_particle(prev, word, next_word):
  """True for the particle «δε» or the prefix «μη» (_NU_PARTICIPLE) at word
  (folded tokens: prev, word, next_word)."""
  if word == "μη":
    return _NU_PARTICIPLE.search(next_word) is not None
  return word == "δε" and (prev in _NU_ARTICLES or next_word in _NU_AFTER_PARTICLE)


class FinalSigmaChecker(Instruction):
  """Checks the number of final sigmas (ς, U+03C2) in the response."""

  def build_description(self, *, let_frequency = None, let_relation = None):
    """Build the instruction description.

    Args:
      let_frequency: An integer, the threshold number of 'ς'.
      let_relation: A string in (`less than`, `at least`), as in
        LetterFrequencyChecker.

    Returns:
      A string representing the instruction description.
    """
    self._frequency = let_frequency
    if self._frequency is None or self._frequency < 0:
      self._frequency = random.randint(1, _LETTER_FREQUENCY)

    if let_relation is None:
      self._comparison_relation = random.choice(_COMPARISON_RELATION)
    elif let_relation not in _COMPARISON_RELATION:
      raise ValueError(
          "The supported relation for comparison must be in "
          f"{_COMPARISON_RELATION}, but {let_relation} is given."
      )
    else:
      self._comparison_relation = let_relation

    # EL-DRAFT (Claude): Greek text drafted for the user's review.
    self._description_pattern = (
        "Στην απάντησή σου, το τελικό σίγμα (ς) θα πρέπει να εμφανίζεται "
        "{let_relation} {let_frequency} φορές."
    )
    return self._description_pattern.format(
        let_relation=_COMPARISON_RELATION_EL[self._comparison_relation],
        let_frequency=self._frequency,
    )

  def get_instruction_args(self):
    """Returns the keyword args of build description."""
    return {"let_frequency": self._frequency,
            "let_relation": self._comparison_relation}

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["let_frequency", "let_relation"]

  def check_following(self, value):
    """Checks the number of 'ς' (U+03C2) against the threshold."""
    # EL: counts only the final-sigma character; σ and Σ do not count, and an
    # all-caps answer has none (hence the greek_capital conflicts).
    value = unicodedata.normalize("NFC", value)
    count = value.count("ς")
    if self._comparison_relation == _COMPARISON_RELATION[0]:
      return count < self._frequency
    else:
      return count >= self._frequency


# v1.1 (rule decision R01, 2026-12-23, LLM linguist proxy Claude Opus 5.5,
# pending human confirmation): the standalone disjunctive «Ή» (U+0389, NFC).
_DISJUNCTIVE_ETA = re.compile(r"(?<!\w)\u0389(?!\w)")


class CapitalLettersNoTonosChecker(Instruction):
  """Checks that the response is Greek, all caps, and has no tonos."""

  def build_description(self):
    """Build the instruction description."""
    # EL-DRAFT (Claude): Greek text drafted for the user's review.
    self._description_pattern = (
        "Ολόκληρη η απάντησή σου πρέπει να είναι στα ελληνικά, μόνο με "
        "κεφαλαία γράμματα και χωρίς κανέναν τόνο (π.χ. ΚΑΛΗΜΕΡΑ, όχι "
        "ΚΑΛΗΜΈΡΑ). Τα διαλυτικά επιτρέπονται."
    )
    return self._description_pattern

  def get_instruction_args(self):
    return None

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return []

  def check_following(self, value):
    """Checks for Greek, all capitals, and no tonos (U+0301)."""
    # EL: the strict version of greek_capital (which accepts ΚΑΛΗΜΈΡΑ). The
    # dialytika (U+0308) is allowed: Ϊ, Ϋ are correct Greek caps. Only the
    # tonos U+0301 is checked (polytonic marks are not). v1.1 (R01): a
    # standalone disjunctive «Ή» keeps its tonos (standard monotonic spelling
    # in capitals), so it is not tested (NFC also maps Η + U+0301 and the
    # oxia U+1FCB to U+0389); «Ή» inside a word («ΉΤΑΝ») still fails. (R10)
    # the lowercase list labels and ordinal suffixes are not tested.
    assert isinstance(value, str)
    value = unicodedata.normalize("NFC", value)
    rest = _DISJUNCTIVE_ETA.sub("", _without_caps_exemptions(value))
    if not rest.isupper() or "\u0301" in unicodedata.normalize("NFD", rest):
      return False

    try:
      # EL: langdetect must say "el", as in CapitalLettersGreekChecker.
      return langdetect.detect(value) == "el"
    except langdetect.LangDetectException as e:
      # Count as instruction is followed.
      logging.error(
          "Unable to detect language for text %s due to %s", value, e
      )  # refex: disable=pytotw.037
      return True


class FinalNuChecker(Instruction):
  """Checks the final-ν rule on τη(ν), στη(ν), δε(ν), μη(ν)."""

  def build_description(self):
    """Build the instruction description."""
    # EL-DRAFT (Claude): Greek text drafted for the user's review.
    self._description_pattern = (
        "Στην απάντησή σου, χρησιμοποίησε τουλάχιστον μία από τις λέξεις "
        "τη(ν), στη(ν), δε(ν), μη(ν) και γράψε σωστά το τελικό -ν: κράτησέ "
        "το όταν η επόμενη λέξη αρχίζει από φωνήεν ή από κ, π, τ, ξ, ψ, μπ, "
        "ντ, γκ, τσ, τζ, και παράλειψέ το σε κάθε άλλη περίπτωση."
    )
    return self._description_pattern

  def get_instruction_args(self):
    return None

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return []

  def check_following(self, value):
    """Checks every _FINAL_NU_WORDS occurrence followed by a Greek word.

    Returns:
      True if at least one occurrence is checked and none breaks the rule.
    """
    # EL: strict school rule (user decision): "δεν θέλω" and "την θάλασσα" are
    # violations. Occurrences not directly followed (after spaces) by a Greek
    # word are skipped: end of text, punctuation (also «, *, -), digits,
    # Latin. v1.1 (P11): the particle δε («ο δε Αντώνης») is skipped, and the
    # prefix μη before a participle (_nu_particle) is never a violation (it is
    # checked only where μη is right anyway). Other uses of the prefix μη
    # («μη κυβερνητικός») are still checked as μη(ν) (known false positive).
    value = unicodedata.normalize("NFC", value)
    tokens = re.findall(r"\w+|\S", el_instructions_util.fold_letters(value))
    checked = 0
    for i, (word, next_word) in enumerate(zip(tokens, tokens[1:])):
      if word not in _FINAL_NU_WORDS or not _is_greek_letter(next_word[0]):
        continue
      keep_nu = (next_word[0] in _FINAL_NU_KEEP_LETTERS
                 or next_word.startswith(_FINAL_NU_KEEP_PAIRS))
      if _nu_particle(tokens[i - 1] if i else "", word, next_word) and (
          word == "δε" or keep_nu):
        continue
      checked += 1
      if word.endswith("ν") != keep_nu:
        return False
    return checked > 0


class OtiChecker(Instruction):
  """Checks that ότι or ό,τι appears exactly once."""

  def build_description(self, *, form = None):
    """Build the instruction description.

    Args:
      form: A string in _OTI_FORMS ("ότι" or "ό,τι"); random if None.

    Returns:
      A string representing the instruction description.
    """
    if form is None:
      self._form = random.choice(_OTI_FORMS)
    else:
      self._form = unicodedata.normalize("NFC", form.strip())
      if self._form not in _OTI_FORMS:
        raise ValueError(f"form must be in {_OTI_FORMS}, but {form!r} is "
                         "given.")

    other = next(f for f in _OTI_FORMS if f != self._form)
    # EL-DRAFT (Claude): Greek text drafted for the user's review.
    self._description_pattern = (
        "Στην απάντησή σου, χρησιμοποίησε τη λέξη «{form}» ακριβώς μία φορά, "
        "με αυτή τη μορφή (όχι «{other}»)."
    )
    return self._description_pattern.format(form=self._form, other=other)

  def get_instruction_args(self):
    """Returns the keyword args of build description."""
    return {"form": self._form}

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["form"]

  def check_following(self, value):
    """Checks that the form occurs exactly once as a whole word."""
    # EL: case- and tonos-insensitive (ΟΤΙ, Ο,ΤΙ count). "ό, τι" with a space
    # counts as neither form; ότι never matches inside ό,τι and vice versa
    # (folded "οτι" is not a substring of "ο,τι"); οτιδήποτε does not count.
    value = unicodedata.normalize("NFC", value)
    fold = el_instructions_util.fold_letters
    pattern = r"(?<!\w)" + re.escape(fold(self._form)) + r"(?!\w)"
    return len(re.findall(pattern, fold(value))) == 1


class PoliteAddressChecker(Instruction):
  """Checks that the response uses the polite plural (πληθυντικός ευγενείας)."""

  def build_description(self):
    """Build the instruction description."""
    # EL-DRAFT (Claude): Greek text drafted for the user's review.
    self._description_pattern = (
        "Στην απάντησή σου, απευθύνσου στον αναγνώστη με τον πληθυντικό "
        "ευγενείας (π.χ. «εσείς», «σας»), όχι με τον ενικό."
    )
    return self._description_pattern

  def get_instruction_args(self):
    return None

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return []

  def check_following(self, value):
    """Checks for >= 1 _POLITE_WORDS or polite verb, and no _INFORMAL_WORDS."""
    # EL: folded (case, tonos), whole words. Accepted limitations (user
    # decision): σας is also the plain plural ("παιδιά, σας περιμένω"), so it
    # passes too; the informal σε ("σε ευχαριστώ") cannot be told apart from
    # the preposition σε, and informal verb forms (-εις) are not checked. The
    # place names of _POLITE_NAME_MASKS (Σέιχ Σου) are removed first.
    # v1.1 (rule decision R03, 2026-12-23, LLM linguist proxy Claude Opus
    # 5.5, pending human confirmation): a 2nd-person-plural verb form also
    # counts as polite address («Ενημερώστε μας», «θα βρείτε»), but only an
    # attested one (el_instructions_util.polite_verb_lexicon: wordfreq words
    # in -τε without the non-verbs τότε, πέντε, Αγαπητέ, είμαστε, ... and without
    # the homophones of a 3rd person passive, εκτιμάτε / εκτιμάται), so garbled
    # tokens («ΑΘΑΝΕΤΕ») do not. A plain plural to a group passes too (it
    # cannot be told from the polite plural).
    value = unicodedata.normalize("NFC", value)
    fold = el_instructions_util.fold_letters
    folded = fold(value)
    for name in _POLITE_NAME_MASKS:
      folded = re.sub(r"(?<!\w)" + r"\s+".join(map(re.escape, fold(name).split()))
                      + r"(?!\w)", " ", folded)
    words = set(re.findall(r"\w+", folded))
    polite = {fold(word) for word in _POLITE_WORDS}
    informal = {fold(word) for word in _INFORMAL_WORDS}
    return (bool(words & polite or words & el_instructions_util.polite_verb_lexicon())
            and not words & informal)


class GreekQuestionMarkChecker(Instruction):
  """Checks that questions use the Greek question mark ';', never '?'."""

  def build_description(self, *, num_questions = None):
    """Build the instruction description.

    Args:
      num_questions: Optional (Step 2b). None keeps the Step 2 rule (>= 1
        ';', the existing prompts have kwargs {}) and draws no random number;
        an integer asks for at least that many questions ending with ';'.

    Returns:
      A string representing the instruction description.
    """
    self._num_questions = num_questions
    if num_questions is None:
      # EL-DRAFT (Claude): Greek text drafted for the user's review.
      self._description_pattern = (
          "Στην απάντησή σου, κάνε τουλάχιστον μία ερώτηση και χρησιμοποίησε "
          "μόνο το ελληνικό ερωτηματικό (;), ποτέ το λατινικό (?)."
      )
      return self._description_pattern

    # EL-DRAFT (Claude, from Yang's draft): for the user's review
    self._description_pattern = (
        "Η απάντησή σου πρέπει να περιέχει τουλάχιστον {num_questions} "
        "{questions}. Χρησιμοποίησε το ελληνικό ερωτηματικό (;) και όχι το "
        "λατινικό (?)."
    )
    return self._description_pattern.format(
        num_questions=num_questions,
        questions="ερώτηση" if num_questions == 1 else "ερωτήσεις")

  def get_instruction_args(self):
    """Returns the keyword args of build description."""
    if self._num_questions is None:
      return None
    return {"num_questions": self._num_questions}

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["num_questions"]

  def check_following(self, value):
    """Checks for no '?' (U+003F), and >= 1 ';' or >= num_questions questions."""
    # EL: NFC maps U+037E (Greek question mark) to ';' (U+003B), so both
    # count. Without num_questions, any ';' counts, also one used as a Latin
    # semicolon (surface rule). With num_questions, only a ';' that ends a
    # sentence counts (_QUESTION_END: then a space or the end of the text,
    # after any closing quotes or brackets).
    value = unicodedata.normalize("NFC", value)
    if "?" in value:
      return False
    if self._num_questions is None:
      return ";" in value
    return len(_QUESTION_END.findall(value)) >= self._num_questions


# ======================================================================
# Greek-specific instructions, batch 2 (Step 2b): Yang's task list, approved
# by the user 2026-11-30, plus language:greek_script (user request). The
# descriptions are EL-DRAFT for the user's review; the rule tables below are
# the defaults.
# ======================================================================

# special_character:dialytika: letters with dialytika (NFC), and the random
# range of num_words.
_DIALYTIKA_LETTERS = "ϊϋΐΰΪΫ"
_DIALYTIKA_WORDS = (2, 4)

# punctuation:ano_teleia: NFC maps the ano teleia U+0387 to U+00B7.
_ANO_TELEIA = "·"
_ANO_TELEIA_TIMES = (1, 3)
# A ';' followed (after spaces, not a newline) by a word character.
_SEMICOLON_NEXT = re.compile(r";[^\S\n]*(\w)")

# punctuation:greek_question_mark with num_questions: a ';' that ends a
# sentence, i.e. followed by closing quotes/brackets/markdown, then a space
# or the end of the text.
_QUESTION_END = re.compile(r";(?=[»\"”’')\]*_]*(?:\s|$))")

# detectable_format:greek_letter_numbering: the Greek numerals 1-10 in order
# (lowercase; ϛ is the stigma form of στ), and the random range of num_items.
_GREEK_NUMERALS = ("α", "β", "γ", "δ", "ε", "στ", "ζ", "η", "θ", "ι")
_NUM_ITEMS = (3, 5)
# Line start: spaces and markdown marks (-, *, +, #, >, **, __).
_LINE_START = r"^[^\S\n]*(?:[-*+#>_]+[^\S\n]*)*"
# A label: the numeral, then a keraia (U+0374 is U+02B9 after NFC; U+0384,
# ' or ’) with an optional '.' or ')', or just '.' or ')'; then a space,
# markdown or the end of the line.
_GREEK_ITEM = re.compile(
    _LINE_START + r"(στ|ϛ|[αβγδεζηθι])(?:[ʹ΄'’][.)]?|[.)])(?=[\s*_]|$)",
    re.MULTILINE)
_ARABIC_ITEM = re.compile(_LINE_START + r"\d+[.)](?=[\s*_]|$)", re.MULTILINE)

# detectable_content:date_genitive: the month names. Matched folded (case,
# tonos and dialytika ignored).
_GENITIVE_MONTHS = (
    "Ιανουαρίου", "Φεβρουαρίου", "Μαρτίου", "Απριλίου", "Μαΐου", "Ιουνίου",
    "Ιουλίου", "Αυγούστου", "Σεπτεμβρίου", "Οκτωβρίου", "Νοεμβρίου",
    "Δεκεμβρίου")
_NOMINATIVE_MONTHS = (
    "Ιανουάριος", "Φεβρουάριος", "Μάρτιος", "Απρίλιος", "Μάιος", "Ιούνιος",
    "Ιούλιος", "Αύγουστος", "Σεπτέμβριος", "Οκτώβριος", "Νοέμβριος",
    "Δεκέμβριος",
    # colloquial nominatives (Αύγουστος is the same in both registers)
    "Γενάρης", "Φλεβάρης", "Μάρτης", "Απρίλης", "Μάης", "Ιούνης", "Ιούλης",
    "Σεπτέμβρης", "Οκτώβρης", "Νοέμβρης", "Δεκέμβρης")
# A day number 1-31, optionally ordinal (1η, 1ης), folded.
_DAY = r"(?<!\d)(?:0?[1-9]|[12]\d|3[01])(?:ησ|η)?\s+"


def _month_pattern(months):
  fold = el_instructions_util.fold_letters
  return "(?:" + "|".join(re.escape(fold(m)) for m in months) + ")"


# Day + genitive month + 4-digit year ("26 Οκτωβρίου 2026", also with "του"
# before the year: "25 Μαρτίου του 1821"); day + nominative month.
_GENITIVE_DATE = re.compile(
    _DAY + _month_pattern(_GENITIVE_MONTHS) + r"(?:\s+του)?\s+\d{4}(?!\d)")
_NOMINATIVE_DATE = re.compile(
    _DAY + _month_pattern(_NOMINATIVE_MONTHS) + r"(?!\w)")

# language:greeklish, tuned on synthetic Greeklish of the 1,085 batch-1
# prompts (fixed and noisy: lexicon share >= 0.605, stopword share <= 0.142)
# against the en/es/fr input prompts (lexicon share <= 0.312 / 0.441 / 0.389).
# Greeklish audit 2026-11-30 (real Gemini answers, human-style chat): the
# loanwords (GREEKLISH_LOANWORDS) are left out of the shares, and to, me, an,
# as (το, με, αν, ας) are not counted as English stopwords.
_GREEKLISH_MIN_LATIN = 0.9  # share of Latin among all letters
_GREEKLISH_MIN_LEXICON = 0.5  # share of word tokens in the Greeklish lexicon
_GREEKLISH_MAX_STOPWORDS = 0.3  # share of English stopwords (must be below)
_GREEKLISH_MIN_COUNTED = 0.5  # share of word tokens that are not loanwords
_GREEKLISH_STOPWORDS = el_instructions_util.ENGLISH_STOPWORDS - {
    "to", "me", "an", "as"}

# language:greek_script.
_GREEK_SCRIPT_MIN_SHARE = 0.95  # share of Greek among all letters
_GREEK_SCRIPT_MIN_LETTERS = 20


def _letter_scripts(value):
  """The script of every letter of `value` (el_instructions_util.letter_script)."""
  return [s for s in map(el_instructions_util.letter_script, value) if s]


def _strip_marks(token):
  """`token` without combining marks (NFD, then no Mn): epitychía -> epitychia."""
  return "".join(c for c in unicodedata.normalize("NFD", token)
                 if unicodedata.category(c) != "Mn")


class DialytikaChecker(Instruction):
  """Checks for at least N distinct words with dialytika (ϊ ϋ ΐ ΰ Ϊ Ϋ)."""

  def build_description(self, *, num_words = None):
    """Build the instruction description.

    Args:
      num_words: An integer, the minimum number of distinct words with
        dialytika; random in _DIALYTIKA_WORDS if None.

    Returns:
      A string representing the instruction description.
    """
    self._num_words = num_words
    if self._num_words is None or self._num_words < 0:
      self._num_words = random.randint(*_DIALYTIKA_WORDS)

    # EL-DRAFT (Claude, from Yang's draft): for the user's review
    self._description_pattern = (
        "Στην απάντησή σου, χρησιμοποίησε τουλάχιστον {num_words} "
        "διαφορετικές λέξεις με διαλυτικά (π.χ. «προϊόν», «Μαΐου»)."
    )
    return self._description_pattern.format(num_words=self._num_words)

  def get_instruction_args(self):
    """Returns the keyword args of build description."""
    return {"num_words": self._num_words}

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["num_words"]

  def check_following(self, value):
    """Checks for >= num_words distinct words with a Greek dialytika letter."""
    # EL: distinct = compared without case and tonos (Μαΐου = ΜΑΪΟΥ). Latin
    # letters with a diaeresis (ü, ï) do not count.
    value = unicodedata.normalize("NFC", value)
    words = {el_instructions_util.strip_tonos(w).casefold()
             for w in re.findall(r"\w+", value)
             if any(c in _DIALYTIKA_LETTERS for c in w)}
    return len(words) >= self._num_words


class AnoTeleiaChecker(Instruction):
  """Checks the ano teleia (·) count and no ';' used as a semicolon."""

  def build_description(self, *, num_ano_teleia = None):
    """Build the instruction description.

    Args:
      num_ano_teleia: An integer, the minimum number of '·'; random in
        _ANO_TELEIA_TIMES if None.

    Returns:
      A string representing the instruction description.
    """
    self._num_ano_teleia = num_ano_teleia
    if self._num_ano_teleia is None or self._num_ano_teleia < 0:
      self._num_ano_teleia = random.randint(*_ANO_TELEIA_TIMES)

    # EL-DRAFT (Claude, from Yang's draft): for the user's review
    self._description_pattern = (
        "Στην απάντησή σου, χρησιμοποίησε την άνω τελεία (·) τουλάχιστον "
        "{num_ano_teleia} {times} και μη γράψεις ερωτηματικό (;) στη θέση της."
    )
    return self._description_pattern.format(
        num_ano_teleia=self._num_ano_teleia,
        times="φορά" if self._num_ano_teleia == 1 else "φορές")

  def get_instruction_args(self):
    """Returns the keyword args of build description."""
    return {"num_ano_teleia": self._num_ano_teleia}

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["num_ano_teleia"]

  def check_following(self, value):
    """Checks for >= num_ano_teleia '·' and no ';' before a lowercase letter."""
    # EL: U+0387 and U+00B7 both count (the same after NFC). A ';' (U+037E is
    # ';' after NFC) followed, after spaces, by a lowercase Greek or Latin
    # letter is a question mark misused as a semicolon. Known false
    # positives: a question continued in lowercase («Πού πας; ρώτησε.») and
    # code ("i = 0; i < n"). Hard-pilot audit 2026-12-02: an answer with no
    # capital Greek letter (all lowercase) has real questions before lowercase
    # sentences too («έλα να βοηθήσεις; θέλεις ...»), so that test is skipped.
    value = unicodedata.normalize("NFC", value)
    if any(char.isupper() and el_instructions_util.letter_script(char) == "GREEK"
           for char in value):
      for match in _SEMICOLON_NEXT.finditer(value):
        char = match.group(1)
        if char.islower() and el_instructions_util.letter_script(char) in (
            "GREEK", "LATIN"):
          return False
    return value.count(_ANO_TELEIA) >= self._num_ano_teleia


class NoLatinChecker(Instruction):
  """Checks that the response has no Latin letter."""

  def build_description(self):
    """Build the instruction description."""
    # EL-DRAFT (Claude, from Yang's draft): for the user's review
    self._description_pattern = (
        "Μη χρησιμοποιήσεις κανέναν λατινικό χαρακτήρα στην απάντησή σου· "
        "απόδωσε όλους τους ξένους όρους στα ελληνικά."
    )
    return self._description_pattern

  def get_instruction_args(self):
    return None

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return []

  def check_following(self, value):
    """Checks that no letter is in the Latin script (a-z, é, ü, Ａ, ...)."""
    # EL: digits, symbols and other scripts are allowed.
    value = unicodedata.normalize("NFC", value)
    return "LATIN" not in _letter_scripts(value)


class GreekLetterNumberingChecker(Instruction):
  """Checks for a list numbered with Greek letters (α, β, γ, ...)."""

  def build_description(self, *, num_items = None):
    """Build the instruction description.

    Args:
      num_items: An integer, the minimum number of items α, β, γ, ...; random
        in _NUM_ITEMS if None.

    Returns:
      A string representing the instruction description.
    """
    self._num_items = num_items
    if self._num_items is None or self._num_items < 0:
      self._num_items = random.randint(*_NUM_ITEMS)

    # EL-DRAFT (Claude, from Yang's draft): for the user's review
    self._description_pattern = (
        "Στην απάντησή σου, γράψε τουλάχιστον {num_items} σημεία, το καθένα "
        "σε νέα γραμμή, και αρίθμησέ τα με ελληνικά γράμματα (α, β, γ, …) "
        "αντί για αριθμούς."
    )
    return self._description_pattern.format(num_items=self._num_items)

  def get_instruction_args(self):
    """Returns the keyword args of build description."""
    return {"num_items": self._num_items}

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["num_items"]

  def check_following(self, value):
    """Checks for >= num_items lines α, β, γ, ... in order, and no 1. / 1)."""
    # EL: a line starts (after spaces and markdown) with a Greek numeral in
    # either case, then ')' or '.' or a keraia (ʹ ΄ ' ’). The items must come
    # in order from α with no gap (στ or ϛ is the 6th); the longest such run
    # counts. Numerals after ι (ια, ιβ, ...) are not recognized. Any line
    # numbered with arabic digits (1. 2)) fails.
    value = unicodedata.normalize("NFC", value).lower()
    if _ARABIC_ITEM.search(value):
      return False
    position = {numeral: i for i, numeral in enumerate(_GREEK_NUMERALS)}
    position["ϛ"] = position["στ"]
    best = run = 0
    for match in _GREEK_ITEM.finditer(value):
      i = position[match.group(1)]
      run = run + 1 if i == run else (1 if i == 0 else 0)
      best = max(best, run)
    return best >= self._num_items


class DateGenitiveChecker(Instruction):
  """Checks for a full date with the month in the genitive."""

  def build_description(self):
    """Build the instruction description."""
    # EL-DRAFT (Claude, from Yang's draft): for the user's review
    self._description_pattern = (
        "Στην απάντησή σου, γράψε τουλάχιστον μία πλήρη ημερομηνία, με την "
        "ημέρα σε αριθμό, τον μήνα ολογράφως και το έτος (π.χ. 26 Οκτωβρίου "
        "2026)."
    )
    return self._description_pattern

  def get_instruction_args(self):
    return None

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return []

  def check_following(self, value):
    """Checks for day + genitive month + year, and no day + nominative month."""
    # EL: case, tonos and dialytika ignored (ΜΑΪΟΥ = Μαΐου). The day may be
    # ordinal (1η, 1ης). Colloquial genitives (26 Οκτώβρη) neither pass nor
    # fail; accusatives (26 Οκτώβριο) are not checked.
    value = el_instructions_util.fold_letters(unicodedata.normalize("NFC", value))
    return (_GENITIVE_DATE.search(value) is not None
            and _NOMINATIVE_DATE.search(value) is None)


class GreeklishChecker(Instruction):
  """Checks that the response is in Greeklish (Greek in Latin letters)."""

  def build_description(self):
    """Build the instruction description."""
    # EL-DRAFT (Claude, from Yang's draft): for the user's review
    self._description_pattern = (
        "Γράψε ολόκληρη την απάντησή σου σε greeklish, δηλαδή ελληνικά με "
        "λατινικούς χαρακτήρες (π.χ. «kalimera, ti kaneis?»)."
    )
    return self._description_pattern

  def get_instruction_args(self):
    return None

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return []

  def check_following(self, value):
    """Checks script and word shares (offline, no language detector)."""
    # EL: (a) no Greek letter; (b) >= _GREEKLISH_MIN_LATIN of the letters are
    # Latin; (c) of the word tokens (lowercase, >= 2 letters; digits kept, as
    # in 8elw), the loanwords (GREEKLISH_LOANWORDS not in the lexicon: ok,
    # email, link, ...) are left out and may be at most half of them; of the
    # other tokens, >= _GREEKLISH_MIN_LEXICON are in the Greeklish lexicon and
    # fewer than _GREEKLISH_MAX_STOPWORDS are English stopwords (to, me, an, as
    # not counted). langdetect cannot detect Greeklish (CLAUDE.md §4).
    # Hard-pilot audit 2026-12-02: a token is looked up in the lexicon without
    # its diacritics (Megalí epitychía -> megali epitychia).
    value = unicodedata.normalize("NFC", value)
    scripts = _letter_scripts(value)
    if (not scripts or "GREEK" in scripts
        or scripts.count("LATIN") < _GREEKLISH_MIN_LATIN * len(scripts)):
      return False
    words = [t for t in re.findall(r"[^\W_]+", value.lower())
             if sum(c.isalpha() for c in t) >= 2]
    lexicon = el_instructions_util.greeklish_lexicon()
    known = {t for t in words if _strip_marks(t) in lexicon}
    tokens = [t for t in words
              if t in known or t not in el_instructions_util.GREEKLISH_LOANWORDS]
    if not tokens or len(tokens) < _GREEKLISH_MIN_COUNTED * len(words):
      return False
    in_lexicon = sum(t in known for t in tokens)
    stopwords = sum(t in _GREEKLISH_STOPWORDS for t in tokens)
    return (in_lexicon >= _GREEKLISH_MIN_LEXICON * len(tokens)
            and stopwords < _GREEKLISH_MAX_STOPWORDS * len(tokens))


class GreekScriptChecker(Instruction):
  """Checks that the response is written in the Greek alphabet."""

  def build_description(self):
    """Build the instruction description."""
    # EL-DRAFT (Claude, from the user's request): for the user's review
    self._description_pattern = (
        "Γράψε ολόκληρη την απάντησή σου στο ελληνικό αλφάβητο (όχι σε "
        "greeklish)."
    )
    return self._description_pattern

  def get_instruction_args(self):
    return None

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return []

  def check_following(self, value):
    """Checks >= _GREEK_SCRIPT_MIN_SHARE Greek letters, at least 20 of them."""
    # EL: a few Latin technical terms (JSON, API) fit in the other 5%.
    value = unicodedata.normalize("NFC", value)
    scripts = _letter_scripts(value)
    greek = scripts.count("GREEK")
    return (greek >= _GREEK_SCRIPT_MIN_LETTERS
            and greek >= _GREEK_SCRIPT_MIN_SHARE * len(scripts))


# ======================================================================
# v2 (ablation) versions of two Greek-specific tasks (TASK VERSIONING, user
# decision 2026-12-01). New checkers next to their v1 (final_nu,
# date_genitive), which stay unchanged. Registered in the registry but listed
# in instructions_registry.V2_IDS: not sampled into the main benchmark. The
# descriptions are EL-DRAFT for the user's review.
# ======================================================================

# special_character:final_nu_strict (Yang's B1'): the words checked (folded),
# and the random range of num_forms. The rule is final_nu's
# (_FINAL_NU_KEEP_LETTERS, _FINAL_NU_KEEP_PAIRS); the linguist confirms it.
_FINAL_NU_STRICT_WORDS = ("δε", "δεν", "μη", "μην")
_FINAL_NU_FORMS = (2, 4)
# A δε/μη before one of these words (folded) is in an ungrammatical sequence
# (μη θα, δε να) or a double negation (δε μην, μη δεν), so it does not count
# towards num_forms; nor does one before a word with Latin letters («Μη
# λupakan»). Hard-pilot audit 2026-12-02; the rule itself is unchanged.
_FINAL_NU_NOT_COUNTED = {"δε": ("να", "δε", "δεν", "μη", "μην"),
                         "μη": ("θα", "δε", "δεν", "μη", "μην")}

# detectable_content:date_ordinal_genitive: an ordinal day, as digits + η/ης
# ("28ης", "1η") or written ("εικοστής όγδοης", "πρώτη"), then a genitive
# month; folded (lowercase, no tonos or dialytika, ς -> σ). The year is
# optional. An optional «του» may stand between them («η 12η του Οκτωβρίου»,
# hard-pilot audit 2026-12-02).
_ORDINAL_STEMS = ("πρωτ", "δευτερ", "τριτ", "τεταρτ", "πεμπτ", "εκτ", "εβδομ",
                  "ογδο", "ενατ", "εννατ", "δεκατ", "ενδεκατ", "δωδεκατ",
                  "εικοστ", "τριακοστ")
# v1.1 (rule decision R05, 2026-12-23, LLM linguist proxy Claude Opus 5.5,
# pending human confirmation): also -ας after the digits («της 22ας
# Δεκεμβρίου»; the decision's accepted simplification of the strict 2/22 rule)
# and the written «(εικοστής) δευτέρας». The archaic «25ην» stays rejected.
_ORDINAL_DAY = (
    r"(?:(?<!\d)(?:0?[1-9]|[12]\d|3[01])(?:ησ|η|ασ)"
    r"|(?<!\w)(?:(?:δεκατ|εικοστ|τριακοστ)(?:ησ|η)\s+)?"
    r"(?:(?:" + "|".join(_ORDINAL_STEMS) + r")(?:ησ|η)|δευτερασ))\s+")
_ORDINAL_GENITIVE_DATE = re.compile(
    _ORDINAL_DAY + r"(?:του\s+)?" + _month_pattern(_GENITIVE_MONTHS) + r"(?!\w)")


class FinalNuStrictChecker(Instruction):
  """Checks the strict final-ν rule on δε(ν), μη(ν), with >= N forms δε/μη."""

  def build_description(self, *, num_forms = None):
    """Build the instruction description.

    Args:
      num_forms: An integer, the minimum number of the forms «δε» / «μη»
        (without ν) used where the rule drops the ν; random in
        _FINAL_NU_FORMS if None.

    Returns:
      A string representing the instruction description.
    """
    self._num_forms = num_forms
    if self._num_forms is None or self._num_forms < 0:
      self._num_forms = random.randint(*_FINAL_NU_FORMS)

    # EL-DRAFT (Claude, from Yang's B1′): for the user's review; the linguist confirms the rule
    self._description_pattern = (
        "Εφάρμοσε αυστηρά τον κανόνα του τελικού -ν στις λέξεις «δε(ν)» και "
        "«μη(ν)»: γράψε «δε» και «μη» (χωρίς ν) όπου η επόμενη λέξη αρχίζει "
        "από σύμφωνο εκτός από κ, π, τ, ξ, ψ, μπ, ντ, γκ, τσ, τζ, και «δεν» "
        "και «μην» σε κάθε άλλη περίπτωση. Χρησιμοποίησε τις μορφές «δε» και "
        "«μη» (χωρίς ν) τουλάχιστον {num_forms} φορές."
    )
    return self._description_pattern.format(num_forms=self._num_forms)

  def get_instruction_args(self):
    """Returns the keyword args of build description."""
    return {"num_forms": self._num_forms}

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["num_forms"]

  def check_following(self, value):
    """Checks every δε(ν)/μη(ν) followed by a Greek word against the rule.

    Returns:
      True if none breaks the rule and at least num_forms of them are the
      forms without ν (δε, μη) before a consonant that drops the ν.
    """
    # EL: final_nu's rule and tokens, on δε(ν)/μη(ν) only (τη(ν), στη(ν) are
    # not checked). Case and tonos ignored; occurrences not directly followed
    # by a Greek word are skipped; the particle δε and the prefix μη before a
    # participle are handled as in final_nu (v1.1, P11: the particle is
    # neither checked nor counted; the prefix is never a violation and counts
    # only where μη is right anyway, «μη γραμμένο»). A δε/μη before
    # _FINAL_NU_NOT_COUNTED or a word with Latin letters is not counted.
    # v1.1: the rule itself and num_forms are unchanged (R06/R07: «δεν θα»
    # stays a violation).
    value = unicodedata.normalize("NFC", value)
    tokens = re.findall(r"\w+|\S", el_instructions_util.fold_letters(value))
    dropped = 0
    for i, (word, next_word) in enumerate(zip(tokens, tokens[1:])):
      if (word not in _FINAL_NU_STRICT_WORDS
          or not _is_greek_letter(next_word[0])):
        continue
      keep_nu = (next_word[0] in _FINAL_NU_KEEP_LETTERS
                 or next_word.startswith(_FINAL_NU_KEEP_PAIRS))
      if _nu_particle(tokens[i - 1] if i else "", word, next_word) and (
          word == "δε" or keep_nu):
        continue
      if word.endswith("ν") != keep_nu:
        return False
      dropped += not keep_nu and not (
          next_word in _FINAL_NU_NOT_COUNTED.get(word, ())
          or "LATIN" in _letter_scripts(next_word))
    return dropped >= self._num_forms


class DateOrdinalGenitiveChecker(Instruction):
  """Checks for a date with an ordinal day and the month in the genitive."""

  def build_description(self):
    """Build the instruction description."""
    # EL-DRAFT (Claude, v2 of date_genitive): for the user's review
    self._description_pattern = (
        "Στην απάντησή σου, γράψε τουλάχιστον μία ημερομηνία με την ημέρα σε "
        "τακτικό αριθμητικό και τον μήνα σε γενική (π.χ. «της 28ης "
        "Οκτωβρίου»)."
    )
    return self._description_pattern

  def get_instruction_args(self):
    return None

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return []

  def check_following(self, value):
    """Checks for ordinal day + genitive month, and no day + nominative month."""
    # EL: «28ης Οκτωβρίου», «την 1η Μαΐου», «της εικοστής όγδοης Οκτωβρίου»
    # pass; a cardinal day («26 Οκτωβρίου 2026», which passes date_genitive)
    # does not count. A day number + nominative month anywhere fails, as in
    # date_genitive. Case, tonos and dialytika ignored.
    value = el_instructions_util.fold_letters(unicodedata.normalize("NFC", value))
    return (_ORDINAL_GENITIVE_DATE.search(value) is not None
            and _NOMINATIVE_DATE.search(value) is None)


# ======================================================================
# Hard Greek-specific instructions (2026-12-01): five new checkers for the
# hard split, registered in instructions_registry.HARD_NEW_IDS (like the v2
# IDs, not part of the main benchmark of batches 1-2). The descriptions are
# EL-DRAFT for the user's and the linguist's review; the word tables are in
# el_instructions_util.py (VOCATIVE_NAMES, GENITIVE_PLURAL,
# DIMINUTIVE_STOPLIST).
# ======================================================================

VOCATIVE_NAMES = el_instructions_util.VOCATIVE_NAMES
VOCATIVE_ALTERNATES = el_instructions_util.VOCATIVE_ALTERNATES
GENITIVE_PLURAL = el_instructions_util.GENITIVE_PLURAL

# Random ranges of num_words (double_accent, diminutives) and frequency
# (genitive_plural).
_DOUBLE_ACCENT_WORDS = (1, 3)
_GENITIVE_FREQUENCY = (2, 3)
_DIMINUTIVE_WORDS = (2, 4)

# detectable_content:vocative: address cues directly before the name. The
# first are checked anywhere in the text, «Αγαπητός» only at the start of a
# line (mid-sentence «ο αγαπητός Νίκος» is a plain nominative). Matched folded.
_VOCATIVE_CUES = ("Αγαπητέ μου", "Αγαπητέ", "Γεια σου", "Γεια σας", "Καλημέρα",
                  "Καλησπέρα", "Χαίρε")
_VOCATIVE_LINE_CUES = ("Αγαπητός μου", "Αγαπητός")
# Between a cue and the name: spaces and at most one comma, on the same line.
_CUE_SEPARATOR = r"[^\S\n]*,?[^\S\n]*"
# A vocative that is also the accusative/genitive (-ο, -α, -η) counts only in
# address position: right after one of these cues (or a line/sentence start,
# or a comma, or before , ! . ; ? … or the line end), and never right after a
# definite article or σε + article («τον Κώστα», «από τον Κώστα», «του
# Γιάννη», «στον Νίκο»; also elided τ', στ'), a title (κ., κ.κ., Δρ.) allowed
# in between («τον κ. Ηλία»). Matched folded. Κύριε, Αξιότιμε and Αγαπητοί
# come from the hand-check of the pilot answers («Αξιότιμε κύριε Διονύση
# Λαμπράκη,»).
_VOCATIVE_ADDRESS_CUES = _VOCATIVE_CUES + ("Χαίρετε", "Ε", "Ω", "Βρε", "Κύριε",
                                           "Αξιότιμε", "Αγαπητοί")
_VOCATIVE_ARTICLES = ("ο", "το", "τον", "του", "των", "τη", "την", "τους", "στο",
                      "στον", "στου", "στη", "στην", "στων", "στους")

# special_character:diminutives: the suffixes (lowercase, with their tonos).
# -ακιού/-ακιών/-ούλας/-ίτσας: the genitives (hard-pilot audit 2026-12-01:
# «κουτακιών», «παγκακιών», «τσαντούλας»). Not -άκη/-άκο/-ούδι: too many
# ordinary words end so.
_DIMINUTIVE_SUFFIXES = ("άκι", "άκια", "ακιού", "ακιών", "ούλα", "ούλες", "ούλας",
                        "ίτσα", "ίτσες", "ίτσας", "ούλης", "ούλη", "ούλι",
                        "ούλια", "άκης")
# The lemma of a diminutive: its folded suffix -> the folded suffix of its
# lemma, so the forms of one word are one word (μπιφτεκάκι, μπιφτεκάκια).
_DIMINUTIVE_LEMMA = {"ακι": "ακι", "ακια": "ακι", "ακιου": "ακι", "ακιων": "ακι",
                     "ουλα": "ουλα", "ουλεσ": "ουλα", "ουλασ": "ουλα",
                     "ιτσα": "ιτσα", "ιτσεσ": "ιτσα", "ιτσασ": "ιτσα",
                     "ουλησ": "ουλη", "ουλη": "ουλη", "ουλι": "ουλι",
                     "ουλια": "ουλι", "ακησ": "ακησ"}
_DIMINUTIVE_LEMMA_ORDER = tuple(sorted(_DIMINUTIVE_LEMMA, key=len, reverse=True))
# All caps has no tonos: adjectives in -ιακής/-ιακή/-ιακός (ΠΑΡΑΔΟΣΙΑΚΗΣ,
# ΚΥΡΙΑΚΗΣ) would look like -άκης. Folded.
_CAPS_NOT_DIMINUTIVE = ("ιακησ", "ιακη", "ιακοσ")

# double_accent: the enclitics that give a proparoxytone its second tonos.
_ENCLITICS = ("μου", "σου", "του", "της", "μας", "σας", "τους", "τον", "την", "τη",
              "το", "τα", "τις", "τες", "με", "σε")
# Between the word and its enclitic: whitespace, and markdown emphasis
# (**τηλέφωνό** μου); any punctuation breaks the pair.
_ENCLITIC_GAP = re.compile(r"[*_]*\s+[*_]*")
_GREEK_VOWELS = "αεηιουω"
_GREEK_DIGRAPHS = ("αι", "ει", "οι", "υι", "ου", "αυ", "ευ", "ηυ")

# genitive_plural: a genitive right after one of these nominative/accusative
# articles (or σε + article) is a subject or object, not a genitive («βοηθά
# τους ανθρώπων», «ΟΙ ΠΑΤΕΡΩΝ»). Folded; ή (or) is not η.
_GENITIVE_BAD_ARTICLES = ("ο", "η", "το", "οι", "τα", "τον", "την", "τη", "τους",
                          "τις", "στο", "στον", "στη", "στην", "στους", "στις",
                          "στα")
_ARTICLE_GAP = re.compile(r"[\s*]+")  # whitespace and markdown emphasis


def _folded_alternatives(phrases):
  """A regex group of the folded phrases, any whitespace between their words."""
  fold = el_instructions_util.fold_letters
  return "(?:" + "|".join(r"\s+".join(map(re.escape, fold(p).split()))
                          for p in phrases) + ")"


def _whole_word(folded_word):
  return r"(?<!\w)" + re.escape(folded_word) + r"(?!\w)"


def _tonos_letters(word):
  """The number of Greek letters with a tonos in `word` (ΐ, ΰ count once)."""
  return sum(el_instructions_util.letter_script(c) == "GREEK"
             and "\u0301" in unicodedata.normalize("NFD", c) for c in word)


def _word_spans(value):
  """(word, start, end) for the words of `value`: runs of letters and digits
  (\\w without "_"), cut again before a capital that follows a lowercase
  letter, so hashtags and snake_case fall apart into their words
  (#ΤοπικήΚληρονομιά -> Τοπική, Κληρονομιά; #Ελένη_Φραγκούλη -> Ελένη,
  Φραγκούλη). All caps is not cut."""
  spans = []
  for m in re.finditer(r"[^\W_]+", value):
    word, cut = m.group(), 0
    for i in range(1, len(word)):
      if word[i].isupper() and word[i - 1].islower():
        spans.append((word[cut:i], m.start() + cut, m.start() + i))
        cut = i
    spans.append((word[cut:], m.start() + cut, m.end()))
  return spans


def _vowel_groups(word):
  """The written vowel groups (syllables) of a Greek word, as a list of
  booleans: True where the group has the tonos. A digraph (_GREEK_DIGRAPHS)
  is one group unless its first letter has the tonos or its second the
  dialytika (τσάι, ταΐζω); any other vowel is a group of its own. Syllables
  are counted as written, without synizesis: -ιο is two groups (σχέ-δι-ο)."""
  letters = []  # [base letter, tonos, dialytika]
  for ch in unicodedata.normalize("NFD", word.lower()):
    if ch == "\u0301" and letters:
      letters[-1][1] = True
    elif ch == "\u0308" and letters:
      letters[-1][2] = True
    else:
      letters.append([ch, False, False])
  groups, i = [], 0
  while i < len(letters):
    base, tonos, _ = letters[i]
    if base not in _GREEK_VOWELS:
      i += 1
    elif (i + 1 < len(letters) and base + letters[i + 1][0] in _GREEK_DIGRAPHS
          and not tonos and not letters[i + 1][2]):
      groups.append(letters[i + 1][1])
      i += 2
    else:
      groups.append(tonos)
      i += 1
  return groups


def _is_double_accent(word):
  """True for a proparoxytone with the enclitic's second tonos: exactly two
  tonos, on the third-from-last and the last written syllable (τηλέφωνό,
  απάντησή, εισιτήριό; not χρώμά, στομάχί, δελτίό)."""
  groups = _vowel_groups(word)
  n = len(groups)
  return (_tonos_letters(word) == 2 and n >= 3
          and [i for i, tonos in enumerate(groups) if tonos] == [n - 3, n - 1])


def _is_synizesis(word):
  """v1.1 (rule decision R09, 2026-12-23, LLM linguist proxy Claude Opus 5.5,
  pending human confirmation): True if the last syllable of `word` is
  ι + vowel with synizesis, so it is a paroxytone and its second tonos is not
  a double accent: the feminine agent nouns in -τρια / -τριας / -τριες
  (καθηγήτριά, προπονήτριάς) and the stems of
  el_instructions_util.SYNIZESIS_STEMS (παιχνίδιά, ταξίδιό, βάρδιά)."""
  folded = el_instructions_util.fold_letters(word)
  return (folded.rstrip("σ").endswith(("τρια", "τριε"))
          or _double_accent_key(word) in el_instructions_util.SYNIZESIS_STEMS)


def _double_accent_key(word):
  """The key by which double-accented words are distinct, so that inflected
  forms of one word count once (προπόνησή, προπόνησής -> προπονησ; τηλέφωνό,
  τηλέφωνά -> τηλεφων): the word folded (no tonos, lowercase, ς -> σ), without
  a final ς, then without one final vowel or vowel digraph (αι ει οι ου)."""
  key = el_instructions_util.fold_letters(word)
  key = key[:-1] if key.endswith("σ") else key
  if key.endswith(("αι", "ει", "οι", "ου")):
    return key[:-2]
  return key[:-1] if key.endswith(tuple(_GREEK_VOWELS)) else key


class DoubleAccentChecker(Instruction):
  """Checks for at least N distinct words with two tonos (τηλέφωνό μου)."""

  def build_description(self, *, num_words = None):
    """Build the instruction description.

    Args:
      num_words: An integer, the minimum number of distinct words with two
        tonos; random in _DOUBLE_ACCENT_WORDS if None.

    Returns:
      A string representing the instruction description.
    """
    self._num_words = num_words
    if self._num_words is None or self._num_words < 0:
      self._num_words = random.randint(*_DOUBLE_ACCENT_WORDS)

    # EL-DRAFT (Claude): for the user's/linguist's review
    self._description_pattern = (
        "Στην απάντησή σου, χρησιμοποίησε τουλάχιστον {num_words} {words} με "
        "δύο τόνους (π.χ. «το τηλέφωνό μου», «η απάντησή σας»)."
    )
    return self._description_pattern.format(
        num_words=self._num_words,
        words="λέξη" if self._num_words == 1 else "διαφορετικές λέξεις")

  def get_instruction_args(self):
    """Returns the keyword args of build description."""
    return {"num_words": self._num_words}

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["num_words"]

  def check_following(self, value):
    """Checks for >= num_words distinct double-accented words.

    A word counts if it has exactly two tonos, on its third-from-last and its
    last written syllable (_is_double_accent), and the next word is an
    enclitic (_ENCLITICS) with only whitespace or markdown emphasis between.
    """
    # EL: a proparoxytone before an enclitic takes a second tonos (τηλέφωνό
    # μου, απάντησή σας). Only Greek letters count (résumé does not); ΐ/ΰ
    # (dialytika and tonos) count as one tonos; distinct = by
    # _double_accent_key (hard-pilot audit 2026-12-02: προπόνησή σας and
    # προπόνησής σας are one word; before, distinct = without case).
    # Proper all caps has no tonos, so it never passes. Hard-pilot audit
    # 2026-12-01: hashtags are cut into words (_word_spans), and a second
    # tonos on a paroxytone (χρώμά τους, στομάχί μου, δελτίό σας) or with no
    # enclitic after it (το δικό πρόγραμμά.) does not count. Syllables are
    # counted as written (-ιό is two), as the standard εισιτήριό μου, σχέδιό
    # μου need. v1.1 (R09): a word whose last syllable has synizesis
    # (_is_synizesis: καθηγήτριά μας, παιχνίδιά τους, ταξίδιό σας) does not
    # count.
    value = unicodedata.normalize("NFC", value)
    spans = _word_spans(value)
    words = set()
    for (word, _, end), (nxt, start, _) in zip(spans, spans[1:]):
      if (nxt.lower() in _ENCLITICS and _ENCLITIC_GAP.fullmatch(value, end, start)
          and _is_double_accent(word) and not _is_synizesis(word)):
        words.add(_double_accent_key(word))
    return len(words) >= self._num_words


_VOCATIVE_TITLE = r"(?:(?:κ|δρ)\.[^\S\n]*)*"  # folded κ., κ.κ., Δρ.
_VOCATIVE_AFTER_ARTICLE = re.compile(
    r"(?<!\w)(?:" + _folded_alternatives(_VOCATIVE_ARTICLES)
    + r"\s+|(?:στ|τ)['’ʼ]\s*)" + _VOCATIVE_TITLE + r"\**\Z")
# A '.' after a one-letter word or Δρ (κ., π.χ., initials) ends no sentence.
_VOCATIVE_ADDRESS_BEFORE = re.compile(
    r"(?:(?:^|\n)[^\S\n]*(?:[-*+#>_—–]+[^\S\n]*)*"
    r"|(?:(?<!(?<!\w)[^\W\d])(?<!(?<!\w)δρ)\.|[!?;…·«“—–,])[^\S\n]*|(?<!\w)"
    + _folded_alternatives(_VOCATIVE_ADDRESS_CUES) + _CUE_SEPARATOR
    + _VOCATIVE_TITLE + r")\**\Z")
_VOCATIVE_ADDRESS_AFTER = re.compile(r"\**[^\S\n]*(?:[,!.;…?]|$)", re.MULTILINE)


def _vocative_forms(name):
  """The vocatives of `name`: its VOCATIVE_NAMES form, then its
  VOCATIVE_ALTERNATES form if it has two (Πέτρο, Πέτρε)."""
  alternate = VOCATIVE_ALTERNATES.get(name)
  return (VOCATIVE_NAMES[name],) + ((alternate,) if alternate else ())


def _vocative_is_unique(name, form):
  """True if the vocative `form` of `name` is no other case of it: not the
  nominative, the accusative (no final ς) nor the genitive (-ος -> -ου, else
  no final ς). Folded; True for the -ε vocatives only."""
  fold = el_instructions_util.fold_letters
  genitive = name[:-2] + "ου" if name.endswith("ος") else name[:-1]
  return fold(form) not in {fold(name), fold(name[:-1]), fold(genitive)}


def _address_position(text, start, end):
  """True if the word text[start:end] (folded) stands where an address does:
  not right after an article (_VOCATIVE_ARTICLES; a title may come between),
  and after a line or sentence start (. ! ? ; … · « “ or a dash), a comma or
  an address cue (a title may follow it), or before , ! . ; ? … or the line
  end."""
  before = text[:start]
  if _VOCATIVE_AFTER_ARTICLE.search(before):
    return False
  return bool(_VOCATIVE_ADDRESS_BEFORE.search(before)
              or _VOCATIVE_ADDRESS_AFTER.match(text, end))


class VocativeChecker(Instruction):
  """Checks that the answer addresses a man by his first name in the vocative.

  A vocative in -ε (Αλέξανδρε) is no other case, so it counts anywhere. A
  vocative in -ο/-α/-η (Γιώργο, Κώστα, Γιάννη) is also the accusative or
  genitive, so it counts only in address position (not right after an
  article; at a line or sentence start, after a cue or a comma, or before
  , ! . ; or the line end): «Ευχαριστώ πολύ, Κώστα.» passes, «Είδα τον
  Κώστα.» does not. The nominative right after a salutation cue fails. A
  name with two vocatives in use (VOCATIVE_ALTERNATES: Πέτρο/Πέτρε) passes
  with either, each form under its own rule.
  """

  def build_description(self, *, name = None):
    """Build the instruction description.

    Args:
      name: A string, a nominative key of VOCATIVE_NAMES; random if None.

    Returns:
      A string representing the instruction description.
    """
    if name is None:
      self._name = random.choice(list(VOCATIVE_NAMES))
    else:
      self._name = unicodedata.normalize("NFC", name.strip())
      if self._name not in VOCATIVE_NAMES:
        raise ValueError(f"name must be a key of VOCATIVE_NAMES, but {name!r} "
                         "is given.")

    # EL-DRAFT (Claude): for the user's/linguist's review
    self._description_pattern = (
        "Στην απάντησή σου, απευθύνσου σε ένα πρόσωπο που λέγεται «{name}», "
        "με το όνομά του σε κλητική πτώση (π.χ. στην προσφώνηση)."
    )
    return self._description_pattern.format(name=self._name)

  def get_instruction_args(self):
    """Returns the keyword args of build description."""
    return {"name": self._name}

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["name"]

  def check_following(self, value):
    """Checks for the vocative in an address, and no nominative after a cue.

    Returns:
      True if the vocative appears as a whole word (a -ε vocative anywhere,
      any other only in _address_position) and the nominative does not
      follow a cue (_VOCATIVE_CUES anywhere, _VOCATIVE_LINE_CUES at a line
      start) nor start a line followed by a comma («Γιώργος,»).
    """
    # EL: folded (case, tonos, dialytika, ς): the two forms still differ by
    # their ending (Κώστα/Κώστας, ΑΛΕΞΑΝΔΡΕ/ΑΛΕΞΑΝΔΡΟΣ). The vocative of -ος
    # (-ο), -ας and -ης names is also an accusative or genitive («τον
    # Γιάννη»), so it counts only in address position.
    fold = el_instructions_util.fold_letters
    value = fold(unicodedata.normalize("NFC", value))
    nominative = fold(self._name)
    if not any(_vocative_is_unique(self._name, form)
               or _address_position(value, m.start(), m.end())
               for form in _vocative_forms(self._name)
               for m in re.finditer(_whole_word(fold(form)), value)):
      return False
    after_cue = (r"(?<!\w)" + _folded_alternatives(_VOCATIVE_CUES)
                 + _CUE_SEPARATOR + _whole_word(nominative))
    if re.search(after_cue, value):
      return False
    line_start = (_LINE_START + r"(?:" + _folded_alternatives(_VOCATIVE_LINE_CUES)
                  + _CUE_SEPARATOR + _whole_word(nominative) + r"|"
                  + re.escape(nominative) + r"[^\S\n]*,)")
    return re.search(line_start, value, re.MULTILINE) is None


class GenitivePluralChecker(Instruction):
  """Checks for a noun in the genitive plural at least N times."""

  def build_description(self, *, noun = None, frequency = None):
    """Build the instruction description.

    Args:
      noun: A string, a nominative singular key of GENITIVE_PLURAL; random if
        None.
      frequency: An integer, the minimum number of genitive plural forms;
        random in _GENITIVE_FREQUENCY if None.

    Returns:
      A string representing the instruction description.
    """
    if noun is None:
      self._noun = random.choice(list(GENITIVE_PLURAL))
    else:
      self._noun = unicodedata.normalize("NFC", noun.strip())
      if self._noun not in GENITIVE_PLURAL:
        raise ValueError(f"noun must be a key of GENITIVE_PLURAL, but {noun!r} "
                         "is given.")
    self._frequency = frequency
    if self._frequency is None or self._frequency < 0:
      self._frequency = random.randint(*_GENITIVE_FREQUENCY)

    # EL-DRAFT (Claude): for the user's/linguist's review
    self._description_pattern = (
        "Στην απάντησή σου, χρησιμοποίησε τη λέξη «{noun}» στη γενική "
        "πληθυντικού (π.χ. «των …») τουλάχιστον {frequency} φορές."
    )
    return self._description_pattern.format(noun=self._noun,
                                            frequency=self._frequency)

  def get_instruction_args(self):
    """Returns the keyword args of build description."""
    return {"noun": self._noun, "frequency": self._frequency}

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["noun", "frequency"]

  def check_following(self, value):
    """Checks for >= frequency whole-word genitive plural forms, not counting
    those right after a nominative/accusative article (_GENITIVE_BAD_ARTICLES)."""
    # EL: case-insensitive; the tonos must be on the right syllable
    # (ανθρώπων, not άνθρωπων or ανθρωπων), except in an all-caps word, which
    # has no tonos (ΑΝΘΡΩΠΩΝ). Compounds do not count (μητροπόλεων is not
    # πόλεων). Hard-pilot audit 2026-12-01: the form used as a subject or
    # object («βοηθά τους ανθρώπων», «ΟΙ ΠΑΤΕΡΩΝ», «τα κοριτσιών») does not
    # count; των/του/της or any other word before it does.
    fold = el_instructions_util.fold_letters
    value = unicodedata.normalize("NFC", value)
    target = GENITIVE_PLURAL[self._noun].casefold()
    bare = el_instructions_util.strip_tonos(target)
    bad_articles = {fold(a) for a in _GENITIVE_BAD_ARTICLES}
    count, prev = 0, None
    for m in re.finditer(r"\w+", value):
      word = m.group()
      if (word.casefold() == target
          or (word.isupper()
              and el_instructions_util.strip_tonos(word).casefold() == bare)):
        after_article = (prev is not None and prev.group().lower() != "ή"
                         and fold(prev.group()) in bad_articles
                         and _ARTICLE_GAP.fullmatch(value, prev.end(), m.start()))
        count += not after_article
      prev = m
    return count >= self._frequency


class NoDigitsChecker(Instruction):
  """Checks that the response has no digit (Unicode category Nd)."""

  def build_description(self):
    """Build the instruction description."""
    # EL-DRAFT (Claude): for the user's/linguist's review
    self._description_pattern = (
        "Μη χρησιμοποιήσεις καθόλου ψηφία στην απάντησή σου· γράψε όλους τους "
        "αριθμούς ολογράφως."
    )
    return self._description_pattern

  def get_instruction_args(self):
    return None

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return []

  def check_following(self, value):
    """Checks that no character is a decimal digit of any script (0-9, ٣, ३)."""
    # EL: Greek numerals (αʹ, Βʹ) are letters and pass; so do the other
    # number signs outside Nd (superscripts ², fractions ½, Roman Ⅻ).
    value = unicodedata.normalize("NFC", value)
    return not any(unicodedata.category(c) == "Nd" for c in value)


class DiminutiveChecker(Instruction):
  """Checks for at least N distinct diminutives (σπιτάκι, γατούλα, ...)."""

  def build_description(self, *, num_words = None):
    """Build the instruction description.

    Args:
      num_words: An integer, the minimum number of distinct diminutives;
        random in _DIMINUTIVE_WORDS if None.

    Returns:
      A string representing the instruction description.
    """
    self._num_words = num_words
    if self._num_words is None or self._num_words < 0:
      self._num_words = random.randint(*_DIMINUTIVE_WORDS)

    # EL-DRAFT (Claude): for the user's/linguist's review
    self._description_pattern = (
        "Χρησιμοποίησε τουλάχιστον {num_words} διαφορετικά υποκοριστικά (π.χ. "
        "«σπιτάκι», «γατούλα», «μπλουζίτσα»)."
    )
    return self._description_pattern.format(num_words=self._num_words)

  def get_instruction_args(self):
    """Returns the keyword args of build description."""
    return {"num_words": self._num_words}

  def get_instruction_args_keys(self):
    """Returns the args keys of `build_description`."""
    return ["num_words"]

  def check_following(self, value):
    """Checks for >= num_words distinct diminutives (_DIMINUTIVE_SUFFIXES),
    counted by lemma (_diminutive_lemma)."""
    # EL: lowercase; the suffix needs its tonos (σπιτακι does not count),
    # except in an all-caps word (ΣΠΙΤΑΚΙ; not the -ιακής adjectives,
    # _CAPS_NOT_DIMINUTIVE). DIMINUTIVE_STOPLIST words do not count (πίτσα,
    # σακούλα, Καρδίτσα, Θράκης, surnames, ...), in any form or case.
    # Distinct = by folded lemma: the forms of one word are one word
    # (σπιτάκι, σπιτάκια, σπιτακιών). Hashtags are cut into words
    # (_word_spans: #Ελένη_Φραγκούλη). Hard-pilot audit 2026-12-01.
    fold = el_instructions_util.fold_letters
    stoplist = {_diminutive_lemma(fold(w))
                for w in el_instructions_util.DIMINUTIVE_STOPLIST}
    value = unicodedata.normalize("NFC", value)
    words = set()
    for word, _, _ in _word_spans(value):
      folded = fold(word)
      if word.isupper():
        if (not folded.endswith(_DIMINUTIVE_LEMMA_ORDER)
            or folded.endswith(_CAPS_NOT_DIMINUTIVE)):
          continue
      elif not word.lower().endswith(_DIMINUTIVE_SUFFIXES):
        continue
      lemma = _diminutive_lemma(folded)
      if lemma not in stoplist:
        words.add(lemma)
    return len(words) >= self._num_words


def _diminutive_lemma(folded):
  """The lemma of a folded word that ends in a diminutive suffix: the suffix
  replaced by its lemma's (_DIMINUTIVE_LEMMA); other words as they are."""
  for suffix in _DIMINUTIVE_LEMMA_ORDER:
    if folded.endswith(suffix):
      return folded[:-len(suffix)] + _DIMINUTIVE_LEMMA[suffix]
  return folded
