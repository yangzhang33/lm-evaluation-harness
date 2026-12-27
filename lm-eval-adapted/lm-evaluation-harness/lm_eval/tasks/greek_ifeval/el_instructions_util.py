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
# v1.3 checkers, copied from the Greek-IFEval code that scored the v1.3 release
# (instruction_utils/el_instructions_util.py in the M-IFEval layout, 2026-12-26; source
# sha256 fd073e56ca978bd54f474796ac45a7044a69c935e311a488711057a0aa35b586). The
# repository with the full generation pipeline will be released later.
# Built on Google's IFEval (Zhou et al., 2023, arXiv:2311.07911) and M-IFEval
# (Dussolle et al., 2025, arXiv:2502.04688; lightblue-tech/M-IFEval); Apache
# License 2.0, as above.
# Modified for lm-eval: none in the code (only this header); polite_verbs.txt
# and greeklish_lexicon.txt.gz (derived from wordfreq, CC BY-SA 4.0) are read
# from this folder. Everything else is unchanged, so the checkers score exactly
# as in the v1.3 runs; file names in the "EL" comments refer to the Greek-IFEval
# code base.

#
# ======================================================================
# GREEK (el) GUIDE: copy of en_instructions_util.py, to be adapted by hand.
# ======================================================================
# Code changes vs en_instructions_util.py: count_sentences is Greek-aware,
# and the helpers strip_tonos and fold_letters are new. Other added lines
# are comments.
# Tags: EL-TRANSLATE = text to translate, EL-ADAPT = logic to change.
#   WORD_LIST          EL-TRANSLATE  random keywords, only if data has none
#   LANGUAGE_CODES     EL-TRANSLATE  names in the response_language prompt
#   count_sentences    DONE          greek punkt + ';' (U+003B/U+037E) ends a
#                                    sentence, '·' does not, Greek
#                                    abbreviations (number_sentences)
#   strip_tonos        new           tonos folding shared by the checkers
#   fold_letters       new           letter folding for letter_frequency
#   letter_script      new           GREEK / LATIN / other script of a letter
#                                    (no_latin, greeklish, greek_script, ...)
#   ENGLISH_STOPWORDS  new           English function words (greeklish)
#   GREEKLISH_LOANWORDS new          English loanwords of Greek chat (greeklish)
#   greeklish_lexicon  new           Greeklish word list (greeklish), read
#                                    lazily from greeklish_lexicon.txt.gz,
#                                    built by scripts/build_greeklish_lexicon.py
#   VOCATIVE_NAMES     new           male names, nominative -> vocative (vocative)
#   VOCATIVE_ALTERNATES new          second vocative of two-form names (vocative)
#   GENITIVE_PLURAL    new           nouns -> genitive plural (genitive_plural)
#   DIMINUTIVE_STOPLIST new          words that only look like diminutives
#                                    (diminutives)
#   SYNIZESIS_STEMS    new           stems with a synizesis ending (double_accent)
#   polite_verb_lexicon new          attested 2nd-person-plural verbs
#                                    (polite_address), read lazily from
#                                    polite_verbs.txt, built by
#                                    scripts/build_polite_verb_lexicon.py
#   count_words        nothing       Unicode \w+ counts Greek words
#   generate_keywords  nothing       samples WORD_LIST
#   _ALPHABETS.._MULTIPLE_DOTS + split_into_sentences: EL-ADAPT (low
#     priority), English/ASCII rules used only by KeySentenceChecker,
#     which is not one of the 25 registered instructions.
#   nltk is also used directly by CapitalWordFrequencyChecker (word_tokenize).
# French equivalents: fr_instructions_util.py:128-131 (French punkt + extra
# abbreviations) and :167-178 remove_accents (accent folding).
# ======================================================================
"""Utility library of instructions."""

import functools
import gzip
import os
import random
import re
import unicodedata
from typing import List

import immutabledict
import nltk

# EL-TRANSLATE: random keywords, used only when the data gives no keywords/
# keyword/forbidden_words/first_word (all en rows set them); not scored.
WORD_LIST = ["δυτικό", "πρόταση", "σήμα", "απόρριψη", "σημείο", "αντίθετο", "πάτος", "πατάτα", "διοίκηση", "εργασία"]  # pylint: disable=line-too-long

# ISO 639-1 codes to language names.
# EL-TRANSLATE: names go into the response_language description only
# (prompt text); scoring compares the codes, so keep the keys. No "el" key.
LANGUAGE_CODES = immutabledict.immutabledict({
    "en": "Αγγλικά",
    "es": "Ισπανικά",
    "pt": "Πορτογαλικά",
    "ar": "Αραβικά",
    "hi": "Χίντι",
    "fr": "Γαλλικά",
    "ru": "Ρωσικά",
    "de": "Γερμανικά",
    "ja": "Ιαπωνικά",
    "it": "Ιταλικά",
    "bn": "Βεγγαλικά",
    "uk": "Ουκρανικά",
    "th": "Ταϊλανδικά",
    "ur": "Ούρντου",
    "ta": "Ταμιλικά",
    "te": "Τελούγκου",
    "bg": "Βουλγαρικά",
    "ko": "Κορεάτικα",
    "pl": "Πολωνικά",
    "he": "Εβραϊκά",
    "fa": "Περσικά",
    "vi": "Βιετναμέζικα",
    "ne": "Νεπαλικά",
    "sw": "Σουαχίλικα",
    "kn": "Κανάντα",
    "mr": "Μαράθι",
    "gu": "Γκουτζαράτι",
    "pa": "Παντζάμπι",
    "ml": "Μαλαγιάλαμ",
    "fi": "Φινλανδικά",
    })

# EL-ADAPT (low priority): _ALPHABETS.._MULTIPLE_DOTS feed only
# split_into_sentences. ASCII [A-Za-z] misses Greek letters.
_ALPHABETS = "([A-Za-z])"
# EL-ADAPT (low priority): English titles; Greek abbreviations differ.
_PREFIXES = "(Mr|St|Mrs|Ms|Dr)[.]"
# EL-ADAPT (low priority): English company suffixes.
_SUFFIXES = "(Inc|Ltd|Jr|Sr|Co)"
# EL-ADAPT (low priority): English sentence starters (He, She, However...).
_STARTERS = r"(Mr|Mrs|Ms|Dr|Prof|Capt|Cpt|Lt|He\s|She\s|It\s|They\s|Their\s|Our\s|We\s|But\s|However\s|That\s|This\s|Wherever)"
# EL-ADAPT (low priority): ASCII [A-Z] only; Greek acronyms are missed.
_ACRONYMS = "([A-Z][.][A-Z][.](?:[A-Z][.])?)"
# EL-ADAPT (low priority): add .gr if you adapt this list.
_WEBSITES = "[.](com|net|org|io|gov|edu|me)"
_DIGITS = "([0-9])"
_MULTIPLE_DOTS = r"\.{2,}"


# EL-ADAPT (low priority): only KeySentenceChecker calls this (not one of
# the 25); count_sentences below does NOT use it.
def split_into_sentences(text):
  """Split the text into sentences.

  Args:
    text: A string that consists of more than or equal to one sentences.

  Returns:
    A list of strings where each string is a sentence.
  """
  text = " " + text + "  "
  text = text.replace("\n", " ")
  text = re.sub(_PREFIXES, "\\1<prd>", text)
  text = re.sub(_WEBSITES, "<prd>\\1", text)
  text = re.sub(_DIGITS + "[.]" + _DIGITS, "\\1<prd>\\2", text)
  text = re.sub(
      _MULTIPLE_DOTS,
      lambda match: "<prd>" * len(match.group(0)) + "<stop>",
      text,
  )
  # EL-ADAPT (low priority): English-only abbreviation.
  if "Ph.D" in text:
    text = text.replace("Ph.D.", "Ph<prd>D<prd>")
  text = re.sub(r"\s" + _ALPHABETS + "[.] ", " \\1<prd> ", text)
  text = re.sub(_ACRONYMS + " " + _STARTERS, "\\1<stop> \\2", text)
  text = re.sub(
      _ALPHABETS + "[.]" + _ALPHABETS + "[.]" + _ALPHABETS + "[.]",
      "\\1<prd>\\2<prd>\\3<prd>",
      text,
  )
  text = re.sub(
      _ALPHABETS + "[.]" + _ALPHABETS + "[.]", "\\1<prd>\\2<prd>", text
  )
  text = re.sub(" " + _SUFFIXES + "[.] " + _STARTERS, " \\1<stop> \\2", text)
  text = re.sub(" " + _SUFFIXES + "[.]", " \\1<prd>", text)
  text = re.sub(" " + _ALPHABETS + "[.]", " \\1<prd>", text)
  # EL-ADAPT (low priority): a Greek closing » needs the same handling.
  if "”" in text:
    text = text.replace(".”", "”.")
  if '"' in text:
    text = text.replace('."', '".')
  if "!" in text:
    text = text.replace('!"', '"!')
  if "?" in text:
    text = text.replace('?"', '"?')
  # EL-ADAPT (low priority): Greek ';' (U+003B/U+037E) ends questions and
  # needs <stop> too; '·' (ano teleia, U+0387) is a clause break, not a stop.
  text = text.replace(".", ".<stop>")
  text = text.replace("?", "?<stop>")
  text = text.replace("!", "!<stop>")
  text = text.replace("<prd>", ".")
  sentences = text.split("<stop>")
  sentences = [s.strip() for s in sentences]
  if sentences and not sentences[-1]:
    sentences = sentences[:-1]
  return sentences


# EL: nothing to translate (language-independent)
# (Unicode \w+ counts Greek words; assumes NFC, NFD splits at accents).
def count_words(text):
  """Counts the number of words."""
  tokenizer = nltk.tokenize.RegexpTokenizer(r"\w+")
  tokens = tokenizer.tokenize(text)
  num_words = len(tokens)
  return num_words


# EL: Greek question mark ';' (U+003B, and U+037E) ends a sentence too. The
# ano teleia '·' (U+0387/U+00B7) is a clause break, so it is not added.
class _GreekPunktLanguageVars(nltk.tokenize.punkt.PunktLanguageVars):
  sent_end_chars = (".", "?", "!", ";", "\u037e")


# EL: abbreviations missing from the NLTK greek model (it has π.χ, δηλ, κλπ,
# κτλ, κ.ά, σελ, ...); punkt stores them lowercase without the final '.'.
_ABBREVIATIONS = {"κ.λπ", "δρ", "αι", "περ", "π.μ", "τηλ"}


# EL: NLTK Greek punkt model (punkt_tab/greek) + Greek sentence ends + the
# abbreviations above (French does the same: fr_instructions_util.py:128-131).
@functools.lru_cache(maxsize=None)
def _get_sentence_tokenizer():
  params = nltk.tokenize.PunktTokenizer("greek")._params
  params.abbrev_types.update(_ABBREVIATIONS)
  return nltk.tokenize.punkt.PunktSentenceTokenizer(
      params, lang_vars=_GreekPunktLanguageVars())


# EL: Greek-aware (see the tokenizer above). '…' is read as '...', so like
# '...' it ends a sentence only when the next word starts one.
# Used by length_constraints:number_sentences.
def count_sentences(text):
  """Count the number of sentences."""
  tokenizer = _get_sentence_tokenizer()
  tokenized_sentences = tokenizer.tokenize(text.replace("…", "..."))
  return len(tokenized_sentences)


# EL: shared tonos folding: NFD, drop the tonos (U+0301) only, NFC.
# Case and dialytika are kept.
def strip_tonos(text):
  return unicodedata.normalize(
      "NFC", unicodedata.normalize("NFD", text).replace("\u0301", ""))


# EL: letter folding for letter_frequency: also drops the dialytika (U+0308),
# lowercases and maps final ς to σ.
def fold_letters(text):
  text = unicodedata.normalize("NFD", text)
  text = text.replace("\u0301", "").replace("\u0308", "")
  return unicodedata.normalize("NFC", text).lower().replace("ς", "σ")


# EL: the script of one letter, from its Unicode name (as _script in
# scripts/el_prompt_checks.py, copied from ~/translate_if/scripts/check.py):
# "GREEK", "LATIN", another script's first name word ("CYRILLIC", "CJK", ...),
# or None for a non-letter. Modifier letters (Lm, e.g. the keraia U+02B9 that
# NFC makes of U+0374) are not counted as letters.
def letter_script(char):
  if not char.isalpha() or unicodedata.category(char) == "Lm":
    return None
  name = unicodedata.name(char, "")
  if "GREEK" in name:
    return "GREEK"
  if "LATIN" in name:
    return "LATIN"
  return name.split(" ")[0]


# EL: English function words for language:greeklish (lowercase, >= 2 letters).
# Some are also frequent Greeklish words (to = το, me = με, an = αν, as = ας);
# GreeklishChecker does not count those four (Greeklish audit 2026-11-30:
# short Greeklish such as "Me to aftokinito to fernw" failed on them).
ENGLISH_STOPWORDS = frozenset("""
    about above after again against all am an and any are as at be because been
    before being below between both but by can could did do does doing down
    during each few for from further had has have having he her here hers him
    his how if in into is it its just me more most my no nor not now of off on
    once only or other our ours out over own same she should so some such than
    that the their them then there these they this those through to too under
    until up very was we were what when where which while who whom why will
    with would you your yours
""".split())

# EL: English loanwords that Greeklish (and Greek) chat uses as they are
# (Greeklish audit 2026-11-30). GreeklishChecker leaves them out of the word
# shares, unless they are also Greeklish lexicon words.
GREEKLISH_LOANWORDS = frozenset("""
    ok okay email mail link site online internet web wifi app chat post blog
    video bio like share follow update sms pdf social media facebook instagram
    viber zoom skype youtube google meeting laptop party thanks sorry cool lol
""".split())

# EL-DRAFT (Claude): the word tables of the hard Greek-specific instructions
# (2026-12-01), for the linguist's review. NFC; the checkers match them as
# their docstrings say.

# detectable_content:vocative: male first names (nominative -> vocative) whose
# vocative differs from the nominative by its ending only. Matching folds case
# and tonos (Τριανταφυλλίδης grammar: paroxytone names in -ος take -ο,
# proparoxytone names -ε; -ας/-ης/-ής drop the ς). Every male name of
# scripts/gen_el_prompts.py MALE_NAMES is here, except:
#   - folded vocative = a common word: Λευτέρης (λεύτερη), Παντελής (παντελή),
#     Λάμπρος (λαμπρό), Στράτος (στρατό), Ζήσης (ζήση), Αργύρης (αργυρή);
#   - two vocatives in use: Γεράσιμος (-ε/-ο), Πρόδρομος (-ε/-ο), Νικηφόρος
#     (-ε/-ο), Δαμιανός (-έ/-ό) (nine other two-form names are in, with their
#     second form in VOCATIVE_ALTERNATES);
#   - indeclinable: Ραφαήλ.
# Known limitations: for -ος (-ο), -ας and -ης names the vocative is also the
# accusative or genitive («τον Γιάννη»), so the form alone does not prove an
# address (VocativeChecker counts it only in address position); a few vocatives fold to a rare word (Μάρκο/μάρκο, Πάνο/πανό,
# Χρήστο/χρηστό, Άγγελε/άγγελε).
VOCATIVE_NAMES = immutabledict.immutabledict({
    # -ος -> -ο (paroxytone)
    "Γιώργος": "Γιώργο",
    "Νίκος": "Νίκο",
    "Πέτρος": "Πέτρο",  # LINGUIST: two forms (VOCATIVE_ALTERNATES)
    "Μάρκος": "Μάρκο",
    "Πάνος": "Πάνο",
    "Παύλος": "Παύλο",  # LINGUIST: two forms (VOCATIVE_ALTERNATES)
    "Χρήστος": "Χρήστο",  # LINGUIST: two forms (VOCATIVE_ALTERNATES)
    "Σπύρος": "Σπύρο",
    "Τάσος": "Τάσο",
    "Κυριάκος": "Κυριάκο",  # LINGUIST: two forms (VOCATIVE_ALTERNATES)
    "Μανούσος": "Μανούσο",
    # -ος -> -ε (proparoxytone)
    "Αλέξανδρος": "Αλέξανδρε",
    "Στέφανος": "Στέφανε",  # LINGUIST: two forms (VOCATIVE_ALTERNATES)
    "Θεόδωρος": "Θεόδωρε",
    "Φίλιππος": "Φίλιππε",  # LINGUIST: two forms (VOCATIVE_ALTERNATES)
    "Χριστόφορος": "Χριστόφορε",  # LINGUIST: two forms (VOCATIVE_ALTERNATES)
    "Άγγελος": "Άγγελε",
    "Χαράλαμπος": "Χαράλαμπε",  # LINGUIST: two forms (VOCATIVE_ALTERNATES)
    "Νικόλαος": "Νικόλαε",  # LINGUIST: formal name; confirm -ε
    "Γρηγόριος": "Γρηγόριε",  # LINGUIST: formal name; confirm -ε
    "Νεκτάριος": "Νεκτάριε",  # LINGUIST: formal name; confirm -ε
    "Τιμόθεος": "Τιμόθεε",  # LINGUIST: two forms (VOCATIVE_ALTERNATES)
    # -ας / -άς / -έας -> -α / -ά / -έα
    "Κώστας": "Κώστα",
    "Ηλίας": "Ηλία",
    "Λεωνίδας": "Λεωνίδα",
    "Ζαχαρίας": "Ζαχαρία",
    "Σάββας": "Σάββα",
    "Ιάσονας": "Ιάσονα",
    "Θωμάς": "Θωμά",
    "Μηνάς": "Μηνά",
    "Λουκάς": "Λουκά",
    "Ανδρέας": "Ανδρέα",
    "Αχιλλέας": "Αχιλλέα",
    "Οδυσσέας": "Οδυσσέα",
    # -ης / -ής -> -η / -ή
    "Γιάννης": "Γιάννη",
    "Δημήτρης": "Δημήτρη",
    "Μανώλης": "Μανώλη",
    "Θανάσης": "Θανάση",
    "Παναγιώτης": "Παναγιώτη",
    "Βασίλης": "Βασίλη",
    "Μιχάλης": "Μιχάλη",
    "Αντώνης": "Αντώνη",
    "Βαγγέλης": "Βαγγέλη",
    "Φώτης": "Φώτη",
    "Ορέστης": "Ορέστη",
    "Άρης": "Άρη",
    "Διονύσης": "Διονύση",
    "Σωτήρης": "Σωτήρη",
    "Στάθης": "Στάθη",
    "Ιορδάνης": "Ιορδάνη",
    "Μιλτιάδης": "Μιλτιάδη",
    "Αποστόλης": "Αποστόλη",
    "Κλεάνθης": "Κλεάνθη",
    "Αριστοτέλης": "Αριστοτέλη",
    "Θοδωρής": "Θοδωρή",
    "Περικλής": "Περικλή",
    "Θεμιστοκλής": "Θεμιστοκλή",
    "Ηρακλής": "Ηρακλή",
})

# detectable_content:vocative: the second vocative of the names above that have
# two in use (hard-pilot audit 2026-12-01); VocativeChecker accepts both forms.
# Each form keeps its own rule: a form in -ε is only a vocative and counts
# anywhere, a form in -ο (= the accusative) only in address position.
# LINGUIST: pending; confirm that both forms are standard for each name.
# v1.1 (rule decision R04, 2026-12-23, LLM linguist proxy Claude Opus 5.5,
# pending human confirmation): + Σπύρος -> Σπύρε (all 3 runs). NOT added:
# Άγγελο (2 of 3 runs reject it; Άγγελε is the standard vocative), Νίκε,
# Τάσε, other hypocoristic -ε forms. Θόδωρος is not a name of VOCATIVE_NAMES;
# Πέτρε, Παύλε were already in.
VOCATIVE_ALTERNATES = immutabledict.immutabledict({
    "Πέτρος": "Πέτρε",  # LINGUIST: two forms, pending
    "Παύλος": "Παύλε",  # LINGUIST: two forms, pending
    "Χρήστος": "Χρήστε",  # LINGUIST: two forms, pending
    "Κυριάκος": "Κυριάκε",  # LINGUIST: two forms, pending
    "Χαράλαμπος": "Χαράλαμπο",  # LINGUIST: two forms, pending
    "Στέφανος": "Στέφανο",  # LINGUIST: two forms, pending
    "Φίλιππος": "Φίλιππο",  # LINGUIST: two forms, pending
    "Χριστόφορος": "Χριστόφορο",  # LINGUIST: two forms, pending
    "Τιμόθεος": "Τιμόθεο",  # LINGUIST: two forms, pending
    "Σπύρος": "Σπύρε",  # v1.1 R04 (LLM linguist proxy), pending
})

# detectable_content:genitive_plural: common nouns (nominative singular ->
# genitive plural) with one standard genitive plural, most with a stress shift
# or an irregular stem. Left out (two forms in use, or the same form as another
# noun): άντρας (αντρών/ανδρών), χρόνος (χρόνων/χρονών), γονιός
# (γονιών/γονέων), μέρος (μερών, also of μέρα), αδελφός/αδελφή (αδελφών),
# ζώο/ζωή (ζώων/ζωών: the same in all caps). LINGUIST: rare in use, form not
# in doubt: κρέας (κρεάτων), φως (φώτων).
GENITIVE_PLURAL = immutabledict.immutabledict({
    # -ος / -ο, stress shift or none
    "άνθρωπος": "ανθρώπων",
    "δάσκαλος": "δασκάλων",
    "κάτοικος": "κατοίκων",
    "γιατρός": "γιατρών",
    "ήπειρος": "ηπείρων",
    "μέθοδος": "μεθόδων",
    "περίοδος": "περιόδων",
    "οδός": "οδών",
    "πρόσωπο": "προσώπων",
    "αυτοκίνητο": "αυτοκινήτων",
    "βιβλίο": "βιβλίων",
    # feminine -α
    "γυναίκα": "γυναικών",
    "χώρα": "χωρών",
    "ώρα": "ωρών",
    "θάλασσα": "θαλασσών",
    "γλώσσα": "γλωσσών",
    "ημέρα": "ημερών",
    "εβδομάδα": "εβδομάδων",
    "ομάδα": "ομάδων",
    "εφημερίδα": "εφημερίδων",
    "εταιρεία": "εταιρειών",
    "οικογένεια": "οικογενειών",
    "εκκλησία": "εκκλησιών",
    "φοιτήτρια": "φοιτητριών",
    "γιαγιά": "γιαγιάδων",
    # feminine -η, genitive plural -εων
    "πόλη": "πόλεων",
    "λέξη": "λέξεων",
    "απόφαση": "αποφάσεων",
    "επιχείρηση": "επιχειρήσεων",
    "ερώτηση": "ερωτήσεων",
    # masculine -ας / -ης / -ούς / -ές
    "μήνας": "μηνών",
    "πατέρας": "πατέρων",
    "αιώνας": "αιώνων",
    "ήρωας": "ηρώων",
    "πίνακας": "πινάκων",
    "μαθητής": "μαθητών",
    "πολίτης": "πολιτών",
    "τουρίστας": "τουριστών",
    "παππούς": "παππούδων",
    "καφές": "καφέδων",
    # neuter -ι / -μα / -ος / -ας, irregular
    "παιδί": "παιδιών",
    "νησί": "νησιών",
    "σπίτι": "σπιτιών",
    "κορίτσι": "κοριτσιών",
    "μάθημα": "μαθημάτων",
    "πρόβλημα": "προβλημάτων",
    "όνομα": "ονομάτων",
    "χρώμα": "χρωμάτων",
    "έτος": "ετών",
    "κράτος": "κρατών",
    "δάσος": "δασών",
    "γεγονός": "γεγονότων",
    "φως": "φώτων",
    "κρέας": "κρεάτων",
})

# special_character:diminutives: lowercase words that end in a diminutive
# suffix but do not count. Found by scanning the 1,574 batch-1/2 prompts and
# the 7 pilot models' answers (data/el_pipeline/pilot_eval/responses/) for
# words with the suffixes (2026-12-01). Lexicalized diminutives (κουταλάκι,
# φασολάκια, κουλουράκια, σουβλάκι, πλακάκια, ...) DO count: they are
# diminutive forms, and recipes use them a lot (no-instruction baseline risk).
# Other surnames in -άκης also count (accepted limitation).
DIMINUTIVE_STOPLIST = frozenset("""
    σπανάκι σπανάκια μεράκι μεράκια βαμβάκι τζάκι τζάκια σκάκι σοκάκι σοκάκια
    καπάκι καπάκια μουστάκι μουστάκια σακάκι σακάκια απάκι γιουβαρλάκια
    σακούλα σακούλες σακούλι σακούλια κουκούλα κουκούλες κουκούλι κουκούλια
    κούλα κούλες γαλοπούλα γαλοπούλες μαρούλι μαρούλια πεζούλι πεζούλια
    συμβούλια πούλια νταούλι νταούλια θαλασσοπούλι θαλασσοπούλια
    πίτσα πίτσες βαλίτσα βαλίτσες μαγειρίτσα
    θράκης καρδίτσα ηγουμενίτσα παλαιοκαστρίτσα μακρινίτσα γραμμενίτσα
    ηρακλείτσα μουζάκι κουκάκι μανδράκι
    χρυσούλα σπυριδούλα γούλα φραγκούλης φραγκούλη μιαούλης μιαούλη
    βαρδάκης δασκαλάκης ζαχαράκης κοκολάκης κουνελάκης λαμπράκης μανωλάκης
    μαρκάκης παπαδάκης σπανουδάκης σταθάκης σφακιανάκης τσικνάκης
    φραγκιαδάκης χατζηδάκης ψαράκης τζανακάκης σαριδάκης καζαντζάκης
    καρυωτάκης καραϊσκάκης χατζιδάκι
    σοκακιών καϊμάκι καϊμακιού συμβουλή συμβουλές συμβουλής σπάτουλα
    κάψουλα καψούλα φυλάκια θησαυροφυλάκια πρωτοβουλία γαρίτσα σούλι ιουλία
    σπιτιδάκι κηπουδάκι γωνιάκι πλαϊδάκι χαρτουνάκι κρευδάκι σκορδοπούλι
    σκορδοπούλια ρακί ρακιά χαρτοφυλάκι κατσίτσα φυτευτάκια γαριδοπούλι
    θαλασσάκι κολάκι καφενειάκια σπιτιάκια στροκουδάκια ραβδούλι καρδούλι
    φακουλάκια
""".split())
# The groups above, in order: loanwords and words whose ending only looks
# like a suffix (σπανάκι, μεράκι, σακούλα, συμβούλια, πίτσα, βαλίτσα, ...);
# place names (and Θράκης, the genitive of Θράκη); names and surnames that the
# prompt generator (scripts/gen_el_prompts.py) or the batch prompts use, and
# well-known surnames in the answers.
# The last group comes from the hard-pilot audit of 2026-12-01 (the 7 models'
# answers in data/el_pipeline/pilot_eval/hard/responses/):
#   σοκακιών: σοκάκι is a Turkish loan (sokak), not a diminutive;
#   καϊμάκι, καϊμακιού: a Turkish loan (kaymak);
#   συμβουλή/ές/ής, σπάτουλα, κάψουλα, πρωτοβουλία: not diminutives; they
#     match a suffix only in all caps, which has no tonos (ΣΥΜΒΟΥΛΕΣ,
#     ΣΠΑΤΟΥΛΑ, ΚΑΨΟΥΛΑ, ΠΡΩΤΟΒΟΥΛΙΑ);
#   καψούλα: a common stress of κάψουλα (capsule), not a diminutive;
#   φυλάκια, θησαυροφυλάκια: plurals of φυλάκιο (guard post), θησαυροφυλάκιο
#     (vault), lexicalized words in -άκιο, not diminutives in -άκι;
#   Γαρίτσα, Σούλι: place names (Corfu, Epirus);
#   Ιουλία: a generator first name (ΙΟΥΛΙΑ in all caps).
# v1.1 (rule decision R08, 2026-12-23, LLM linguist proxy Claude Opus 5.5,
# pending human confirmation), the last group: the invented or garbled
# formations and the non-diminutives of the decision (σπιτιδάκι ... ρακί,
# χαρτοφυλάκι) and of the P19 items of data/el_pipeline/error_analysis/
# (κατσίτσα ... φακουλάκια). NOT added: ζυμαρικάκι (the decision: a regular
# diminutive of ζυμαρικό), the misspellings of real diminutives (ΤΑΠΣΑΚΙ,
# ΚΡΥΜΜΥΔΑΚΙ, αμυγαλάκια) and the surnames in -άκης (outside the rule).
# Left out: βουνάκι/βουνακιού (a real diminutive); μαρουλιού (the suffixes
# never match it: -ιού, not -ούλι; μαρούλι/μαρούλια are listed above); φυλάκιο
# (no suffix). The checker compares the folded lemma (DiminutiveChecker), so
# one entry also covers the word's other forms with the same lemma suffix
# (σοκάκι -> σοκακιών, Γαρίτσα -> Γαρίτσας, σπάτουλα -> ΣΠΑΤΟΥΛΕΣ).

# special_character:double_accent (v1.1, rule decision R09, 2026-12-23, LLM
# linguist proxy Claude Opus 5.5, pending human confirmation): stems (folded,
# as DoubleAccentChecker's _double_accent_key: the word without its final ς
# and its final vowel) whose last syllable is ι + vowel pronounced with
# synizesis, so the word is a paroxytone and takes no second tonos («τα
# παιχνίδια τους», «η βάρδια μας»): the neuter nouns in -ι (their plural
# -ια; «ταξίδιό» is no form at all) and the other synizesis words of the
# decision and of the stored answers. The feminine agent nouns in
# -τρια/-τριας/-τριες are matched by their ending (DoubleAccentChecker).
# Learned words with hiatus keep counting (τετράδιό, εισιτήριό, δωμάτιό,
# οικογένειά, βοήθειά).
SYNIZESIS_STEMS = frozenset("""
    ταξιδι παιχνιδι σπιτι κομματι χωραφι αδερφι αδελφι παπουτσι λουλουδι
    ματι χερι ποδι τραγουδι κεφαλι βαρδι ηλι ισι
""".split())

# EL: the attested 2nd-person-plural verb forms of polite_address (v1.1, rule
# decision R03), one folded word per line. Generated file: rebuild it with
# scripts/build_polite_verb_lexicon.py.
POLITE_VERBS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "polite_verbs.txt")


@functools.lru_cache(maxsize=None)
def polite_verb_lexicon():
  """The 2nd-person-plural verb forms as a frozenset (read once, on first use)."""
  with open(POLITE_VERBS_PATH, encoding="utf-8") as f:
    return frozenset(f.read().split())


# EL: the Greeklish lexicon of language:greeklish (one lowercase entry per
# line). Generated file: rebuild it with scripts/build_greeklish_lexicon.py.
GREEKLISH_LEXICON_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "greeklish_lexicon.txt.gz")


@functools.lru_cache(maxsize=None)
def greeklish_lexicon():
  """The Greeklish lexicon as a frozenset (read once, on first use)."""
  with gzip.open(GREEKLISH_LEXICON_PATH, "rt", encoding="utf-8") as f:
    return frozenset(f.read().split())


# EL: nothing to translate (language-independent)
# (samples WORD_LIST).
def generate_keywords(num_keywords):
  """Randomly generates a few keywords."""
  return random.sample(WORD_LIST, k=num_keywords)
