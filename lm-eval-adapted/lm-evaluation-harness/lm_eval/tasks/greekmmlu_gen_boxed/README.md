# GreekMMLU, generative, boxed answer (0-shot)

`greekmmlu_gen` with one addition: an explicit instruction to answer with the option letter inside `\boxed{}`.
Built for **0-shot**, where the plain prompt gives a base model nothing to infer the answer format from.

### Groups and tasks

Same shape as `greekmmlu` and `greekmmlu_gen`: 45 subject tasks `greekmmlu_gen_boxed_<subject>`, four category
groups, top-level group `greekmmlu_gen_boxed`. Derived by `_generate_configs.py` from the sibling `greekmmlu/`.
The extraction is tested in `tests/test_greekmmlu_gen_boxed.py` of the harness.

### Protocol

Prompt (subject line and options as in `greekmmlu`, then the instruction; `\boxed{…}` forms listed for however
many options the item has):

```
Αυτό είναι μια ερώτηση Λογιστικής. Επίλεξε τη σωστή απάντηση.

Ερώτηση: <question>
Α. <option>
…
Δ. <option>

Απάντησε μόνο με το γράμμα της σωστής επιλογής μέσα σε πλαίσιο. Χρησιμοποίησε ακριβώς μία από τις εξής
μορφές: \boxed{Α} ή \boxed{Β} ή \boxed{Γ} ή \boxed{Δ}. Μην προσθέσεις άλλο κείμενο.

Απάντηση:
```

The wording is the one used for the earlier boxed-answer runs on this benchmark, kept verbatim so that numbers
stay comparable with those. It is **not** byte-identical to the `greekmmlu` prompt (`.` instead of `!` after
`Επίλεξε τη σωστή απάντηση`, no leading space before the final `Απάντηση:`, and the added paragraph), so treat a
comparison against the 0-shot log-likelihood score as approximate; the clean comparison is model against model
under this protocol.

- **Generation:** greedy, up to 64 new tokens, stopped at any common end-of-turn token
  (`<|im_end|>`, `<|endoftext|>`, `<|eot_id|>`, `<|ifm|endoftext|>`, `</s>`).
- **Extraction (`utils.extract_answer`, called by `process_results`):**
  1. the letter inside the first `\boxed{…}`;
  2. without such a box, a response that is nothing but one option letter: once whitespace, punctuation and the
     Markdown marks `*`, `_` and `` ` `` are removed, exactly one letter is left. `Α`, `Α.`, `**Β**`, `(Γ)`, `d)` count.

  Greek and Latin letters are accepted in either case, Latin mapped onto Greek by position. Everything else is
  unparsed and counts as wrong: a letter inside a sentence is not guessed at (`Η σωστή απάντηση είναι το Α`,
  `Απάντηση: Α`, `Α. <the option's text>`), and neither is a box that holds no option letter. The rule is the same
  for every protocol (raw prompt, chat template with the think block closed or open).
- **Metrics:** `exact_match` and `parsed` follow this rule. `exact_match_boxed_only` and `parsed_boxed_only` count
  a box only (rule 1). Result keys: `exact_match,boxed`, `parsed,boxed`, `exact_match_boxed_only,boxed`,
  `parsed_boxed_only,boxed`; the groups aggregate all four, weighted by size. The `boxed` filter now only hands the
  raw response over; it keeps its name so that the keys do not change.

### Versions

- **2.0 (2026-12-29).** A bare option letter counts (rule 2). Until then a response without a box was unparsed, so a
  model that answered `Α` instead of `\boxed{Α}` scored 0 on the item although its answer was unambiguous. The
  prompt and the generation settings are unchanged. `exact_match` and `parsed` of a 2.0 run are therefore equal to
  or higher than those of a 1.0 run on the same responses; the 1.0 numbers of a 2.0 run are its `*_boxed_only`
  metrics. A results file made before 2026-12-29 (`versions: 1.0`) has only `exact_match` and `parsed`, under the
  1.0 rule; its samples keep the raw responses, and `python -m greekeval.rescore_boxed <run folder>` (in the
  toolkit) prints both rules for it without changing it.
- **1.0.** The letter inside the first `\boxed{…}`, extracted by a regex filter.

### Why the instruction is worth the prompt change

At 0-shot under the plain prompt (`greekmmlu_gen`) a base model often answers in a sentence instead of a letter,
fails to parse, and scores below its own log-likelihood on the same items. Base models follow the boxed instruction
as reliably as fine-tuned ones, so it removes the format penalty without tilting the comparison. Read `parsed`
next to `exact_match` to confirm it for your model. Few-shot is possible (`fewshot_split: dev` is configured) but every exemplar then repeats
the instruction paragraph; for few-shot use `greekmmlu_gen`.
