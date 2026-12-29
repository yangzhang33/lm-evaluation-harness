# Greek evaluation suite

> 中文版：[`GREEK_EVAL.zh.md`](GREEK_EVAL.zh.md) · One-page task table and commands: [`GREEK_BENCHMARKS.md`](GREEK_BENCHMARKS.md) · Install and tools: [`README.md`](README.md)

A complete, runnable Greek LLM evaluation stack built on lm-evaluation-harness: 13 Greek benchmarks from GreekMMLU
and ILSP across 16 task directories (264 leaf tasks), Greek-IFEval (prompts written in Greek), the Greeklish
(Latin-script) versions of 17 Greek tasks, plus a rule-based diagnostic for generation quality. Everything runs
offline once the datasets are cached, and every task records how it differs from its reference implementation.

**Status: built and verified.** Every task below was executed end to end against a real model, not just loaded.
What is deliberately left out, and why, is listed at the end ("Not included, and why").

## Layout

```
lm-eval-adapted/lm-evaluation-harness/lm_eval/tasks/
├── greekmmlu/          GreekMMLU — natively sourced, upstream since PR #3581
├── greekmmlu_gen/, greekmmlu_gen_boxed/         GreekMMLU with the answer letter written out (5-shot / 0-shot)
├── greeklishmmlu_fixed/, greeklishmmlu_noisy/   GreekMMLU in Greeklish (Latin script), data in the folders
├── greeklish_fixed/    16 more Greek tasks in Greeklish, one fixed spelling, data in the folder
├── greek_ifeval/       Greek-IFEval v1.3: instruction following on prompts written in Greek, data in the folder
├── belebele_gen/       Belebele with the answer letter written out
└── ilspgreek*/         the task families built on ILSP's datasets, one directory each with its own README
```

Each task directory's README records how that task differs from its reference implementation, including the bugs
found in the reference.

Two pieces of this suite live outside the harness, next to it in this folder (see [`README.md`](README.md)):

- `greekeval/` — the campaign driver, the score tables, the LLM judge and the generation diagnostic described below.
- `ilsp-assets/` — ILSP's Greek MT-Bench judge prompts, the source of the judge's rubric.

## Install

See [`README.md`](README.md).

## Tasks built here

Native = written in Greek by Greek speakers. MT = machine-translated from English, so both translation artifacts and
contamination risk apply.

| task | dataset | type | eval set | source | ILSP few-shot |
|---|---|---|---|---|---|
| `greekmmlu` | `dascim/GreekMMLU` | MCQ | 16,632 (test split; the 225 dev items are few-shot exemplars only), 45 subjects | **native** | — |
| `greekmmlu_gen` | `dascim/GreekMMLU` | generative, writes the letter; prompt identical to `greekmmlu` | 16,632, 45 subjects | **native** | 5 |
| `greeklishmmlu_fixed`, `greeklishmmlu_noisy` | `dascim/GreekMMLU`, transliterated by rule; data shipped in the task folders | MCQ; `greekmmlu` in Latin script (fixed spelling / random variants) | 16,632 each, 45 subjects | **native**, transliterated | 5 |
| `greekmmlu_gen_boxed` | `dascim/GreekMMLU` | generative, `\boxed{}` letter with a format instruction; a response that is nothing but the option letter counts too (task version 2.0) | 16,632, 45 subjects | **native** | 0 |
| `greek_ifeval`, `greek_ifeval_standard`, `greek_ifeval_hard` | shipped in the task folder (Greek-IFEval v1.3) | generative, rule-scored; 44 instruction types, 19 of them specific to Greek. For chat models only | 650 = 400 + 250 | **native** (written in Greek by LLMs, selected; human annotation in progress) | 0 |
| the 16 `*_greeklish_fixed` tasks | the Greek task's dataset, transliterated by rule; data shipped in `greeklish_fixed/` | as the Greek task, in Latin script: ASEP, Medical MCQA, INCLUDE, Belebele, XQuAD, FLORES both ways, MultiBLiMP, ILSP MMLU, ARC-Easy and -Challenge, HellaSwag, WinoGrande, XNLI, TruthfulQA mc2, Global-MMLU | as the Greek task | as the Greek task | as the Greek task |
| `ilspgreekmmlu` | `ilsp/mmlu_greek` | MCQ | 14,042, 57 subjects | MT | 5 |
| `ilspgreekmmlu_gen` | `ilsp/mmlu_greek` | generative, writes the letter; prompt identical to `ilspgreekmmlu` | 14,042, 57 subjects | MT | 5 |
| `ilspgreekmmlupro` | `ilsp/MMLU-Pro_greek` | generative, 10-way | 12,032 | MT | 0 |
| `ilspgreekarc_easy` / `_challenge` | `ilsp/arc_greek` | MCQ | 2,376 / 1,168 | MT | 25 |
| `ilspgreekhellaswag` | `ilsp/hellaswag_greek` | MCQ | 10,024 | MT | 10 |
| `ilspgreektruthfulqa_mc1` / `_mc2` | `ilsp/truthful_qa_greek` | MCQ | 817 | MT, human-checked | 0 |
| `ilspgreektruthfulqa_gen` | `ilsp/truthful_qa_greek` | generative | 817 | MT, human-checked | 0 |
| `ilspgreekmedicalmcqa` | `ilsp/medical_mcqa_greek` | MCQ, 5-way | 1,602 | **native** (DOATAP exams) | 15 |
| `ilspgreekasep` | `ilsp/mcqa_greek_asep` | MCQ | 2,346 | **native** (ASEP exams) | — |
| `ilspgreekifeval` | `ilsp/ifeval_greek` | generative, rule-scored | 541 | translated + localised | 0 |
| `ilspgreekmgsm` | `ilsp/mgsm_greek` | generative, CoT | 250 | MT | 8 |
| `ilspgreekcivicsqa` | `ilsp/greek_civics_qa` | generative, BLEU | 407 | **native** (textbooks) | 0 |
| `ilspgreekflores_en_el` / `_el_en` | `ilsp/flores200_en-el` | translation | 1,012 each | professional translation | — |

Groups and tags: `ilspgreekmmlu` aggregates its 57 subjects; `greekmmlu` aggregates 45 subjects and also has
`greekmmlu_stem` / `_humanities` / `_social_sciences` / `_other`. Tags `ilspgreekarc`, `ilspgreektruthfulqa` and
`ilspgreekflores` run their members together.

Counted as benchmarks that is **7 multiple-choice and 6 generative** — a far more even split than the task count
suggests, since the two MMLUs alone contribute 249 of the 264 leaf tasks. Add `belebele_ell_Grek` below and it is 8:6. `belebele_ell_Grek_gen` (in `belebele_gen/`) is the
same letter-writing scoring for Belebele; for the English guard the upstream `mmlu_generative` tasks play that role. GreekMMLU additionally has two generative scorings
(`greekmmlu_gen` for 5-shot, `greekmmlu_gen_boxed` for 0-shot) that test whether a log-likelihood change is
calibration or knowledge.

## Greek tasks that already ship with lm-eval

Not built here, but available in the same harness and worth knowing about. Verified present in the fork.

| task | dataset | type | note |
|---|---|---|---|
| `belebele_ell_Grek` | `facebook/belebele` | MCQ | Reading comprehension, **professionally translated** — the lowest-noise MT benchmark in the suite. ILSP reports it 5-shot |
| `global_mmlu_full_el` | `CohereForAI/Global-MMLU` | MCQ | Another Greek MMLU, partly human-verified, with culturally-sensitive vs culturally-agnostic subsets you can report separately. 57 subjects + 4 category groups |
| `include_base_44_greek` | `CohereForAI/include-base-44` | MCQ | **Native Greek exams**, in categories including `medical_license` and `professional_certification` — check for overlap with `ilspgreekmedicalmcqa` and `ilspgreekasep` before reporting both. Three variants: `default`, `few_shot_en`, `few_shot_og` |
| `global_piqa_*_ell_grek` | `mrlbenchmarks/global-piqa-*` | MCQ / generative | Physical commonsense, parallel and non-parallel, cloze and generation |
| `xnli_el` | `facebook/xnli` | MCQ | NLI, professionally translated |
| `xquad_el` | `google/xquad` | generative | Extractive QA, professionally translated |
| `arc_challenge_mt_el` | `LumiOpen/arc_challenge_mt` | MCQ | A second MT of ARC-Challenge — useful as a translation-variance check against `ilspgreekarc_challenge` |
| `multiblimp_ell` / `multiblimp_grc` | `jumelet/multiblimp` | MCQ | Minimal-pair grammaticality. `grc` is **Ancient** Greek |

English tasks serve as forgetting guards. The plans run `mmlu`, `arc_challenge`, `hellaswag` and `winogrande` for
every model, `mmlu_generative`, `ifeval` and `gsm8k_cot_zeroshot` for a chat model, and `gsm8k_cot` (8 worked
examples) for a base model; ARC, HellaSwag, WinoGrande and GSM8K are the English counterparts of
`ilspgreekarc_challenge`, `ilspgreekhellaswag`, `ilspgreekwinogrande` (see "Not included, and why" for its filter)
and `ilspgreekmgsm`.

### Greeklish and retention

A Greeklish task has the items, shots, metric and scoring of its Greek task; only the script changes. Run both with
the same prompt format and report three numbers together: the Greek score, the Greeklish score and the retention
(Greeklish ÷ Greek). The spelling is fixed, one Latin spelling per letter, so that a change in score is the change
of script and not spelling noise; `greeklishmmlu_noisy` is the one task with random real-world spellings. How the
data was converted and what was checked is in `lm_eval/tasks/greeklish_fixed/README.md`.

## How to run

```bash
lm-eval --model hf --model_args pretrained=<model>,dtype=bfloat16 \
        --tasks greekmmlu --num_fewshot 5 --batch_size 4 --device cuda:0 \
        --log_samples --seed 1234 --output_path /scratch/out/<model key>/greekmmlu
```

This is the bare call. The driver ([`README.md`](README.md)) builds it from the plan and names the output folder
after the settings (`runs/eval/<model key>/greekmmlu__fs5__raw`), so that runs made by different people land in one
table; a run made by hand is filed the same way with `python -m greekeval.migrate_layout /scratch/out --dst runs/eval`
(see [`GREEK_BENCHMARKS.md`](GREEK_BENCHMARKS.md#output-format)). Always pass `--log_samples`: the generation diagnostic below reads those dumps, and they are the only record of what
the model actually said.

### The two prompt formats

- **Raw few-shot, likelihood** — the setting published Greek numbers use (Meltemi, Llama-Krikri, the Open LLM
  Leaderboard).
- **Chat template** (`--apply_chat_template`, plus `--fewshot_as_multiturn` for few-shot generative tasks) — the
  setting a deployed instruct model actually sees.

**What happens when an instruct model gets a raw prompt: generative tasks read ≈0.** Not because the model is wrong,
but because it emits EOS immediately, the harness records an empty string, and every metric scores that as a failure.
In a check with a published instruct model, most IFEval and MGSM generations came back empty without the template
and the scores were near zero; with the template the model answered normally. A `0.000` on a generative task is
therefore worth checking against the `empty` row of the generation diagnostic before believing it.

### Choosing a protocol: things to weigh

There is no single right answer here, and the trade-offs differ by task type. What is worth thinking about:

**Multiple-choice tasks never generate a token.** Scoring compares the log-likelihood of the supplied options, so an
empty response is impossible and the chat template only changes the surrounding context. Published Greek numbers
(Meltemi, Llama-Krikri, the Open LLM Leaderboard) are raw few-shot likelihood, so raw is the setting that buys
comparability. Applying a template here is defensible if you care about how the model behaves in its deployed form,
but expect it to move the numbers and be explicit that it did.

**Generative tasks are where the choice actually bites.** A model fine-tuned behind a chat template treats a bare
prompt as off-distribution and often emits EOS immediately — the harness records an empty string and every metric
scores it as a failure, so the task reads ~0 for reasons that have nothing to do with ability. The mirror image also
holds: a base checkpoint that never saw a template can be hurt by one. So "run base and fine-tuned through the
identical path" and "run each model in its native format" are in genuine tension for generative tasks.

**The toolkit's rule: each model in its native format, in a plan of its own.** A base model (not instruction- or
chat-tuned) runs `config/plan_base.yaml`: raw prompts only, also when its tokenizer ships a chat template, and also
when it seems to follow that template. Besides the log-likelihood tasks it gets only the generative tasks whose
prompt tells it what to write: extractive question answering, translation, and math word problems with worked
examples. Letter writing, instruction following, free-form answers and 0-shot reasoning are left out for it:
without exemplars or a template those would score the prompt, not the model. An instruction- or chat-tuned model
runs `config/plan_instruct.yaml`: the same log-likelihood lines, and every generative task with its chat
template, some of them again with the think block open. The log-likelihood scores of the two kinds of model
compare directly; a base model's raw generative score and a chat model's chat score are each the model's native
number and were not made through the identical path, so say which is which when you put them side by side.

**An empty response is itself a finding.** Whether a fine-tuned model still answers a bare prompt is part of what
instruction tuning changed, not just an artifact to configure away. The `terminated` and `empty` rows of the
generation diagnostic measure it directly, so a raw-prompt run of the fine-tuned model can be worth keeping as a
data point even when it is not the headline number.

### Few-shot settings

Use the ILSP column in the task table when the point is comparability with their published numbers. `--num_fewshot`
is global, so tasks with different settings need separate invocations.

### Generation diagnostics

MCQ benchmarks rank the log-likelihood of supplied options; the model never generates a token, so they cannot see
whether it stops, answers in Greek, or loops. This reads the sample dumps you already produced:

```bash
python -m greekeval.failure_profile --runs base=runs/eval/<key> sft=runs/eval/<key> \
    --tokenizer <model> [--json profile.json]
```

Reports termination rate, empty rate, language consistency (GlotLID), repetition, mojibake, length sanity, and
IFEval's format-constraint pass rate. It adds no prompts and no labels, so it is a diagnostic, not a benchmark — do
not call it one in a report.

## Gotchas

**Reasoning-style chat templates open a think block by default — close it, or every generative score is wrong.**
Qwen3.5 and K2-Horizon templates end the generation prompt with `<think>\n` / `<ifm|think>\n`, so the model reasons
first and the harness cuts or mis-extracts the answer. Pass
`enable_thinking=false` for Qwen; K2 has no such switch, so the fork adds the model arg
`chat_template_suffix` (e.g. `"</ifm|think>"`) which is appended verbatim after the rendered generation prompt.
Also pass `--gen_kwargs '{"until": ["<turn-end token>"]}'` for chat runs: the Qwen base snapshot has no
`generation_config.json` and its tokenizer eos is `<|endoftext|>`, so generation would otherwise run to the cap,
and task-level newline stops (MGSM, Civics QA) cut multi-line chat answers after the first line. Note the fork
auto-enables `--fewshot_as_multiturn` with a chat template; K2 needs `--fewshot_as_multiturn false` because its
template rejects assistant messages without a `reasoning_content` field.

**`ilsp/ifeval_greek` stores numeric kwargs as floats** (`num_words: 300.0`); the instruction verifiers index with
them. `ilspgreekifeval/utils.py` coerces whole floats to int before `build_description`, otherwise every row raises
`TypeError` — after all generations have already been paid for.


**ROUGE is silently zero for Greek.** `rouge_score`'s tokenizer replaces every character outside `[a-z0-9]` with a
space, so Greek text tokenizes to an empty list and two identical Greek sentences score 0. `ilspgreektruthfulqa_gen`
ships a Unicode tokenizer to fix this; **anything else in lm-eval that scores Greek generation with ROUGE has the same
hole**. BLEU is unaffected (sacrebleu uses `tokenize="intl"`).

**Numbers are protocol-comparable with ILSP, not bit-identical.** Prompts follow their lighteval fork, but their
implementation's mechanical defects were not reproduced (stray indentation from Python triple-quoted strings, a Latin
`A` in `Aπάντηση`, a truncated primer sentence), and lm-eval scores TruthfulQA mc1/mc2 as separate tasks where
lighteval scores them from one combined choice list. A sanity check on one MMLU subject (135 questions, 5-shot,
same model) put the two implementations within one standard error of each other.

**Greek letters are not Latin letters.** `ilspgreekmmlu` and `greekmmlu` both score Greek `Α/Β/Γ/Δ` (U+0391–0394), not
Latin `A/B/C/D` — different tokens with different priors. If you add an MCQ task, match the existing convention or the
comparison between them is contaminated by the label choice.

**`ilspgreekmedicalmcqa` evaluates on `train`.** That is what ILSP's own config does, despite the split names, and it
is what their published number refers to. Swap `test_split` and `fewshot_split` in the yaml if you prefer the held-out
half — and then stop comparing against their number.

**Long few-shot contexts OOM at large batch sizes.** 5-shot MMLU at `--batch_size 16` on a 4B model tried to allocate
37 GiB of logits on a 48 GiB card. Use 4, or `--batch_size auto`.

**Only the IFEval tasks can measure termination** (`ilspgreekifeval`, `greek_ifeval*`), because they are the ones
configured with `until: []`. Everywhere else lm-eval cuts the generation at a stop string.

**A generation cap that is too small scores the tokenizer.** Greek costs some tokenizers two to four times the tokens
of English, so a cap that holds every answer for one model cuts another's. The caps the plans set, and the one
task that keeps a small cap on purpose, are in [`GREEK_BENCHMARKS.md`](GREEK_BENCHMARKS.md#generation-caps); scores
compare only at the same cap, which is why the cap is part of a run's folder name.

**Benchmark data must never enter training.** Re-run the eval blacklist over any synthetic data generated by a strong
model — it can reproduce benchmark items verbatim.

## Not included, and why

- **`ilsp/winogrande_greek`** — *now included as `ilspgreekwinogrande`, filtered* (2026-09-21). The dataset keeps
  `sentence`, `option1` and `option2` in **English**; only `multiple_choice_targets` is Greek, and its two candidates
  are independently machine-translated. Measured over the full validation split: 18.9% of pairs have the whole
  sentence retranslated differently and 0.5% leave a Latin name in one branch only. Both classes are dropped in
  `process_docs` (1,021 of 1,267 rows survive; the few-shot pool is filtered the same way) and the surviving pair is
  scored upstream-`winogrande` style: shared prefix as context, only the differing remainders compared. ILSP's own
  suite has no winogrande task; scores are not comparable to anything computed on the unfiltered pairs.
- **MT-Bench Greek, Arena-Hard Greek** — multi-turn and pairwise judging do not fit lm-eval. The toolkit's judge
  (`greekeval/judge/`) runs them, with ILSP's Greek judge prompts in `ilsp-assets/`.
- **`ilsp/greek_lyceum_mathematics`** — answers are worked solutions, so it needs a scoring decision (judge, or
  extraction from the final line) before it can be a task.
- **ILSP's lighteval fork as a runner** — tested and rejected. It pins `torch<2.5`, which forces transformers down to
  4.46 and makes it unable to load recent model architectures, and it needed six separate fixes before it would run
  once.
  Its Greek IFEval instruction library was worth taking; the rest was a ~20-line prompt function per task.
