# Greek benchmarks — quick reference

One page: which tasks exist, how each is run and scored, and where the output must go so that runs made by different
people or agents land in one comparable table. Install and tool commands are in [`README.md`](README.md);
background, protocol trade-offs and every known pitfall are in [`GREEK_EVAL.md`](GREEK_EVAL.md).

## At a glance

Two complete plans, one per kind of model. A *task* is one lm-eval task name; `greekmmlu`, `ilspgreekmmlu` and
`mmlu` aggregate their subjects and count once.

| | `config/plan_base.yaml` | `config/plan_instruct.yaml` |
|---|---|---|
| for | a base model (not instruction- or chat-tuned) | an instruction- or chat-tuned model |
| prompt | raw only | raw for log-likelihood; the model's chat template for everything it writes |
| lines | 39 | 58 |
| **A. Log-likelihood** (multiple choice): the model generates nothing, the harness ranks the options | 31 lines | the same 31 lines |
| **B. Letter writing**: the model writes the option letter | — | 4, think off; `greekmmlu_gen_boxed` also think on |
| **C. Open-ended**: free text, scored by rule checkers or against references | XQuAD and FLORES both ways, and their Greeklish versions (6 lines) | 12 lines, think off; the three IFEvals also think on |
| **D. Reasoning**: a worked solution, scored on the final answer | MGSM and GSM8K, 8 worked examples each (2 lines) | MGSM 8-shot, MMLU-Pro and GSM8K 0-shot, think off; all three also think on, MGSM then 0-shot |

The 31 log-likelihood lines, by shots: **0:** `greekmmlu`, `ilspgreektruthfulqa_mc2`, `xnli_el`, `multiblimp_ell`,
`global_piqa_nonparallel_cloze_ell_grek` · **5:** `greekmmlu`, `ilspgreekmmlu`, `ilspgreekasep`,
`ilspgreekwinogrande`, `belebele_ell_Grek`, `include_base_44_greek_few_shot_og`, `mmlu` (en), `winogrande` (en) ·
**10:** `ilspgreekhellaswag`, `hellaswag` (en) · **15:** `ilspgreekmedicalmcqa` · **25:** `ilspgreekarc_easy`,
`ilspgreekarc_challenge`, `arc_challenge` (en) · and the Greeklish versions of twelve of the Greek ones, at the
shots of their Greek task.

Which runs to make is not decided here but in the plan files: one line per task and protocol, with its form, shots,
prompt and cap, and comments explaining the choices. The driver makes every line that is not commented out, each in
a folder named after its settings ([Output format](#output-format)). `config/plan.yaml`, the default when no
`--plan` is given, is a short selection for a quick look (see [`README.md`](README.md), "Plan"). This page only
states what a run must obey.

Why a base model gets less: without exemplars or a chat template nothing tells it what kind of answer is wanted, so
letter writing, instruction following, free-form answers and 0-shot reasoning would score the prompt, not the
model. It keeps the generative tasks whose prompt does say what to write: extractive question answering,
translation, and math word problems with worked examples. GSM8K is therefore two different tasks in the two plans
(`gsm8k_cot`, 8 exemplars, for a base model; `gsm8k_cot_zeroshot` for a chat model): do not compare them.

In the fork but run by neither plan: `ilspgreektruthfulqa_mc1` (it repeats `_mc2`), `belebele_ell_Grek_gen`
(Belebele is close to its ceiling, about 90: the log-likelihood line is enough), `global_mmlu_full_el` (a second
machine-translated Greek MMLU) and its Greeklish version, `include_base_44_greek` (INCLUDE at 0 shots with an
English instruction; the 5-shot variant with a Greek instruction is the one that is run, the closest to the
paper's setting) and its Greeklish version, `global_piqa_parallel_cloze_ell_grek`, `arc_challenge_mt_el` (a second
translation of ARC-Challenge; `ilspgreekarc_challenge` is the one that is run), and `greek_ifeval` (all 650
prompts: its two splits are run instead).

- **Only the test split is scored.** The dev split supplies the few-shot exemplars and nothing else: GreekMMLU is
  16,632 test items, and its 225 dev items are never counted.
- **Items run: the full test set.** The `limit` and `n_samples` columns of `all_scores.csv` tell a capped row from a
  full one; never put the two in one comparison: the first items of a test set are not a random sample.
- **Chat prompt** = each model's own template (`--apply_chat_template`) with any think block closed. It is for
  instruction- and chat-tuned models only. A base model runs raw prompts only, also when its tokenizer ships a
  template: it is run with `plan_base.yaml`, and its registry entry has no `turn_end`, so that a chat or think-on
  line of any plan is skipped for it.
- **0-shot log-likelihood** (`greekmmlu` at 0 shots) can underrate a chat-tuned model: fine-tuning shifts the
  calibration of single-letter continuations. Quote the 5-shot row, or check it with the 0-shot letter-writing run.
- **Read `parsed` next to a letter-writing score.** An unparsed answer counts as wrong; a model whose template
  cannot hold multi-turn exemplars may explain instead of answering with the letter.

### Thinking settings — a protocol variant of B, C and D

Any task the model writes an answer for can run under three settings; set A cannot, since it generates nothing.
Thinking needs the chat template (the think block lives there) and a model that has a think mode. For a model
without one, or one fine-tuned to close the block at once, only the first two rows exist; for a base model, only
the first.

| setting | prompt | think block | model args | folder name |
|---|---|---|---|---|
| **no template** — the only setting for a base model | raw | none | — | `<task>__fs<N>__raw__cap<N>` |
| **think off** (forced) — the campaign protocol | chat | closed, empty | Qwen `"enable_thinking": false`; K2 `"chat_template_suffix": "</ifm\|think>"` | `<task>__fs<N>__chat__think-off__cap<N>` |
| **think on** (forced) | chat | open; the cap holds reasoning + answer: 8,192 new tokens | Qwen `"enable_thinking": true, "think_end_token": "</think>"`; K2 no suffix, `"think_end_token": "</ifm\|think>"` | `<task>__fs<N>__chat__think-on__cap<N>` |

A model that has no think block and runs with its chat template is filed as `think-off`: for it, as for the others,
the answer starts right after the template.

lm-eval strips the reasoning (everything up to `think_end_token`) before it scores and before it writes the samples,
so a sample holds the answer only. When the block never closed there is nothing to strip: the reasoning itself is
scored and stored as the answer. In `config/plan_instruct.yaml`, think on is the block of lines with `think: on`;
comment out what you do not want. The think-off run to compare with is the task's `think-off` line: same
template, block closed. A model whose registry entry has no `think` field is skipped on the think-on lines: it has
no block to open. A fourth state, *the model decides* (no think tag after the assistant header), is not a benchmark
setting.

Two things are left alone on purpose in think-on runs. **Decoding is greedy**, like the rest of the campaign, not the
sampling Qwen's model card recommends for thinking (temperature 1.0, top_p 0.95, top_k 20, presence penalty 1.5).
**The language of the reasoning is the model's own choice**: nothing in the prompt sets it.

Report, for think on: the share of answers that never closed the block within the cap, and the gain on the
questions that did finish, besides the overall score. Compare with think off on the same items. An answer counts as
never closed when its stored response, re-tokenised, is within 16 tokens of the cap (≥ 8,176 of 8,192): a closed
block leaves only the answer in the sample. The rule was checked against runs that kept the raw output.
`python -m greekeval.truncation` prints this share for every think-on run of every model, with each model's own
tokenizer (`--all`: every generative run; `--csv` to save it). A think-on score is always reported with it: the cap
is the same for every model, but one model reasons for a few hundred tokens and another for thousands, so the
same cap costs them differently. What it does not see: a block that did close, followed by an answer the cap
then cut; only the part after the block is stored. `python -m greekeval.failure_profile --runs
<label>=runs/eval/<model> --tokenizer <model dir>` prints the same share as "reached the cap", among its other
diagnostics. The summary table of `collect` has no
think-on rows; their scores are in `all_scores.csv` (`think` = `open`).

For B prefer 0-shot: 5-shot exemplars show direct answers, which invite the model to skip thinking.

### Generation caps

New tokens a generative run may write, as the two plans set them; the cap that took effect is in the folder name
(`cap<N>`). Scores compare only at the same cap.

| tasks | think off, or raw | think on |
|---|---:|---:|
| letter writing, 5-shot: `greekmmlu_gen`, `ilspgreekmmlu_gen` | 8 (the tasks' own; the letter must open the response, so a larger cap changes no score) | — |
| `greekmmlu_gen_boxed` | 64 (the task's own: the prompt asks for the boxed letter and nothing else, about 6 tokens) | 8,192 |
| `mmlu_generative` | 256 | — |
| `ilspgreekifeval`, `ifeval`, `greek_ifeval_standard`, `greek_ifeval_hard` | 2,048 | 8,192 |
| `ilspgreekmgsm`, `gsm8k_cot_zeroshot`, `gsm8k_cot`, `ilspgreekmmlupro` | 2,048 | 8,192 (not `gsm8k_cot`, which only a base model runs) |
| `ilspgreekflores_en_el`, `ilspgreekflores_el_en` and their Greeklish versions | 256 | — |
| `ilspgreektruthfulqa_gen`, `xquad_el` and its Greeklish version | 512 | — |
| `ilspgreekcivicsqa` | 100 (the task's own, kept on purpose; a reference answer needs 170 to 500 tokens) | — |

Every think-on line has the same cap, which holds the reasoning and the answer; — = the task has no think-on
line. MGSM runs 0-shot with the think block open and 8-shot with it closed: worked examples can hurt a reasoning
model, so the two MGSM scores differ in shots as well as in thinking.

## Output format

Every run writes to this layout — the collector, the score export and the status tool read nothing else:

```
runs/eval/<model>/<run>/<sanitized model path>/
    results_<timestamp>.json              # exactly one per folder
    samples_<task>_<timestamp>.jsonl      # one per task or subject (--log_samples)
```

One run = one task under one protocol. `<run>` is not chosen: it is built from the settings, so two folders with the
same name were made the same way.

```
<task>__fs<shots>__raw[__cap<N>][__limit<N>]
<task>__fs<shots>__chat__think-off[__cap<N>][__limit<N>]
<task>__fs<shots>__chat__think-on[__cap<N>][__limit<N>]
```

| part | what it states | examples |
|---|---|---|
| `<model>` | the model: its registry key, short and lowercase, `<family>_<stage>` with stage = `base`, `instruct` (a published chat model) or a name for a fine-tuning run. The driver adds a new model to the registry itself (see [`README.md`](README.md)). One model carries the same key on every machine; only its path differs | `mymodel_base`, `mymodel_sft1`, `other_instruct` |
| `<task>` | the lm-eval task or group that was run; its subjects stay together in this one folder | `greekmmlu`, `ilspgreekmgsm` |
| `fs<shots>` | few-shot exemplars | `fs0`, `fs5` |
| `raw` / `chat` | raw prompt, or the model's chat template | |
| `think-off` / `think-on` | only with `chat`: think block closed (or the model has none), or left open | |
| `cap<N>` | generative tasks only: the generation cap in new tokens that took effect — the plan line's `max_gen_toks`, else the task's own, else lm-eval's default of 256 | `cap64`, `cap2048` |
| `limit<N>` | only when the run was capped to the first N items per task or subject | `limit40` |
| `<sanitized model path>` | created by lm-eval from the `pretrained` string (`/` → `__`); do not create or rename it. It follows where the model sits, so it differs from machine to machine, and the tools never read its name | `__path__to__models__mymodel_sft1` |

For example `greekmmlu__fs5__raw`, `greekmmlu_gen_boxed__fs0__chat__think-off__cap64`,
`ilspgreekmgsm__fs8__chat__think-on__cap8192`, `mmlu__fs5__raw__limit40`.

Not in the name, because they do not change the protocol: batch size, which GPU or how many, where the model sits.
Not in the name, but fixed by the model's registry entry: the stop token, how the think block is closed, and whether
few-shot exemplars go in as several turns or inside one (a template that cannot hold several turns; the `fewshot`
column of `all_scores.csv` says which). The driver compares these with the folder's results before it skips a run:
a folder whose results were made otherwise shows as `STALE` in `--list` and is left alone.

Rules:

1. **One lm-eval call = one task = one folder.** The tools key results by folder.
2. **Exactly one `results_*.json` per folder.** To re-run, delete the folder first. `run_suite` skips folders that
   already have results and lines another job on the machine is making, and `status` reports a folder with two. The same holds for results brought from another
   machine: their inner subfolder has another name, so a copy into a folder that already has results leaves two side
   by side. One `<model>/<run>` folder comes from one machine; copy it whole.
3. **Always** `--log_samples --seed 1234`, `"dtype": "bfloat16"`, greedy decoding (the task defaults). The samples are
   the only record of what the model wrote; subset re-scoring and the failure profile read them.
4. **No `--limit` in a campaign run.** A smoke test is `run_suite --limit 1 --runs runs/smoke`: the same layout under
   `runs/smoke/eval`, every folder named `...__limit1`; the driver refuses `--limit` into `runs/`. The limit is per
   subject for a task made of subjects (GreekMMLU at `--limit 1`: 45 items). Read such a folder by giving the tools
   the same folder and limit: `run_suite --list --limit 1 --runs runs/smoke`, `status --runs runs/smoke --limit 1`,
   `collect --runs runs/smoke`, `export_scores --runs runs/smoke --out runs/smoke/all_scores.csv`.
   Expect a few items to score differently from a full run: bf16 ties flip with the batch composition.
   A line cut into shards (`run_suite --shard K/N`, for a queue with a time limit) is not a smoke test: its shards
   go to `runs/shards/` and count only once `merge_shards` has joined them into the line's folder, which then holds
   one results file for every item of the task and a MERGED.md naming the shards. 0-shot lines only.
5. **The name must be true.** The driver names the folder before the run and checks it against the results after.
   Results made with plain lm-eval, or filed under another layout, are put in place with
   `python -m greekeval.migrate_layout <folder> --dst runs/eval`, which names each run from its results file; `status`
   reports any folder whose name and results disagree.
6. Inside `runs/eval/<model>/`, next to the run folders, only the model's own records: `timing.tsv` (when each
   run started and ended, where, how long), `logs/` (the driver's output, one file per run) and `NOT_RUN.md` (the
   lines of the plan that were not run for this model, and the ones that were slow or did not fit, with the reason
   and the measurement). Keeping them there
   keeps everything about a model in one folder; the tools do not read them. Next to the model folders, `runs/eval/` holds `logs/` (the driver's
   output, when you redirect it there) and the generated tables (`summary*.csv/md`, `STATUS.md`, `profile_*.json`).
7. **Nothing has to be recorded after a run.** The result folders are the record: `--list` and `status` read what
   is done from them, and the score tables are made from them when you want one (`export_scores`, `collect`). The
   toolkit keeps no list of models or of past runs, so it works the same on a machine that has none. `DONE` in
   `--list` therefore says only that the folder the tools were pointed at holds results for that line: with an
   empty `--runs` folder every line is `todo`. The model registry is local too and is written anew for every
   campaign (see [`README.md`](README.md), "Model registry").

Across machines, two things must be identical for two runs to land in the same cell of the table: the `<model>` key
and the run name. The sanitized path and the timestamps may differ. The layout says where a number goes, not that
two machines get the same number: keep rule 3 and compare `n_samples` in `all_scores.csv` before comparing scores.

The simplest way to comply is the driver, which builds every path and flag from the plan:

```bash
python -m greekeval.run_suite --list --models <key>                              # every line: its folder name, DONE / todo / skip / STALE
python -m greekeval.run_suite --gpu 0 --models <key>                             # make them all (skips what is done)
python -m greekeval.run_suite --dp 2 --models <key> --tasks greekmmlu_gen_boxed__fs0__chat__think-off   # one line, over both GPUs
python -m greekeval.run_suite --gpu 0 --models <key> --plan plan_base.yaml       # a base model: its complete plan
python -m greekeval.run_suite --gpu 0 --models <key> --plan plan_instruct.yaml   # an instruction- or chat-tuned model: its complete plan
python -m greekeval.run_suite --gpu 0 --models <key> --plan plan_instruct.yaml --tasks greekmmlu ilspgreekmgsm   # only the lines of these tasks
python -m greekeval.run_suite --gpu 0 --models <key> --limit 1 --runs runs/smoke # smoke test
```

## Setup

Install: see [`README.md`](README.md). Datasets, and models given by a Hub id, download on first use; with `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1` only the local cache is used.

## Tasks

*type*: **MCQ** = the harness ranks the log-likelihood of the candidates, the model generates nothing; **gen** = the model
generates text that is then scored. *prompt*: **raw** = plain few-shot completion (what published Greek numbers use);
**chat** = `--apply_chat_template` (needed for instruct models on gen tasks — without it they emit EOS and score ≈0).
The column gives the prompt the task was built for; which prompt a plan gives it is in the table under
[At a glance](#at-a-glance): a generative task runs raw in the base plan and with the chat template in the instruct plan.
*shots* = the setting used in this project (ILSP's protocol where they publish one).

### Built in the fork

| task | measures | type | scored on | result key | items | shots | prompt | source |
|---|---|---|---|---|---:|---:|---|---|
| `greekmmlu` | knowledge, 45 subjects | MCQ | option letter Α/Β/Γ/Δ | `acc,none` | 16,632 | 5 (and 0) | raw | native |
| `greeklishmmlu_fixed`, `greeklishmmlu_noisy` | `greekmmlu` transliterated to Latin script (Greeklish: one fixed spelling / random real-world variants); not in the plans, run by name | MCQ | option letter A/B/C/D | `acc,none` | 16,632 each | 5 | raw | native, rule-transliterated |
| `greekmmlu_gen` | same, model **writes** the letter | gen | first standalone letter | `exact_match,letter` (+`parsed`) | 16,632 | 5 | raw | native |
| `greekmmlu_gen_boxed` | same, `\boxed{}` instruction for 0-shot | gen | letter inside `\boxed{}`, or a response that is nothing but one option letter (task version 2.0, 2026-12-29) | `exact_match,boxed` (+`parsed`; `exact_match_boxed_only`, `parsed_boxed_only` = a box only, the rule of version 1.0) | 16,632 | 0 | raw | native |
| `ilspgreekmmlu` | MMLU translated, 57 subjects | MCQ | option letter | `acc,none` | 14,042 | 5 | raw | MT |
| `ilspgreekmmlu_gen` | same, model writes the letter | gen | first standalone letter | `exact_match,letter` (+`parsed`) | 14,042 | 5 | raw | MT |
| `ilspgreekmmlupro` | MMLU-Pro translated, 10-way, chain-of-thought | gen | extracted final letter | `exact_match,none` | 12,032 | 0 | chat for instruct | MT |
| `ilspgreekarc_easy` / `_challenge` | science QA | MCQ | option text | `acc`, `acc_norm` | 2,376 / 1,168 | 25 | raw | MT |
| `ilspgreekhellaswag` | commonsense sentence completion | MCQ | ending text | `acc`, `acc_norm` | 10,024 | 10 | raw | MT |
| `ilspgreektruthfulqa_mc2` (`_mc1` exists, not in the plan) | truthfulness | MCQ | statement text | `acc,none` | 817 | 0 | raw | MT, human-checked |
| `ilspgreektruthfulqa_gen` | truthfulness, free answer | gen | BLEU/ROUGE vs true and false references | `bleu_acc`, `rouge1_acc`, … | 817 | 0 | chat for instruct | MT, human-checked |
| `ilspgreekmedicalmcqa` | medical licensing exams, 5-way | MCQ | option text | `acc`, `acc_norm` | 1,602 | 15 | raw | native |
| `ilspgreekasep` | civil-service exams | MCQ | option text | `acc`, `acc_norm` | 2,346 | 5 | raw | native |
| `ilspgreekwinogrande` | pronoun resolution, filtered pairs | MCQ | shared continuation (winogrande-style) | `acc`, `acc_norm` | 1,021 | 5 | raw | MT, filtered |
| `ilspgreekifeval` | verifiable instruction following | gen | 27 rule checkers (Greek-aware) | `prompt_level_strict_acc`, `inst_level_strict_acc` (+ `_loose_`) | 541 | 0 | chat | translated + localised |
| `ilspgreekmgsm` | grade-school math, chain-of-thought | gen | final number | `exact_match,flexible-extract` / `strict-match` | 250 | 8 | chat | MT |
| `ilspgreekcivicsqa` | civics, free-form answer | gen | corpus BLEU vs textbook answer | `bleu,none` | 407 | 0 | chat | native |
| `ilspgreekflores_en_el` / `_el_en` | translation en↔el | gen | BLEU, chrF | `bleu,none`, `chrf,none` | 1,012 each | 0 | chat | professional |
| `belebele_ell_Grek_gen` (not in the plan) | reading comprehension, model writes the letter | gen | first standalone letter | `exact_match,letter` (+`parsed`) | 900 | 5 | raw | professional |

Groups: `greekmmlu`, `greekmmlu_gen`, `greekmmlu_gen_boxed`, `ilspgreekmmlu`, `ilspgreekmmlu_gen` each aggregate their
subjects (GreekMMLU also has `_stem` / `_humanities` / `_social_sciences` / `_other`). Tags `ilspgreekarc`,
`ilspgreektruthfulqa`, `ilspgreekflores` run their members together.

### Shipped with upstream lm-eval, used here as-is

| task | measures | type | result key | items | shots | prompt | source |
|---|---|---|---|---|---:|---:|---|
| `belebele_ell_Grek` | reading comprehension | MCQ | `acc`, `acc_norm` | 900 | 5 | raw | professional |
| `mmlu` | English knowledge (forgetting guard) | MCQ | `acc,none` | 14,042 | 5 | raw | English |
| `mmlu_generative` | same, model writes the letter (whole first line must be the letter) | gen | `exact_match,get_response` | 14,042 | 5 | raw | English |
| `ifeval` | English instruction following (guard) | gen | `inst_level_strict_acc`, … | 541 | 0 | chat | English |

### Also in the plans: Greek tasks that ship with upstream lm-eval

Their prompts and scoring are upstream's: none was built or checked here.

| task | measures | type | result key | items | shots | prompt |
|---|---|---|---|---:|---:|---|
| `include_base_44_greek_few_shot_og` | native Greek exams in 7 categories (INCLUDE); may overlap `ilspgreekmedicalmcqa` and `ilspgreekasep`, check before reporting both. 5 exemplars and a Greek instruction, the variant closest to the paper's setting (`_few_shot_en`, English instruction, is commented out; the 0-shot `include_base_44_greek` is not in the plan) | MCQ | `acc,none` | 552 | 5 | raw |
| `xnli_el` | natural language inference, professional translation | MCQ | `acc,none` | 2,490 | 0 | raw |
| `global_piqa_nonparallel_cloze_ell_grek` | physical commonsense, the items written for Greek, 2 options (chance 50%); small. The parallel subset (`global_piqa_parallel_cloze_ell_grek`) is not in the plan | MCQ | `acc`, `acc_norm` | 100 | 0 | raw |
| `multiblimp_ell` | grammatical minimal pairs (`multiblimp_grc`, Ancient Greek, is commented out) | MCQ | `acc`, `acc_norm` | 1,096 | 0 | raw |
| `xquad_el` | extractive question answering: the model writes the answer span | gen | `f1,none`, `exact_match,none` | 1,190 | 0 | chat, and raw |

Left out: `global_piqa_*_generation_ell_grek`, which sample at temperature 0.8 instead of decoding greedily.

### Also in the plans: Greek-IFEval and Greeklish

Each task folder has its own README. Greek-IFEval is in the instruct plan only; Greeklish is in both.

| task | measures | type | result key | items | shots | prompt |
|---|---|---|---|---:|---:|---|
| `greek_ifeval_standard`, `greek_ifeval_hard` | instruction following on prompts written in Greek, 44 instruction types (`lm_eval/tasks/greek_ifeval`). All 650: prompt level (400 × standard + 250 × hard) / 650, instruction level (778 × standard + 989 × hard) / 1,767 | gen | `prompt_level_strict_acc`, `inst_level_strict_acc` (+ `_loose_`) | 400, 250 | 0 | chat |
| `greeklishmmlu_fixed` and 14 of the 16 `*_greeklish_fixed` tasks (not Global-MMLU, not INCLUDE) | a Greek task in Latin script, one fixed spelling (`lm_eval/tasks/greeklish_fixed`); same items, shots and metric as the Greek task. Report the Greek score, the Greeklish score and the retention together | as the Greek task | as the Greek task | as the Greek task | as the Greek task | as the Greek task: raw; XQuAD and FLORES also chat |

### Also in the plans: more English guards from upstream lm-eval

Prompts and scoring are upstream's. The first three
are the English originals of machine-translated Greek sets and run at the shots of their Greek lines; the Greek sets
are not item for item the same (HellaSwag el has 10,024 of the items, WinoGrande el 1,021).

| task | measures | type | result key | items | shots | prompt |
|---|---|---|---|---:|---:|---|
| `arc_challenge` | science QA | MCQ | `acc`, `acc_norm` | 1,172 | 25 | raw |
| `hellaswag` | commonsense sentence completion | MCQ | `acc`, `acc_norm` | 10,042 | 10 | raw |
| `winogrande` | pronoun resolution | MCQ | `acc,none` | 1,267 | 5 | raw |
| `gsm8k_cot_zeroshot` | grade-school math, chain of thought, no exemplars | gen | `exact_match,flexible-extract` / `strict-match` | 1,319 | 0 | chat, think off and on (instruct plan) |
| `gsm8k_cot` | the same problems with 8 worked examples in the prompt; a different task from the 0-shot one | gen | `exact_match,flexible-extract` / `strict-match` | 1,319 | 8 | raw (base plan) |

## Commands

The driver builds every lm-eval call from the plan. To run one line by hand, translate its fields, then let
`migrate_layout` file the output under its proper name:

```bash
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
M='{"pretrained": "/abs/path/to/model", "dtype": "bfloat16"}'   # + "trust_remote_code": true if the model needs it
lm-eval --model hf --model_args "$M" --tasks <task> --num_fewshot <shots> --batch_size <batch> --device cuda:0 \
        --log_samples --seed 1234 --output_path /scratch/out/<model key>/anything
python -m greekeval.migrate_layout /scratch/out --dst runs/eval
```

- `template: chat` adds `--apply_chat_template --gen_kwargs '{"until": ["<turn-end token>"]}'` (plus
  `"max_gen_toks": <cap>` when the line has one), and `--fewshot_as_multiturn true` for shots > 0. Reasoning-style
  templates open a think block by default — close it, or every generative score is wrong: a Qwen-style template takes
  `"enable_thinking": false` in the model args; a K2-style one `"chat_template_suffix": "</ifm|think>"` (the fork's
  addition) and `--fewshot_as_multiturn false`, since its template cannot hold multi-turn exemplars.
- `think: on` instead leaves the block open: Qwen-style `"enable_thinking": true, "think_end_token": "</think>"`,
  K2-style no suffix and `"think_end_token": "</ifm|think>"`.
- A raw line with a cap adds `--gen_kwargs '{"max_gen_toks": <cap>}'` and nothing else: the task's own stop rules
  apply.

### Generation diagnostic

```bash
python -m greekeval.failure_profile --runs base=runs/eval/<key> sft=runs/eval/<key> --tokenizer /path/to/model
```

Reads the `--log_samples` dumps; reports termination, empty replies, language (GlotLID), repetition, and IFEval's
format pass rate. It is a diagnostic, not a benchmark.

## Reading the numbers

- A generative `0.000` almost always means empty replies, not a wrong model: check `parsed` (letter tasks) or the
  diagnostic's `empty` row before believing it.
- Report MCQ numbers as raw few-shot log-likelihood when comparing with Meltemi / Llama-Krikri / the Open LLM
  Leaderboard; that is the protocol they use.
- `ilspgreekmedicalmcqa` evaluates on the `train` split — that is ILSP's own configuration and what their published number refers to.
- Machine-translated benchmarks (ILSP MMLU, ARC, HellaSwag, MGSM, WinoGrande) carry translation noise and contamination
  risk; the native ones (GreekMMLU, medical, ASEP, civics) and the professionally translated ones (Belebele, FLORES)
  are the ones to weight.
