# Greek evaluation toolkit

The lm-eval fork with the Greek tasks, and the tools that run a campaign with it, in one repository. It is an
evaluation tool and nothing else: it holds no model list and no results, and it remembers nothing between runs.

- **The model list is not part of the toolkit.** `config/models.yaml` is a local, git-ignored file. Write it anew
  for every campaign (the driver does it when you give it a model): do not carry one over from another campaign or
  another machine, and check each entry it writes (see "Model registry").
- **Results are not part of the toolkit either.** They go to the project folder you name in that file. `DONE`,
  `todo` and the score tables are read from that folder each time a tool runs; point the tools at an empty folder
  (`project_root`, or `--runs`) and every line is to do.

## Quick start

```bash
pip install -e lm-eval-adapted/lm-evaluation-harness && pip install langdetect immutabledict
python -c "import nltk; nltk.download('punkt_tab')" && pip install -e . --no-deps --no-build-isolation

python -m greekeval.run_suite --gpu 0 --models some-org/some-model --limit 1 --runs runs/smoke   # a smoke test first
python -m greekeval.run_suite --gpu 0 --models some-org/some-model --plan plan_instruct.yaml      # a chat model: the complete plan (a base model: --plan plan_base.yaml)
python -m greekeval.export_scores                                                                 # when you want a table: every score -> reports/eval_results/all_scores.csv
```

The model can be a Hugging Face Hub id or a local directory. The first run downloads it, writes its entry into
`config/models.yaml` and prints how each setting was derived; check them once (see "Model registry"). What runs is
the uncommented lines of the plan file: `plan_instruct.yaml` for an instruction- or chat-tuned model,
`plan_base.yaml` for a base model (see "Plan"; without `--plan` it is `config/plan.yaml`, a short selection;
`--list` shows what a call would make without running it). Each run lands in its own folder under
`runs/eval/<model>/`, named after its settings (see "Output format"). Those folders are the record: nothing else
has to be updated after a run, and the tools need no earlier results to work. With a model that has a thinking mode
the smoke test takes ten minutes or more, because the think-on line reasons at length on every question; add
`--tasks greekmmlu_gen_boxed__fs0__chat__think-off` for a check that takes a minute.

## Docs

| doc | read it for |
|---|---|
| this page | quick start, what is here, install, the model registry, the plan, GPUs, tool commands, paths |
| [`GREEK_BENCHMARKS.md`](GREEK_BENCHMARKS.md) | the rules: every task and what it measures, the output format and folder names, the thinking settings, how a plan line maps to lm-eval flags. Which runs are made is in the plan files, not there |
| [`GREEK_EVAL.md`](GREEK_EVAL.md) ([中文](GREEK_EVAL.zh.md)) | the background: task sources, protocol trade-offs, known pitfalls, what is not included and why |

## What is here

| path | what it is |
|---|---|
| `lm-eval-adapted/lm-evaluation-harness/` | lm-evaluation-harness with the Greek tasks added (`lm_eval/tasks/ilspgreek*`, `greekmmlu*`, `belebele_gen`, `greek_ifeval`, `greeklish_fixed`, `greeklishmmlu_*`) and a few fixes for reasoning-style chat templates; a plain subfolder of this repository. Each Greek task directory has a README on how it differs from its reference implementation |
| `greekeval/run_suite.py` | campaign driver: every model × every line of the plan, resumable |
| `config/plan_base.yaml`, `config/plan_instruct.yaml`, `config/plan.yaml`, `greekeval/plan.py` | the plans: one line per task and protocol; comment out what you do not want (see "Plan"). `plan_base.yaml` is everything a base model runs, `plan_instruct.yaml` everything an instruction- or chat-tuned model runs; `plan.yaml`, the default, is a short selection. `plan.py` loads them and builds the folder name of every run |
| `greekeval/migrate_layout.py` | files results made elsewhere (plain lm-eval, an older layout) under their proper folder names |
| `config/models.yaml` | your model registry; git-ignored, written by the driver or `add_model` (see "Model registry") |
| `config/models.example.yaml` | every registry field, documented, with example entries |
| `greekeval/models.py`, `add_model.py` | load the registry; derive a new model's entry from its files |
| `greekeval/hub.py` | resolves a model path: a local directory, or a Hub id fetched into the HF cache |
| `greekeval/collect.py`, `export_scores.py` | `export_scores`: the long table of every score of every run (`all_scores.csv`), whatever the task. `collect`: a headline table (`summary*.csv/md`) with one row per task and protocol of the two complete plans, think off and raw; think-on scores are in `all_scores.csv` only. Its rows are a list in `collect.py`: a task added to a plan needs a row there to show up |
| `greekeval/rescore_boxed.py` | scores finished `greekmmlu_gen_boxed` runs again with the task's current answer rule, from their samples; prints old and new, writes nothing into the runs |
| `greekeval/status.py` | what is done and what is running, read off the filesystem and `/proc` |
| `greekeval/failure_profile.py` | generation diagnostics over the logged samples (empty, wrong language, loops, truncation) |
| `greekeval/merge_shards.py` | joins the shards of a line (`run_suite --shard K/N`) into one run of the whole task: checks that every shard is there with the same settings and exactly its own items (each item's stored document against the task's), then recomputes every score and its standard error from the per-item scores; writes MERGED.md next to the results |
| `greekeval/truncation.py` | the truncation rate of every think-on run, per model and task: the share of answers whose reasoning ran into the cap. Report it with every think-on score |
| `greekeval/judge/` | LLM judge: `prepare` (prompt sets), `generate` (collect answers), `judge` (score them) |
| `greekeval/verify_model_dir.py` | checks a local model directory is complete before GPU hours are spent on it |
| `greekeval/paths.py` | how every path is resolved (see "Paths") |
| `greekeval/langid.py`, `templates.py`, `log.py` | small helpers (language ID, chat-message preparation, logging) |
| `ilsp-assets/` | ILSP's Greek MT-Bench judge prompts |

## Install

```bash
pip install -e lm-eval-adapted/lm-evaluation-harness                         # the fork; adds ~28 packages, touches no torch/transformers pin
pip install langdetect immutabledict                                          # ilspgreekifeval
python -c "import nltk; nltk.download('punkt_tab')"                           # Greek sentence splitting, ~11 MB
pip install -e . --no-deps --no-build-isolation                               # this toolkit, from the repository root
```

`greekeval` declares no dependencies and uses what the environment already has (torch, transformers, pyyaml,
pyarrow, tokenizers, huggingface_hub, fasttext; `anthropic` or `openai` only for a real judge run). `ilspgreektruthfulqa_gen` needs
`sacrebleu` and `rouge_score`, which the fork's install brings. Datasets download from the Hub on first use, and so
does a model given by its Hub id (see "Model registry"). To forbid any download, run with
`HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1`: only the local HF cache is used then.

## Model registry

`config/models.yaml` lists the models by key; the key is what `--models` takes, the name of the model's output
folder and the column of every score table (columns follow the order of the file). It is git-ignored: it holds local
paths and model names. `$GREEKEVAL_MODELS` points the tools at another file.

**Regenerate it for every campaign.** The file is not shipped and is not a record of anything: start a campaign
without one (or with an empty one) and let the driver or `add_model` write an entry for each model you evaluate.
An entry is derived from the model's files as they are at that moment, and the two things it cannot derive (below)
have to be decided for each model again.

**Adding a model.** Give the driver the model instead of a key: `--models org/name`, `org/name@revision`,
`/path/to/model`, or `mykey=<model>` to choose the key (the default key is the model's name in lowercase with every
other character turned into `_`). Before the first run it
derives the entry from the model's config, tokenizer and chat template, prints each field with the evidence it came
from, and appends it to the file; a model that already has an entry is recognised and its key reused.
`python -m greekeval.add_model <model> [--key K] [--revision R] [--dry-run]` does the same step on its own. Two things
it cannot know: a key that says what the model is (`<family>_<stage>`, e.g. `mymodel_base`), and whether the model
is a base model.

**A base model runs raw prompts only.** A base model (not instruction- or chat-tuned) gets no chat template here,
also when its tokenizer ships one: its entry has no `turn_end` and no `think`. The driver runs the chat lines for
any model whose entry has a `turn_end` and the think-on lines for any with a `think`, and `add_model` writes both
whenever the tokenizer has a template, so for a base model delete the two fields from the entry it wrote (with a
comment saying why). The model then shows `skip` on every chat and think-on line and is read from the plan's raw
lines (the ones without `template: chat`); the judge generator refuses it. The default plan's two lines are chat
lines: for a base model use `--plan plan_base.yaml`. `collect`, `export_scores` and `status` leave out any chat-template
result folder of a model without `turn_end`.

**What an entry holds** (all fields in `config/models.example.yaml`): `path`, a local directory or a Hub id, with
`revision`, the Hub commit the entry is pinned to (`add_model` writes the commit `main` pointed at when the model
was added; delete the field to follow `main`, which can move); `turn_end`, where a chat
answer stops (absent = raw prompts only, the plan's chat lines are skipped: a base model, or no chat template); `think`, how the think block is closed;
`trust_remote_code`; `mcq_batch`; `parallelize` (see "GPUs"); `judge_max_new`. The file also names your
`project_root` (see "Paths").

**Hub models** are downloaded once, before their first run, into the HF cache (`$HF_HOME`). Gated models need their
terms accepted on the Hub page and `hf auth login` (or `HF_TOKEN`). A model that ships its own Python code
(`trust_remote_code`) runs that code on your machine: look at it first. With `HF_HUB_OFFLINE=1` nothing is
downloaded, and a model that is already in the cache runs from it.

**On another machine** keep the keys and change only the paths: the key is what makes results from two machines land
in the same folder and the same table column.

## Plan

What gets run is not decided on the command line but in a plan file, one line per task and protocol, with its shots,
batch and cap. Comment out the lines you do not want; the driver makes the rest for the models you name and skips a
run whose folder already has results. The header of each file explains every field. There are seven:

| file | what it holds | run it with |
|---|---|---|
| `config/plan_base.yaml` | **everything a base model runs**: raw prompts only. Every multiple-choice task by log-likelihood (Greek, the English guards, Greeklish), and the generative tasks whose prompt tells a base model what to write: XQuAD, FLORES both ways, MGSM and GSM8K with 8 worked examples each, and the Greeklish XQuAD and FLORES. No letter writing, no instruction following, no free-form answers, no 0-shot reasoning. 39 lines | `--plan plan_base.yaml` |
| `config/plan_instruct.yaml` | **everything an instruction- or chat-tuned model runs**: the same log-likelihood lines as the base plan (so the two kinds of model compare directly there), every generative task with the chat template and the think block closed (letter writing, the three IFEvals, Civics, FLORES, TruthfulQA, XQuAD, MGSM, MMLU-Pro, GSM8K 0-shot, the Greeklish XQuAD and FLORES), and eight of them again with the think block open. No raw-completion lines for generative tasks. 58 lines | `--plan plan_instruct.yaml` |
| `config/plan_base_greek.yaml`, `config/plan_instruct_greek.yaml` | **the complete plans, Greek only**: every line of `plan_base.yaml` (34 of 39) and `plan_instruct.yaml` (49 of 58, 55 of them active) that is about Greek: the Greek tasks, their Greeklish versions and the FLORES translation to and from Greek and Greeklish, with the same settings. Left out: the English guards (lines marked `# English`). In the instruct file the two MMLU-Pro lines and GreekMMLU boxed with the think block open are commented out, so 46 lines run | `--plan plan_base_greek.yaml`, `--plan plan_instruct_greek.yaml` |
| `config/plan_greek_costly.yaml` | **the costly Greek lines** the other plans keep commented out: MMLU-Pro (think block closed and open) and GreekMMLU boxed with the think block open, each with the settings of its line in `plan_instruct.yaml`. Nothing runs for a base model; a chat model without a think block runs MMLU-Pro only. Measured costs and how to cut MMLU-Pro into shards are in the file | `--plan plan_greek_costly.yaml` |
| `config/plan_base_lite.yaml`, `config/plan_instruct_lite.yaml` | **the short versions** of the two complete plans: 18 and 28 of their lines (27 active), with the same settings, so a run made under a short plan counts under the complete one. The 18 lines of the base version (GreekMMLU at 0 and 5 shots, ILSP MMLU, ASEP, medical, ARC-Challenge, Belebele, INCLUDE, FLORES both ways, English MMLU and ARC-Challenge, and Greeklish for five of them) open the instruct version, which adds what only a chat model is given: GreekMMLU with the answer written out, the three IFEvals, MGSM, GSM8K, and three of them with the think block open (MMLU-Pro is in the file, commented out: it takes longer than the rest together) | `--plan plan_base_lite.yaml`, `--plan plan_instruct_lite.yaml` |
| `config/plan.yaml` | **the default: a short selection** for a quick look at a chat model. Switched on as shipped: GreekMMLU 0-shot with the answer written out, think block closed (the think-open line is commented out: not run for any model, about 65 to 80 H100-hours for a 4B thinking model); more lines are in the file, commented out | nothing: it is the default |

Pass the same `--plan` to `--list`, `status` and the driver. The files are independent: switching a line on
or off in one needs no change in the others. The two complete plans share their log-likelihood lines, and a line
that is in both makes the same folder, so a run made under one counts under the other.

A line has no name: its output folder is named after its settings, e.g. `greekmmlu__fs5__raw` or
`ilspgreekmgsm__fs8__chat__think-off__cap2048` (see "Output format"). `--list` prints the folder of every line.
`--tasks` narrows one call: a task name selects all the lines of that task, a folder name or its beginning
(`greekmmlu_gen_boxed__fs0__chat__think-off`) selects fewer. It selects among the lines that are switched on: to run
a line that is commented out, uncomment it.
`--plan <file>` reads another file: a path, or the name of a file in `config/`.

**A line that is in a plan but commented out** (a larger cap, another task): uncomment it there.
**A one-off variant** that is in neither file (another cap, another shot count, for one model) goes in a plan file of its own, e.g.
`config/plan_mgsm_cap4096.yaml` with the one changed line, run with `--plan`. The shipped plans stay as they are,
and the variant cannot overwrite the normal run: its settings differ, so its folder does (`...__cap4096` next to
`...__cap2048`). Pass the same `--plan` to `--list` to see it; `status` counts it under "other runs".

## GPUs

| the model | how to run it | speed |
|---|---|---|
| fits on one GPU | `--gpu N`: one card | 1x |
| fits on one GPU, several free | `--dp 2`: a full copy on each of GPUs 0 and 1, the items split between them; one results file as usual | ~2x |
| one line too long for one job (a 2-hour queue, say) | `--shard K/N` in N jobs: each runs the items i with i % N == K-1 into `<runs>/shards/`, then `merge_shards` joins them into the line's folder under `eval/`. 0-shot lines only | N jobs side by side |
| does not fit on one GPU | `parallelize: true` in its registry entry: its layers are split across every visible GPU (restrict them with `CUDA_VISIBLE_DEVICES`); cannot be combined with `--dp` | ~1x: the cards work one after the other |

In bf16 a model takes about 2 GB per billion parameters plus room for the batch: about 20B fits one 48 GB card,
about 40B two. Larger models need quantization, which the driver does not support.

**Batch size.** The plan's sizes fit a 4B model. A model's `mcq_batch: half` halves them for the multiple-choice lines
(`add_model` sets it above ~9 GiB of weights); `--batch_size N` (or `auto`) sets one size for every line of a call,
over both. Batch size does not change the protocol and is not part of the output folder.

**Several jobs at once.** One driver per GPU works: `--gpu 0` in one shell, `--gpu 1` in another, on different models
or on different `--tasks` of one model. A line that another job on the same machine is making shows as `run` in
`--list` and is skipped. Nothing guards two machines: do not give them the same model and line.

## Commands

```bash
python -m greekeval.run_suite --list --models <key>                     # every line of the plan: its folder; DONE, todo, skip or STALE
python -m greekeval.run_suite --list --models <key> --plan plan_base.yaml   # the same for the base-model plan (or plan_instruct.yaml)
python -m greekeval.run_suite --gpu 0 --models <key> --plan plan_base.yaml      # a base model: run them all; skips what is done
python -m greekeval.run_suite --gpu 0 --models <key> --plan plan_instruct.yaml  # an instruction- or chat-tuned model
python -m greekeval.run_suite --gpu 0 --models org/name                # a model not registered yet: added first
python -m greekeval.add_model org/name --dry-run                        # only show the entry it would get
python -m greekeval.run_suite --gpu 0 --models <key> --plan plan_instruct.yaml --tasks greekmmlu ilspgreekmgsm   # every line of these tasks in that plan
python -m greekeval.run_suite --dp 2 --models <key> --tasks greekmmlu_gen_boxed__fs0__chat__think-off   # one line, over both GPUs
python -m greekeval.run_suite --gpu 0 --models <key> --batch_size 16             # one batch size for every line
python -m greekeval.run_suite --dp 4 --models <key> --plan <plan> --tasks <run name> --shard 2/4   # shard 2 of 4 of one 0-shot line, into runs/shards/
python -m greekeval.merge_shards --models <key> --run <run name> --of 4 [--check]   # join the 4 shards into runs/eval/<key>/<run name>/ (checks every item first)
python -m greekeval.run_suite --gpu 0 --models <key> --limit 1 --runs runs/smoke # smoke test: 1 item per task or subject, same layout under runs/smoke/ (refused into runs/)

python -m greekeval.export_scores                                       # every score of every run -> reports/eval_results/all_scores.csv
python -m greekeval.collect --csv runs/eval/summary.csv --md runs/eval/summary.md   # the headline table: one row per benchmark, think off
python -m greekeval.collect --protocol raw --csv runs/eval/summary_raw.csv --md runs/eval/summary_raw.md   # the same for raw completion (base models)
python -m greekeval.status                                              # per model: plan done, to do, running; checks the tree. --watch 300 keeps runs/eval/STATUS.md
python -m greekeval.failure_profile --runs base=runs/eval/<key> sft=runs/eval/<key> --tokenizer <model dir>   # empty, looping, wrong-language answers; share that reached the cap
python -m greekeval.truncation [--all] [--csv <file>]                   # truncation rate of every think-on run (--all: every generative run), per model and task
python -m greekeval.migrate_layout <results folder> --dst runs/eval     # file results made with plain lm-eval or an older layout
python -m greekeval.rescore_boxed [runs/eval/<key>/<run> ...]           # greekmmlu_gen_boxed runs under the box-only and the current answer rule
python -m greekeval.verify_model_dir <model dir>

python -m greekeval.judge.prepare                                       # -> data/judge/<set>.jsonl
python -m greekeval.judge.generate --gpu 0 --models <key> [<key> ...]
python -m greekeval.judge.judge --provider dry --models <key>           # renders the judge prompts, calls nothing
python -m greekeval.judge.judge --provider anthropic --judge claude-opus-5-6 --batch --models <key> [<key> ...] \
       --budget 150 --price-in 4 --price-out 20 [--limit 50 --name trial] [--key-file <file>]   # one Message Batch, half price; rerun to pick it up
python -m greekeval.judge.judge --summarize --judge claude-opus-5-6      # the score table of a judge run
```

What each run is (tasks, shots, cap, prompt) is in the plan files; the rules behind those choices and how to read
the scores are in [`GREEK_BENCHMARKS.md`](GREEK_BENCHMARKS.md).

`all_scores.csv` is the complete table: one row per model, run folder, task or subject, and metric. Its columns:
`model`, `run` (the folder), `task`, `metric`, `value`, `stderr`, then the settings of the run: `scoring` (loglik /
generate), `template` (raw / chat), `think` (open, closed, `none` = the model has no think block, `n/a` = raw
prompt), `n_shot`, `n_samples`, `limit`, `max_gen_toks`, `fewshot`, `note`. The rows whose `task` is the task the
run was made for are its totals; the others are its subjects. `collect` is a summary of it and has no think-on rows.

The driver prints to the terminal and exits with a non-zero code when a line failed. To keep its output, redirect
it (`mkdir -p <project root>/runs/eval/logs`, then `... > <that folder>/<name>.log 2>&1`; the shell takes this path
from your current directory, unlike the tools' own options).

A smoke folder is read with the same tools, given the same folder and limit:

```bash
python -m greekeval.run_suite --list --models <key> --limit 1 --runs runs/smoke
python -m greekeval.status --runs runs/smoke --limit 1
python -m greekeval.collect --runs runs/smoke
python -m greekeval.export_scores --runs runs/smoke --out runs/smoke/all_scores.csv
```

## Paths

A relative path is always taken from the **project root**, never from the current directory. That covers the model
paths in the registry, `--runs`, `--root`, and output files such as `--csv`. An absolute path is used as is.

The project root is where `models/`, `runs/`, `data/` and `reports/` live. Set it as `project_root` in
`config/models.yaml`; `$GREEKEVAL_PROJECT` overrides it. Without either, it is this folder itself, and the outputs
(`runs/`, `data/`) are git-ignored here. The lm-eval fork is always the one in this repository.

Outputs, all under the project root: `runs/eval/` (every evaluation run), `runs/judge/` and `data/judge/` (the LLM
judge), `reports/eval_results/` (the score table).

## Output format

```
runs/eval/<model>/<task>__fs<shots>__raw[__cap<N>][__limit<N>]/
runs/eval/<model>/<task>__fs<shots>__chat__think-off|think-on[__cap<N>][__limit<N>]/
```

One folder per task and protocol, named after the settings that produced it: shots, raw prompt or chat template,
think block off or on, the generation cap that took effect, and the item limit if any. Two folders with the same
name were made the same way; a change of setting gives a new folder. The full rules are in one place:
[`GREEK_BENCHMARKS.md`](GREEK_BENCHMARKS.md#output-format), section "Output format".
