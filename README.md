# Greek evaluation toolkit

The lm-eval fork with the Greek tasks, and the tools that run a campaign with it, in one repository. It holds no
model list and no results: models are registered in a local, git-ignored file (written for you on the first run), and
the outputs go to the project folder you name there.

## Quick start

```bash
pip install -e lm-eval-adapted/lm-evaluation-harness && pip install langdetect immutabledict
python -c "import nltk; nltk.download('punkt_tab')" && pip install -e . --no-deps --no-build-isolation

python -m greekeval.run_suite --gpu 0 --models some-org/some-model --limit 1 --runs runs/smoke   # a smoke test first
python -m greekeval.run_suite --gpu 0 --models some-org/some-model                                # the default plan: the lines switched on in config/plan.yaml
python -m greekeval.export_scores                                                                 # when you want a table: every score -> reports/eval_results/all_scores.csv
```

The model can be a Hugging Face Hub id or a local directory. The first run downloads it, writes its entry into
`config/models.yaml` and prints how each setting was derived; check them once (see "Model registry"). What runs is
the uncommented lines of `config/plan.yaml`, a short selection of benchmarks (see "Plan"; `--plan plan_full.yaml` runs
everything; `--list` shows what a call would make without running it). Each run lands in its own folder under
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
| `lm-eval-adapted/lm-evaluation-harness/` | lm-evaluation-harness with the Greek tasks added (`lm_eval/tasks/ilspgreek*`, `greekmmlu*`, `belebele_gen`) and a few fixes for reasoning-style chat templates; a plain subfolder of this repository. Each Greek task directory has a README on how it differs from its reference implementation |
| `greekeval/run_suite.py` | campaign driver: every model × every line of the plan, resumable |
| `config/plan.yaml`, `config/plan_full.yaml`, `greekeval/plan.py` | the plans: one line per task and protocol; comment out what you do not want (see "Plan"). `plan.yaml` is the default, a short selection; `plan_full.yaml` is every run the toolkit knows. `plan.py` loads them and builds the folder name of every run |
| `greekeval/migrate_layout.py` | files results made elsewhere (plain lm-eval, an older layout) under their proper folder names |
| `config/models.yaml` | your model registry; git-ignored, written by the driver or `add_model` (see "Model registry") |
| `config/models.example.yaml` | every registry field, documented, with example entries |
| `greekeval/models.py`, `add_model.py` | load the registry; derive a new model's entry from its files |
| `greekeval/hub.py` | resolves a model path: a local directory, or a Hub id fetched into the HF cache |
| `greekeval/collect.py`, `export_scores.py` | headline tables (`summary*.csv/md`) and the long table of every score (`all_scores.csv`) |
| `greekeval/status.py` | what is done and what is running, read off the filesystem and `/proc` |
| `greekeval/failure_profile.py` | generation diagnostics over the logged samples (empty, wrong language, loops, truncation) |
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

**Adding a model.** Give the driver the model instead of a key: `--models org/name`, `org/name@revision`,
`/path/to/model`, or `mykey=<model>` to choose the key (the default key is the model's name in lowercase with every
other character turned into `_`). Before the first run it
derives the entry from the model's config, tokenizer and chat template, prints each field with the evidence it came
from, and appends it to the file; a model that already has an entry is recognised and its key reused.
`python -m greekeval.add_model <model> [--key K] [--revision R] [--dry-run]` does the same step on its own. Two things
it cannot know: a key that says what the model is (`<family>_<stage>`, e.g. `mymodel_base`), and whether a base
model really follows its chat template. The driver does not check: it runs the chat lines for any model whose
entry has a `turn_end`. If the model does not follow it (it repeats the instruction, or writes nothing), delete
`turn_end` from its entry so that the chat lines are skipped, set `judge: false`, and read it from the plan's raw
lines (the ones without `template: chat`).

**What an entry holds** (all fields in `config/models.example.yaml`): `path`, a local directory or a Hub id, with
`revision`, the Hub commit the entry is pinned to (`add_model` writes the commit `main` pointed at when the model
was added; delete the field to follow `main`, which can move); `turn_end`, where a chat
answer stops (absent = no chat template: the plan's chat lines are skipped); `think`, how the think block is closed;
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
run whose folder already has results. The header of each file explains every field. There are two:

| file | what it holds | run it with |
|---|---|---|
| `config/plan.yaml` | **the default: a short selection**, the benchmarks that say the most about a model's Greek for the least compute. All generative, with the chat template. Switched on as shipped: GreekMMLU 0-shot with the answer written out, think block closed and open. In the file but commented out, ready to switch on: Belebele with the letter written, FLORES both ways, Greek IFEval, MGSM; their raw-completion versions for base models; the log-likelihood versions; a few optional tasks; lines with larger caps. Its header says why these benchmarks and not the others | nothing: it is the default |
| `config/plan_full.yaml` | **everything the toolkit knows**: the 24 benchmarks under every protocol (log-likelihood, letter writing, raw prompt, chat template), the think-on diagnostics, the English guards, the Greek tasks that ship with upstream lm-eval. 51 lines | `--plan plan_full.yaml` (also for `--list` and `status`) |

As shipped, every line of the short plan is a line of the full one with the same settings, so a run made under one
counts under the other. The two files are independent: switching a line on or off in one needs no change in the
other.

A line has no name: its output folder is named after its settings, e.g. `greekmmlu__fs5__raw` or
`ilspgreekmgsm__fs8__chat__think-off__cap2048` (see "Output format"). `--list` prints the folder of every line.
`--tasks` narrows one call: a task name selects all the lines of that task, a folder name or its beginning
(`greekmmlu_gen_boxed__fs0__chat__think-off`) selects fewer. It selects among the lines that are switched on: to run
a line that is commented out, uncomment it, or take it from the full plan (`--plan plan_full.yaml --tasks <task>`).
`--plan <file>` reads another file: a path, or the name of a file in `config/`.

**A line that is in a plan but commented out** (a larger cap, another task): uncomment it there.
**A one-off variant** that is in neither file (another cap, another shot count, for one model) goes in a plan file of its own, e.g.
`config/plan_mgsm_cap4096.yaml` with the one changed line, run with `--plan`. The two plans stay as they are,
and the variant cannot overwrite the normal run: its settings differ, so its folder does (`...__cap4096` next to
`...__cap2048`). Pass the same `--plan` to `--list` to see it; `status` counts it under "other runs".

## GPUs

| the model | how to run it | speed |
|---|---|---|
| fits on one GPU | `--gpu N`: one card | 1x |
| fits on one GPU, several free | `--dp 2`: a full copy on each of GPUs 0 and 1, the items split between them; one results file as usual | ~2x |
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
python -m greekeval.run_suite --list --models <key> --plan plan_full.yaml   # the same for the full plan
python -m greekeval.run_suite --gpu 0 --models <key>                    # run them all; skips what is done
python -m greekeval.run_suite --gpu 0 --models org/name                # a model not registered yet: added first
python -m greekeval.add_model org/name --dry-run                        # only show the entry it would get
python -m greekeval.run_suite --gpu 0 --models <key> --plan plan_full.yaml --tasks greekmmlu ilspgreekmgsm   # from the full plan, every line of these tasks (raw, chat, think on)
python -m greekeval.run_suite --dp 2 --models <key> --tasks greekmmlu_gen_boxed__fs0__chat__think-off   # one line, over both GPUs
python -m greekeval.run_suite --gpu 0 --models <key> --batch_size 16             # one batch size for every line
python -m greekeval.run_suite --gpu 0 --models <key> --limit 1 --runs runs/smoke # smoke test: 1 item per task or subject, same layout under runs/smoke/ (refused into runs/)

python -m greekeval.export_scores                                       # every score of every run -> reports/eval_results/all_scores.csv
python -m greekeval.collect --csv runs/eval/summary.csv --md runs/eval/summary.md   # the headline table: one row per benchmark, think off
python -m greekeval.collect --protocol raw --csv runs/eval/summary_raw.csv --md runs/eval/summary_raw.md   # the same for raw completion (base models)
python -m greekeval.status                                              # per model: plan done, to do, running; checks the tree. --watch 300 keeps runs/eval/STATUS.md
python -m greekeval.failure_profile --runs base=runs/eval/<key> sft=runs/eval/<key> --tokenizer <model dir>   # empty, looping, wrong-language answers; share that reached the cap
python -m greekeval.migrate_layout <results folder> --dst runs/eval     # file results made with plain lm-eval or an older layout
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
