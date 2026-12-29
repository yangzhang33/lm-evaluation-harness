# Greeklish (fixed spelling) versions of the Greek tasks

Sixteen Greek tasks of this toolkit, plus GreekMMLU (`greeklishmmlu_fixed`, in `../greeklishmmlu_fixed/`), with every Greek word of the data and of the prompts written in Latin letters by one fixed rule. Items, row order, splits, shots, metrics and scoring are those of the Greek task: only the script changes. Each task is compared with its Greek counterpart, the task of the same name without `_greeklish_fixed` (`greekmmlu` for `greeklishmmlu_fixed`), and the ratio of the two scores is the retention.

## What Greeklish is, and why we evaluate it

Greeklish is Greek written in Latin letters, as many Greek users type it in messages, social media posts and search queries. A model that handles Greek well in its own alphabet may still fail to recognise the same words in Latin script, and the Greek benchmarks cannot show this because they are all written in the Greek alphabet. These tasks keep everything else fixed and change only the script, so the gap between the Greek and the Greeklish score measures how much of a model's Greek ability survives the change of script.

## Fixed spelling only

Real Greeklish has no standard spelling: θ appears as th, 8 or 0, and χ as x, h, ch or kh. These tasks use a single fixed spelling, so that a change in score reflects the change of script rather than spelling noise. The spelling is the default (first) variant of every letter and digraph in the converter's table (`VARIANTS` in `greeklish.py`; full table: Table 3 at the end of this README):

- one Latin spelling per letter and common digraph: θ → th, ξ → ks, χ → x, ψ → ps, η/ι/υ → i/i/y, ω → o, ου → ou, αι → ai, ει → ei, οι → oi, μπ → mp, ντ → nt, γκ → gk, γγ → gg, τσ → ts, τζ → tz;
- αυ, ευ, ηυ follow pronunciation: af, ef, if before a voiceless consonant (θ κ ξ π σ τ φ χ ψ) or at the end of a word, av, ev, iv otherwise;
- accents are removed, but the diaeresis still separates vowels (προϋποθέσεις → proypotheseis, not proupotheseis); case is preserved;
- the Greek question mark `;` becomes `?` and the ano teleia `·` becomes `;`; answer labels Α–Ε become A–E by position;
- digits, Latin words, formulas and URLs are left unchanged (strings without a Greek character are kept byte for byte).

A noisy-spelling variant exists only for GreekMMLU (`greeklishmmlu_noisy`, in `../greeklishmmlu_noisy/`).

## Tasks

Eval docs are the documents a task scores, after its own filters. Shots are those the toolkit uses for the Greek task (`config/plan_base.yaml`, `config/plan_instruct.yaml`), and the metric is the headline metric (as in Table 2). The license is the one on the source dataset's card (XNLI's card states none: see the original XNLI release); the Greeklish data is derived from the source, so the source's license and citation apply.

| Task | Source dataset, config (revision) | Splits: eval / shots | Eval docs | Shots | Metric | License of the source |
|---|---|---|---:|---:|---|---|
| `greeklishmmlu_fixed` (in `../greeklishmmlu_fixed/`) | [dascim/GreekMMLU](https://huggingface.co/datasets/dascim/GreekMMLU) (`6a03aa0`) | test / dev | 16,632 | 5 | acc | MIT |
| `ilspgreekasep_greeklish_fixed` | [ilsp/mcqa_greek_asep](https://huggingface.co/datasets/ilsp/mcqa_greek_asep) (`62b70873`) | default / default | 2,346 | 5 | acc | CC BY 4.0 |
| `ilspgreekmedicalmcqa_greeklish_fixed` | [ilsp/medical_mcqa_greek](https://huggingface.co/datasets/ilsp/medical_mcqa_greek) (`3b05cd96`) | train / validation | 1,602 | 15 | acc | CC BY-NC-SA 4.0 |
| `include_base_44_greek_greeklish_fixed` (group, 7 subtasks) | [CohereForAI/include-base-44](https://huggingface.co/datasets/CohereForAI/include-base-44), Greek (`d2e1f601`) | test | 552 | 0 | acc | Apache 2.0 |
| `belebele_ell_Grek_greeklish_fixed` | [facebook/belebele](https://huggingface.co/datasets/facebook/belebele), ell_Grek (`7899cdfa`) | test / test | 900 | 5 | acc | CC BY-SA 4.0 |
| `xquad_el_greeklish_fixed` | [google/xquad](https://huggingface.co/datasets/google/xquad), xquad.el (`51adfef1`) | validation | 1,190 | 0 | f1 | CC BY-SA 4.0 |
| `ilspgreekflores_en_el_greeklish_fixed` | [ilsp/flores200_en-el](https://huggingface.co/datasets/ilsp/flores200_en-el) (`8b02cb3e`) | test / validation | 1,012 | 0 | chrf | CC BY-SA 4.0 |
| `ilspgreekflores_el_en_greeklish_fixed` | [ilsp/flores200_en-el](https://huggingface.co/datasets/ilsp/flores200_en-el) (`8b02cb3e`) | test / validation | 1,012 | 0 | chrf | CC BY-SA 4.0 |
| `multiblimp_ell_greeklish_fixed` | [jumelet/multiblimp](https://huggingface.co/datasets/jumelet/multiblimp), ell (`de923efa`) | train | 1,096 | 0 | acc | CC BY 4.0 |
| `ilspgreekmmlu_greeklish_fixed` (group, 57 subjects) | [ilsp/mmlu_greek](https://huggingface.co/datasets/ilsp/mmlu_greek) (`5185752b`) | test / dev | 14,042 | 5 | acc | CC BY-NC-SA 4.0 |
| `ilspgreekarc_challenge_greeklish_fixed` | [ilsp/arc_greek](https://huggingface.co/datasets/ilsp/arc_greek), ARC-Challenge (`11527994`) | test / train | 1,168 | 25 | acc_norm | CC BY-NC-SA 4.0 |
| `ilspgreekarc_easy_greeklish_fixed` | [ilsp/arc_greek](https://huggingface.co/datasets/ilsp/arc_greek), ARC-Easy (`11527994`) | test / train | 2,376 | 25 | acc_norm | CC BY-NC-SA 4.0 |
| `ilspgreekhellaswag_greeklish_fixed` | [ilsp/hellaswag_greek](https://huggingface.co/datasets/ilsp/hellaswag_greek) (`ac871418`) | validation / train | 10,024 | 10 | acc_norm | CC BY-NC-SA 4.0 |
| `ilspgreekwinogrande_greeklish_fixed` | [ilsp/winogrande_greek](https://huggingface.co/datasets/ilsp/winogrande_greek) (`8310f751`) | validation / train | 1,021 | 5 | acc | CC BY-NC-SA 4.0 |
| `xnli_el_greeklish_fixed` | [facebook/xnli](https://huggingface.co/datasets/facebook/xnli), el (`b8dd5d7a`) | validation | 2,490 | 0 | acc | see source |
| `ilspgreektruthfulqa_mc2_greeklish_fixed` | [ilsp/truthful_qa_greek](https://huggingface.co/datasets/ilsp/truthful_qa_greek), multiple_choice (`6f027501`) | train | 817 | 0 | acc (MC2) | CC BY-NC-SA 4.0 |
| `global_mmlu_full_el_greeklish_fixed` (group, 57 subjects) | [CohereForAI/Global-MMLU](https://huggingface.co/datasets/CohereForAI/Global-MMLU), el (`0e619dbe`) | test / dev | 14,042 | 5 | acc | Apache 2.0 |

The generation tasks also report `exact_match` (XQuAD) and `bleu` (FLORES), and most multiple-choice tasks report both `acc` and `acc_norm`, as their Greek tasks do. Groups and tags follow the Greek tasks with the suffix: groups `ilspgreekmmlu_greeklish_fixed`, `global_mmlu_full_el_greeklish_fixed` (and its `_stem`, `_other`, `_social_sciences`, `_humanities`), `include_base_44_greek_greeklish_fixed`; tags `ilspgreekarc_greeklish_fixed`, `ilspgreekflores_greeklish_fixed`, `ilspgreektruthfulqa_greeklish_fixed`, `multiple_choice_greeklish_fixed` (HellaSwag, WinoGrande), `multiblimp_greeklish_fixed`, `xquad_greeklish_fixed`. No name collides with a task, group or tag of the toolkit.

`greeklish_fixed_all` is a group of all 17 tasks. A group run applies one shot count to every task (`--num_fewshot`, or each task's default of 0 when it is not given), so use it for smoke tests, and run each task with its own shots for scores.

## How to run

One `lm_eval` call per task, with the task's shots. The tasks are in the harness's task index, so no `--include_path` is needed, and the data ships in this folder, so nothing is downloaded (`HF_DATASETS_OFFLINE=1` works).

```bash
MODEL=<Hub id or local path>
for spec in greeklishmmlu_fixed:5 ilspgreekasep_greeklish_fixed:5 ilspgreekmedicalmcqa_greeklish_fixed:15 \
    include_base_44_greek_greeklish_fixed:0 belebele_ell_Grek_greeklish_fixed:5 xquad_el_greeklish_fixed:0 \
    ilspgreekflores_en_el_greeklish_fixed:0 ilspgreekflores_el_en_greeklish_fixed:0 multiblimp_ell_greeklish_fixed:0 \
    ilspgreekmmlu_greeklish_fixed:5 ilspgreekarc_challenge_greeklish_fixed:25 ilspgreekarc_easy_greeklish_fixed:25 \
    ilspgreekhellaswag_greeklish_fixed:10 ilspgreekwinogrande_greeklish_fixed:5 xnli_el_greeklish_fixed:0 \
    ilspgreektruthfulqa_mc2_greeklish_fixed:0 global_mmlu_full_el_greeklish_fixed:5; do
  lm_eval --model hf --model_args pretrained=$MODEL,dtype=bfloat16 --tasks ${spec%:*} --num_fewshot ${spec##*:} \
    --batch_size auto --output_path runs/greeklish --log_samples
done
```

For the Greek scores, run the same loop with the Greek task names (drop `_greeklish_fixed`; `greekmmlu` for `greeklishmmlu_fixed`). The generation tasks keep the task's own cap, as the toolkit does: 100 new tokens for FLORES, lm-eval's default of 256 for XQuAD. The toolkit also runs FLORES and XQuAD with the model's chat template (`--apply_chat_template`); use the same prompt format for the Greek and the Greeklish run. The toolkit's plan files do not list these tasks (`greeklishmmlu_fixed` is there, commented out), so run them with `lm_eval` directly. A quick end-to-end check without a model: `lm_eval --model dummy --tasks greeklish_fixed_all --limit 1`.

## Retention

Retention = Greeklish score ÷ Greek score, for the same model, shots, metric and prompt format. 100% means that the model does as well in Latin script as in Greek script. Report the Greek score, the Greeklish score and the retention together. Reference (from `../greeklishmmlu_fixed/README.md`): Qwen3.5-4B-Base, 5 shots, GreekMMLU 74.13, `greeklishmmlu_fixed` 58.86, retention 79.4%. For FLORES en→el the Greeklish task is scored against the Greeklish reference and the Greek task against the Greek one.

## Data in this folder

```
greeklish_fixed/
  README.md                    this file
  greeklish_fixed_all.yaml     group of the 17 Greeklish tasks
  greeklish.py                 the converter (Greek -> Greeklish), for reproducibility
  <task>_greeklish_fixed/      one folder per task: the Greek task's YAML with the Greeklish prompt, and utils.py
  parquet/<data>/<config>/<split>-NNNNN-of-NNNNN.parquet
  parquet/<data>/source.json   source id, revision, row counts and conversion counters of every converted split
```

- Each task reads its data with `custom_dataset: !function utils.load_dataset` and `dataset_kwargs: {parquet_dir: <data>/<config>}`, like `greeklishmmlu_fixed`; `load_dataset` loads every split file of that folder (shards in order) with the `datasets` parquet builder. `dataset_name` is kept from the Greek task's YAML for reference; the loader does not use it.
- Only the splits that the tasks read are shipped (table above). Not shipped: the validation split of INCLUDE, Greek MMLU and ARC, the test split of HellaSwag, and the train and test splits of XNLI.
- Two YAML lines of the Greek tasks are dropped because their split is not shipped and not read: `validation_split` in ARC (eval docs from test, shots from train) and `training_split` in XNLI (0-shot; lm-eval builds the few-shot sampler when the task loads, which would fail on a missing split; the sampler now draws from the validation split, which only matters for a run with shots). Scored docs and few-shot pools are unchanged.
- The HellaSwag train split (39,825 rows, the few-shot pool) is stored as 2 shards; every file is below 50 MB.

## Special cases and decisions

- **FLORES** (`ilspgreekflores_en_el`, `ilspgreekflores_el_en`). One data folder for both directions: `el` is Greeklish, `en` is unchanged. en→el: English source, Greeklish reference, so chrF and BLEU are computed against Greeklish. The en→el instruction asks for Greeklish explicitly: `Metafrase to keimeno apo ta Agglika sta Ellinika kai grapse ti metafrasi se greeklish (me latinikous xaraktires).` … `Ellinika (greeklish):`. The word-for-word transliteration of the Greek prompt (`Metafrase to keimeno apo ta Agglika sta Ellinika.` … `Ellinika:`) does not ask for Latin script, so a model answering in Greek script would be penalised for the script, not for the translation. el→en: Greeklish source, English reference, instruction transliterated word for word.
- **XQuAD**. Context, question and answers are transliterated. Each answer is taken from the transliterated context at its recomputed `answer_start` (the converter maps every letter or digraph to a chunk of fixed length, so the converted prefix gives the offset). All 1,190 answers equal the answer transliterated on its own, and every answer is a substring of its context at `answer_start`.
- **MultiBLiMP**. Every Greek column is transliterated. A minimal pair whose two sentences became identical would have to be dropped, but none of the 1,096 pairs collapses (the closest pairs are eimai/eisai, thelame/thelate, exei/exeis), so the Greeklish task has the same pairs.
- **HellaSwag**. Converted in the data (`activity_label`, `ctx_a`, `ctx_b`, `ctx`, `endings`); the Greek task's `process_docs` runs unchanged on top and still removes the bracket markers, English (`[title]`) or Greek (`[τίτλος ]`). Preprocessing the converted data gives the transliteration of the preprocessed Greek for 9,966 of 10,024 eval docs and 39,653 of 39,825 few-shot docs. The other 230 differ only in one punctuation mark: a Greek question mark right before a removed marker becomes `?` in the data (`kalo?. Pigainete`), where converting after the preprocessing would leave `;` (`kalo;. Pigainete`). The data version is kept, since that `;` is a question mark.
- **WinoGrande**. The Greek task's `process_docs` drops translation artifacts with `_clean()`, whose second test (a Latin-script name in one sentence only) would keep every row once everything is in Latin script. The data therefore has an extra column `ilsp_clean`, `_clean()` evaluated on the original Greek row, and `utils.process_docs` filters on it: the Greeklish task scores the same 1,021 validation pairs and draws shots from the same 32,106 train pairs. No pair becomes identical through transliteration; the 12 identical eval pairs (223 in train) are already identical in the Greek task (the machine translation rendered both fillers the same), so they are coin flips in both versions. The shared-word-prefix split moves in 0 eval and 41 few-shot pairs (two different Greek words with the same Greeklish spelling, e.g. τον/των → ton).
- **Option labels (ASEP, Medical MCQA)**. The options carry their labels in the data and are scored as full text. Labels are mapped by position (α./β./γ./δ. → a./b./c./d., Α.–Ε. → A.–E.). In 4 Medical MCQA rows the source repeats a letter (`Α. … Β. … Γ. … Β. … Ε. …`); the leading letter is mapped by position there too. 11 ASEP rows have irregular labels in the source (Latin `B.`, `y.`, `8.`, a missing letter) and are transliterated as they are. ASEP ids contain Greek letters and are transliterated (2,346 unique ids before and after).
- **Options that become identical**. Fixed Greeklish merges letters (ο/ω → o, η/ι/υ → i, ε/αι → e), so two different options can get the same spelling. Over all converted data this creates one new row with identical options, Greek MMLU `high_school_physics` test row 16: `['1 nm', '1 μm', '1 mm', '1 μ']` → `['1 nm', '1 mm', '1 mm', '1 m']`; the gold is `1 m` and the task is scored by letter (A–D), so there is no tie. Among the scored choices of the eval docs the conversion creates no new identical choices. Every row is kept, because the comparison relies on the row-by-row match with the Greek tasks; rows that already had identical options in the source are kept, as in the Greek tasks.
- **Greek letters used as symbols** (SI prefixes, units, variables) are transliterated like every Greek letter: `μF` → `mF`, `kΩ` → `kO`, `π` → `p`, `λ` → `l`, `Δ` → `D`. The scheme stays uniform, but units can blur: `μm` (micrometre) reads as `mm`.
- **Letter variants the converter does not map** are first replaced by the plain letter: ϕ (U+03D5, in one physics question of Greek MMLU and Global-MMLU) by φ (→ f), and the yot Ϳ (U+037F, in 9 noisy XNLI rows) by J.
- **Prompts and templates**. Every Greek word of the Greek tasks' templates and Python string literals is transliterated. INCLUDE, Belebele and Global-MMLU have English prompts (`Answer:`, `P:`/`Q:`), which stay English; only their data is Greeklish. The Greek MMLU instruction keeps ILSP's typo (`της απαντήσεις`), which disappears in Greeklish (`tis`). XNLI's connectives `σωστός? Ναί/Έτσι/όχι` become `sostos? Nai/Etsi/oxi`. ARC-Challenge includes the ARC-Easy YAML and TruthfulQA mc2 includes mc1; the included file is copied as `_ilspgreekarc_easy_template_yaml` / `_ilspgreektruthfulqa_mc1_template_yaml`, so that it is not registered as an extra task.
- **Not converted**, by design: English columns kept by the sources (`*_en`, `*_orig`, `orig_*`, the English fields of XNLI and WinoGrande), ids without Greek characters, labels and numbers.

## How the data was made

The data was converted with `greeklish.py` (in this folder) in its fixed mode: `convert_row()` for a question with its answer options (labels mapped by position) and `convert_text()` for every other string. The conversion is deterministic. The source rows are the toolkit's copies of the datasets at the revisions in the table (also in `parquet/<data>/source.json`). The builder (`build_greeklish_all.py`), the task generator (`make_tasks_all.py`, which derives each task folder from the Greek task's YAML) and the checks (`verify_greeklish_all.py`) belong to the GreekMMLU robustness project, [github.com/mersinkonomi/greekmmlu-robustness](https://github.com/mersinkonomi/greekmmlu-robustness), which also made `greeklishmmlu_fixed`.

The checks found: no Greek character left in the data or in the rendered prompts of any task; the same number of eval docs as the Greek task for all 16 tasks; the same few-shot rows as the Greek task, with the toolkit's seed (1234), for all 2,420 eval docs checked (the first 20 per subtask of every few-shot task).

## Benchmark description (from the paper draft)

### Motivation

Greek users often write Greek in Latin letters in messages, social media posts and search queries. Greeklish has no standard spelling, and the same letter is written in several ways: θ appears as th, 8 or 0, and χ as x, h, ch or kh. A model that handles Greek well in its own alphabet may still fail to recognise the same words in Latin script, and no Greek benchmark measures this because all of them use the Greek alphabet. We therefore convert the Greek tasks of the suite to Greeklish with a single fixed spelling, so that a change in score reflects the change of script rather than spelling noise.

### Method

**Greeklish conversion.** One of the authors, a native speaker, designed the mapping from Greek to Latin letters (Table 3). Each letter and each common digraph has one default spelling, such as th for θ, ou for ου and mp for μπ. The digraphs αυ, ευ and ηυ follow pronunciation: they become af, ef and if before a voiceless consonant (θ, κ, ξ, π, σ, τ, φ, χ, ψ) or at the end of a word, and av, ev and iv otherwise. Accents are removed, but the diaeresis still separates vowels, so προϋποθέσεις becomes proypotheseis rather than proupotheseis. Case is preserved, the Greek question mark becomes "?" and the ano teleia becomes ";". Digits, Latin words, formulas and URLs are left unchanged. The conversion is deterministic, so every model sees the same text.

**Converting the benchmarks.** We convert every part of the prompt, including the task instruction, the subject name, the few-shot examples and the answer options. Answer labels become A–D instead of Α–Δ, and references to options inside the text are mapped by position, so that Γ becomes C. Items, shot counts, metrics and the harness are the same as for the Greek task. Three tasks need extra care. For FLORES, the English-to-Greeklish prompt asks explicitly for an answer in Greeklish, and the output is scored with chrF against the Greeklish version of the reference; the Greeklish-to-English direction is scored against the original English. For XQuAD, the context and the answers are converted together, and we check that every answer is still a substring of its context. For MultiBLiMP, a minimal pair would have to be removed if its two sentences became identical, because Greeklish writes both ο and ω as o and both η and ι as i, but no pair collapsed. Automatic checks confirm that no Greek character remains in any evaluation split, and that the conversion creates only one new duplicate option, in a Greek MMLU item whose gold answer is not involved.

**Retention.** For each task and checkpoint we report the Greeklish score next to the Greek score, together with their ratio, which we call retention. A retention of 100% means that the model performs as well in Latin script as in Greek script.

### Description

Table 2 lists the 17 Greeklish tasks. They cover GreekMMLU and the 16 other Greek tasks of the suite's core and extended sets: native exams, reading comprehension, extractive question answering, translation in both directions, grammatical minimal pairs, the Greek machine translations of MMLU, ARC, HellaSwag and WinoGrande, and XNLI, TruthfulQA and Global-MMLU. Each Greeklish task has exactly the same items as its Greek source. In 91 GreekMMLU spelling questions, the answer options become identical in Latin script; they affect accuracy by at most 0.4 points, and we keep them for comparability with GreekMMLU.

### Human evaluation

The Greeklish benchmark relies on a mapping designed by a native speaker rather than on the annotation of individual items, and the automatic checks described under Method cover every converted item.

### Example

> **GreekMMLU item in Greek and in Greeklish** (Greek History, primary school; gold answer Γ / C)
>
> | Greek (`greekmmlu`) | Greeklish (`greeklishmmlu_fixed`) |
> |---|---|
> | Αυτό είναι μια ερώτηση Ελληνικής Ιστορίας. Επίλεξε τη σωστή απάντηση! | Afto einai mia erotisi Ellinikis Istorias. Epilekse ti sosti apantisi! |
> | Ερώτηση: Ποιος πρόδωσε τους Έλληνες στις Θερμοπύλες; | Erotisi: Poios prodose tous Ellines stis Thermopyles? |
> | Α. Ο Λεωνίδας | A. O Leonidas |
> | Β. Ο Ξέρξης | B. O Kserksis |
> | Γ. Ο Εφιάλτης | C. O Efialtis |
> | Δ. Ένας άγνωστος στρατιώτης | D. Enas agnostos stratiotis |
> | Απάντηση: | Apantisi: |
>
> *Gloss.* This is a Greek History question. Choose the correct answer! Question: Who betrayed the Greeks at Thermopylae? A. Leonidas B. Xerxes C. Ephialtes D. An unknown soldier. Answer:

### Tables

**Table 2.** The 17 Greeklish tasks keep the items, shots and metric of their Greek source.

| Task | Source | Items | Shots | Metric |
|---|---|---:|---:|---|
| GreekMMLU | native exams | 16,632 | 5 | acc |
| ASEP | native exams | 2,346 | 5 | acc |
| Medical MCQA | native exams | 1,602 | 15 | acc |
| INCLUDE (el) | native exams | 552 | 0 | acc |
| Belebele (el) | reading comprehension | 900 | 5 | acc |
| XQuAD (el) | extractive QA | 1,190 | 0 | F1 |
| FLORES en→el | translation | 1,012 | 0 | chrF |
| FLORES el→en | translation | 1,012 | 0 | chrF |
| MultiBLiMP (el) | grammatical minimal pairs | 1,096 | 0 | acc |
| MMLU (el) | machine translation | 14,042 | 5 | acc |
| ARC-Challenge (el) | machine translation | 1,168 | 25 | acc_norm |
| ARC-Easy (el) | machine translation | 2,376 | 25 | acc_norm |
| HellaSwag (el) | machine translation | 10,024 | 10 | acc_norm |
| WinoGrande (el) | machine translation | 1,021 | 5 | acc |
| XNLI (el) | human translation | 2,490 | 0 | acc |
| TruthfulQA (el) | edited machine translation | 817 | 0 | mc2 |
| Global-MMLU (el) | machine translation | 14,042 | 5 | acc |

**Table 3.** The fixed Greeklish mapping. Accents are removed; the diaeresis blocks a digraph (ϋ becomes y, ϊ becomes i).

| Greek | Latin | Greek | Latin | Greek | Latin |
|---|---|---|---|---|---|
| α | a | ι | i | ρ | r |
| β | v | κ | k | σ, ς | s |
| γ | g | λ | l | τ | t |
| δ | d | μ | m | υ | y |
| ε | e | ν | n | φ | f |
| ζ | z | ξ | ks | χ | x |
| η | i | ο | o | ψ | ps |
| θ | th | π | p | ω | o |
| ου | ou | αι | ai | ει | ei |
| οι | oi | υι | yi | μπ | mp |
| ντ | nt | γκ | gk | γγ | gg |
| τσ | ts | τζ | tz | αυ, ευ, ηυ | af, ef, if before θ κ ξ π σ τ φ χ ψ or at word end; av, ev, iv otherwise |
