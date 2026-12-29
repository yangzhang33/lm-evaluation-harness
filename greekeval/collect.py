"""The headline table: one row per benchmark and protocol, one column per model. It has a row for every task of the
two complete plans (config/plan_base.yaml, config/plan_instruct.yaml), think-off and raw; think-on scores are in export_scores' table only. A line added
to a plan needs a row in METRICS below to show up here.

    python -m greekeval.collect [--root runs/eval] [--protocol chat|raw] [--csv report.csv] [--md report.md]

Chat-template runs of a model whose registry entry has no `turn_end` (a base model: raw prompts only) are left out,
also when their folders exist.
Every row shows one exact run setting, i.e. one run folder name; a row never mixes two. When models were run with
different caps or item limits for the same task and protocol, each setting gets its own row, and the cap or limit is
in the row's label ([cap64], [limit40]): the full-set rows come first.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os

from .models import MODELS, raw_only
from .paths import proj
from .plan import parse_run_name

MODEL_ORDER = list(MODELS)     # table columns follow the order of the registry
RAW, OFF = "raw", "chat__think-off"
# (label, task, shots, mode, result key, metric[, first_n]). Consecutive rows of one (task, shots, mode) form a block
# that is shown once per setting found on disk. `first_n` re-scores a full run on its first n items per subtask.
METRICS = [
    ("GreekMMLU (native) 0-shot",              "greekmmlu", 0, RAW, "greekmmlu",                 "acc,none"),
    ("  · STEM",                               "greekmmlu", 0, RAW, "greekmmlu_stem",            "acc,none"),
    ("  · Humanities",                         "greekmmlu", 0, RAW, "greekmmlu_humanities",      "acc,none"),
    ("  · Social sciences",                    "greekmmlu", 0, RAW, "greekmmlu_social_sciences", "acc,none"),
    ("  · Other",                              "greekmmlu", 0, RAW, "greekmmlu_other",           "acc,none"),
    ("GreekMMLU (native) 5-shot",              "greekmmlu", 5, RAW, "greekmmlu",                 "acc,none"),
    # generative re-scoring of the letter-scored tasks (the model writes the letter; raw prompt, same exemplars),
    # to compare with the log-likelihood row at the same shot count
    ("GreekMMLU gen 5-shot (writes letter)",   "greekmmlu_gen", 5, RAW, "greekmmlu_gen",             "exact_match,letter"),
    ("  · parsed",                             "greekmmlu_gen", 5, RAW, "greekmmlu_gen",             "parsed,letter"),
    ("GreekMMLU gen 0-shot (boxed)",           "greekmmlu_gen_boxed", 0, RAW, "greekmmlu_gen_boxed", "exact_match,boxed"),
    ("  · parsed",                             "greekmmlu_gen_boxed", 0, RAW, "greekmmlu_gen_boxed", "parsed,boxed"),
    # the same letter-writing tasks with each model's chat template, think block closed
    ("GreekMMLU gen 5-shot, chat template",    "greekmmlu_gen", 5, OFF, "greekmmlu_gen",             "exact_match,letter"),
    ("  · parsed",                             "greekmmlu_gen", 5, OFF, "greekmmlu_gen",             "parsed,letter"),
    ("GreekMMLU gen 0-shot, chat template",    "greekmmlu_gen_boxed", 0, OFF, "greekmmlu_gen_boxed", "exact_match,boxed"),
    ("  · parsed",                             "greekmmlu_gen_boxed", 0, OFF, "greekmmlu_gen_boxed", "parsed,boxed"),
    ("ASEP exams (native)",                    "ilspgreekasep", 5, RAW, "ilspgreekasep",               "acc,none"),
    ("Medical MCQA (native)",                  "ilspgreekmedicalmcqa", 15, RAW, "ilspgreekmedicalmcqa", "acc,none"),
    ("Belebele el (human MT)",                 "belebele_ell_Grek", 5, RAW, "belebele_ell_Grek",       "acc,none"),
    ("Belebele el gen 5-shot (writes letter)", "belebele_ell_Grek_gen", 5, RAW, "belebele_ell_Grek_gen", "exact_match,letter"),
    ("Belebele el gen 5-shot, chat template",  "belebele_ell_Grek_gen", 5, OFF, "belebele_ell_Grek_gen", "exact_match,letter"),
    ("MMLU el (MT)",                           "ilspgreekmmlu", 5, RAW, "ilspgreekmmlu",               "acc,none"),
    ("MMLU el gen 5-shot (writes letter)",     "ilspgreekmmlu_gen", 5, RAW, "ilspgreekmmlu_gen",       "exact_match,letter"),
    # the first items of a test set are not a random sample, so against a likelihood row made on the first 40 per
    # subject the fair side-by-side is the full letter run re-scored on those same items, from its samples
    ("  · its first 40/subject only",          "ilspgreekmmlu_gen", 5, RAW, "ilspgreekmmlu_gen",       "exact_match,letter", 40),
    ("MMLU el gen 5-shot, chat template",      "ilspgreekmmlu_gen", 5, OFF, "ilspgreekmmlu_gen",       "exact_match,letter"),
    ("HellaSwag el (MT)",                      "ilspgreekhellaswag", 10, RAW, "ilspgreekhellaswag",    "acc_norm,none"),
    ("ARC-Easy el (MT)",                       "ilspgreekarc_easy", 25, RAW, "ilspgreekarc_easy",      "acc_norm,none"),
    ("ARC-Challenge el (MT)",                  "ilspgreekarc_challenge", 25, RAW, "ilspgreekarc_challenge", "acc_norm,none"),
    ("WinoGrande el (MT, filtered)",           "ilspgreekwinogrande", 5, RAW, "ilspgreekwinogrande",   "acc,none"),
    ("TruthfulQA el mc1",                      "ilspgreektruthfulqa_mc1", 0, RAW, "ilspgreektruthfulqa_mc1", "acc,none"),
    ("TruthfulQA el mc2",                      "ilspgreektruthfulqa_mc2", 0, RAW, "ilspgreektruthfulqa_mc2", "acc,none"),
    ("MMLU English (guard)",                   "mmlu", 5, RAW, "mmlu",                                 "acc,none"),
    ("MMLU English gen 5-shot (writes letter)", "mmlu_generative", 5, RAW, "mmlu_generative",          "exact_match,get_response"),
    ("MMLU English gen 5-shot, chat template", "mmlu_generative", 5, OFF, "mmlu_generative",           "exact_match,get_response"),
    ("IFEval el · prompt strict",              "ilspgreekifeval", 0, OFF, "ilspgreekifeval",           "prompt_level_strict_acc,none"),
    ("IFEval el · inst strict",                "ilspgreekifeval", 0, OFF, "ilspgreekifeval",           "inst_level_strict_acc,none"),
    ("IFEval el · inst loose",                 "ilspgreekifeval", 0, OFF, "ilspgreekifeval",           "inst_level_loose_acc,none"),
    ("IFEval English · inst strict",           "ifeval", 0, OFF, "ifeval",                             "inst_level_strict_acc,none"),
    ("MGSM el (flexible)",                     "ilspgreekmgsm", 8, OFF, "ilspgreekmgsm",               "exact_match,flexible-extract"),
    ("MMLU-Pro el (MT)",                       "ilspgreekmmlupro", 0, OFF, "ilspgreekmmlupro",         "exact_match,none"),
    ("Civics QA el · BLEU",                    "ilspgreekcivicsqa", 0, OFF, "ilspgreekcivicsqa",       "bleu,none"),
    ("FLORES en→el · chrF",                    "ilspgreekflores_en_el", 0, OFF, "ilspgreekflores_en_el", "chrf,none"),
    ("FLORES el→en · chrF",                    "ilspgreekflores_el_en", 0, OFF, "ilspgreekflores_el_en", "chrf,none"),
    ("TruthfulQA el gen · bleu_acc",           "ilspgreektruthfulqa_gen", 0, OFF, "ilspgreektruthfulqa_gen", "bleu_acc,none"),
    # Greek tasks that ship with upstream lm-eval
    ("Global-MMLU el",                         "global_mmlu_full_el", 5, RAW, "global_mmlu_full_el",   "acc,none"),
    ("INCLUDE el (native exams) 0-shot",       "include_base_44_greek", 0, RAW, "include_base_44_greek", "acc,none"),
    ("INCLUDE el 5-shot, Greek instruction",   "include_base_44_greek_few_shot_og", 5, RAW, "include_base_44_greek_few_shot_og", "acc,none"),
    ("INCLUDE el 5-shot, English instruction", "include_base_44_greek_few_shot_en", 5, RAW, "include_base_44_greek_few_shot_en", "acc,none"),
    ("XNLI el",                                "xnli_el", 0, RAW, "xnli_el",                           "acc,none"),
    ("ARC-Challenge el (second MT)",           "arc_challenge_mt_el", 25, RAW, "arc_challenge_mt_el",  "acc,none"),
    ("Global PIQA el, parallel",               "global_piqa_parallel_cloze_ell_grek", 0, RAW, "global_piqa_parallel_cloze_ell_grek", "acc,none"),
    ("Global PIQA el, non-parallel",           "global_piqa_nonparallel_cloze_ell_grek", 0, RAW, "global_piqa_nonparallel_cloze_ell_grek", "acc,none"),
    ("MultiBLiMP el",                          "multiblimp_ell", 0, RAW, "multiblimp_ell",             "acc,none"),
    ("MultiBLiMP Ancient Greek",               "multiblimp_grc", 0, RAW, "multiblimp_grc",             "acc,none"),
    ("XQuAD el · F1",                          "xquad_el", 0, OFF, "xquad_el",                         "f1,none"),
    ("XQuAD el · exact match",                 "xquad_el", 0, OFF, "xquad_el",                         "exact_match,none"),
    # more English guards
    ("ARC-Challenge English (guard)",          "arc_challenge", 25, RAW, "arc_challenge",              "acc_norm,none"),
    ("HellaSwag English (guard)",              "hellaswag", 10, RAW, "hellaswag",                      "acc_norm,none"),
    ("WinoGrande English (guard)",             "winogrande", 5, RAW, "winogrande",                     "acc,none"),
    ("GSM8K English 0-shot (flexible)",        "gsm8k_cot_zeroshot", 0, OFF, "gsm8k_cot_zeroshot",     "exact_match,flexible-extract"),
    ("GSM8K English 8-shot (flexible)",        "gsm8k_cot", 8, RAW, "gsm8k_cot",                       "exact_match,flexible-extract"),
    # Greek-IFEval (section G): the two splits; all 650 = (400 x standard + 250 x hard) / 650 at prompt level,
    # (778 x standard + 989 x hard) / 1,767 at instruction level
    ("Greek-IFEval Standard · prompt strict",  "greek_ifeval_standard", 0, OFF, "greek_ifeval_standard", "prompt_level_strict_acc,none"),
    ("Greek-IFEval Standard · inst strict",    "greek_ifeval_standard", 0, OFF, "greek_ifeval_standard", "inst_level_strict_acc,none"),
    ("Greek-IFEval Hard · prompt strict",      "greek_ifeval_hard", 0, OFF, "greek_ifeval_hard",       "prompt_level_strict_acc,none"),
    ("Greek-IFEval Hard · inst strict",        "greek_ifeval_hard", 0, OFF, "greek_ifeval_hard",       "inst_level_strict_acc,none"),
    ("Greek-IFEval all 650 · prompt strict",   "greek_ifeval", 0, OFF, "greek_ifeval",                 "prompt_level_strict_acc,none"),
    ("Greek-IFEval all 650 · inst strict",     "greek_ifeval", 0, OFF, "greek_ifeval",                 "inst_level_strict_acc,none"),
    # Greeklish, fixed spelling (section H): each row is read next to the row of its Greek task, same metric
    ("Greeklish · GreekMMLU 5-shot",           "greeklishmmlu_fixed", 5, RAW, "greeklishmmlu_fixed",   "acc,none"),
    ("Greeklish (noisy) · GreekMMLU 5-shot",   "greeklishmmlu_noisy", 5, RAW, "greeklishmmlu_noisy",   "acc,none"),
    ("Greeklish · ASEP exams",                 "ilspgreekasep_greeklish_fixed", 5, RAW, "ilspgreekasep_greeklish_fixed", "acc,none"),
    ("Greeklish · Medical MCQA",               "ilspgreekmedicalmcqa_greeklish_fixed", 15, RAW, "ilspgreekmedicalmcqa_greeklish_fixed", "acc,none"),
    ("Greeklish · INCLUDE el 0-shot",          "include_base_44_greek_greeklish_fixed", 0, RAW, "include_base_44_greek_greeklish_fixed", "acc,none"),
    ("Greeklish · Belebele el",                "belebele_ell_Grek_greeklish_fixed", 5, RAW, "belebele_ell_Grek_greeklish_fixed", "acc,none"),
    ("Greeklish · MultiBLiMP el",              "multiblimp_ell_greeklish_fixed", 0, RAW, "multiblimp_ell_greeklish_fixed", "acc,none"),
    ("Greeklish · MMLU el (MT)",               "ilspgreekmmlu_greeklish_fixed", 5, RAW, "ilspgreekmmlu_greeklish_fixed", "acc,none"),
    ("Greeklish · ARC-Challenge el (MT)",      "ilspgreekarc_challenge_greeklish_fixed", 25, RAW, "ilspgreekarc_challenge_greeklish_fixed", "acc_norm,none"),
    ("Greeklish · ARC-Easy el (MT)",           "ilspgreekarc_easy_greeklish_fixed", 25, RAW, "ilspgreekarc_easy_greeklish_fixed", "acc_norm,none"),
    ("Greeklish · HellaSwag el (MT)",          "ilspgreekhellaswag_greeklish_fixed", 10, RAW, "ilspgreekhellaswag_greeklish_fixed", "acc_norm,none"),
    ("Greeklish · WinoGrande el (MT)",         "ilspgreekwinogrande_greeklish_fixed", 5, RAW, "ilspgreekwinogrande_greeklish_fixed", "acc,none"),
    ("Greeklish · XNLI el",                    "xnli_el_greeklish_fixed", 0, RAW, "xnli_el_greeklish_fixed", "acc,none"),
    ("Greeklish · TruthfulQA el mc2",          "ilspgreektruthfulqa_mc2_greeklish_fixed", 0, RAW, "ilspgreektruthfulqa_mc2_greeklish_fixed", "acc,none"),
    ("Greeklish · Global-MMLU el",             "global_mmlu_full_el_greeklish_fixed", 5, RAW, "global_mmlu_full_el_greeklish_fixed", "acc,none"),
    ("Greeklish · XQuAD el · F1",              "xquad_el_greeklish_fixed", 0, OFF, "xquad_el_greeklish_fixed", "f1,none"),
    ("Greeklish · FLORES en→el · chrF",        "ilspgreekflores_en_el_greeklish_fixed", 0, OFF, "ilspgreekflores_en_el_greeklish_fixed", "chrf,none"),
    ("Greeklish · FLORES el→en · chrF",        "ilspgreekflores_el_en_greeklish_fixed", 0, OFF, "ilspgreekflores_el_en_greeklish_fixed", "chrf,none"),
]


def load(root: str) -> dict[tuple[str, str], dict]:
    """(model, run folder) -> {"<result key>|<metric>": value}."""
    out = {}
    for f in sorted(glob.glob(os.path.join(root, "*", "*", "*", "results_*.json"))):
        model, run = f[len(root) + 1:].split(os.sep)[:2]
        if raw_only(model) and (parse_run_name(run) or {}).get("template") == "chat":
            continue                                         # a base model is read from its raw runs only
        r = json.load(open(f))
        out[(model, run)] = {f"{task}|{k}": v for task, m in r["results"].items() for k, v in m.items()
                             if isinstance(v, (int, float))}
    return out


def first_n_score(root: str, model: str, run: str, task: str, metric: str, n: int) -> float | None:
    """Mean of `metric` over the first n docs of every subtask of `task`, read from the logged samples: the same
    items an lm-eval `--limit n` run scores."""
    field, flt = metric.split(",")
    hits = []
    for f in glob.glob(os.path.join(root, model, run, "*", f"samples_{task}_*.jsonl")):
        hits += [r[field] for r in map(json.loads, open(f)) if r["doc_id"] < n and r.get("filter", flt) == flt]
    return sum(hits) / len(hits) if hits else None


def blocks(protocol: str) -> list[tuple[str, int, str, list]]:
    """METRICS grouped into (task, shots, mode, rows). The raw protocol shows the chat blocks of the tasks that have
    no raw block of their own (the open-ended and reasoning tasks) as raw completion: the base-model protocol."""
    own_raw = {(t, s) for _, t, s, mode, *_ in METRICS if mode == RAW}
    out = []
    for row in METRICS:
        task, shots, mode = row[1], row[2], row[3]
        if protocol == "raw":
            if mode != OFF or (task, shots) in own_raw:
                continue
            mode = RAW
        if not out or out[-1][:3] != (task, shots, mode):
            out.append((task, shots, mode, []))
        out[-1][3].append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs", help="folder that holds eval/ (default: runs), as in the other tools")
    ap.add_argument("--root", help="the eval folder itself, instead of --runs")
    ap.add_argument("--protocol", choices=["chat", "raw"], default="chat",
                    help="chat = the campaign protocol (chat template for generation); raw = the open-ended and "
                         "reasoning tasks as raw completion, the base-model protocol. Never mix them.")
    ap.add_argument("--csv"); ap.add_argument("--md")
    args = ap.parse_args()
    root = proj(args.root) if args.root else os.path.join(proj(args.runs), "eval")
    vals = load(root)
    models = [m for m in MODEL_ORDER if any(k[0] == m for k in vals)]
    settings = {}                                            # (task, shots, mode) -> {run folder: parsed name}
    for _, run in vals:
        p = parse_run_name(run)
        if p:
            mode = RAW if p["template"] == "raw" else f"chat__think-{p['think']}"
            settings.setdefault((p["task"], p["shots"], mode), {})[run] = p

    rows = []
    for task, shots, mode, block in blocks(args.protocol):
        found = settings.get((task, shots, mode), {})
        for run, p in sorted(found.items(), key=lambda kv: (kv[1]["limit"] or 0, -(kv[1]["cap"] or 0))):
            tag = ", ".join(x for x in (f"cap{p['cap']}" if p["cap"] else "", f"limit{p['limit']}" if p["limit"] else "") if x)
            for label, _, _, _, key, metric, *first_n in block:
                if first_n and p["limit"]:
                    continue                                 # a capped run has nothing beyond its first items
                cells = []
                for m in models:
                    v = vals.get((m, run), {}).get(f"{key}|{metric}")
                    if first_n and v is not None:
                        v = first_n_score(root, m, run, key, metric, first_n[0])
                    cells.append(v)
                if any(v is not None for v in cells):
                    rows.append((label + (f" [{tag}]" if tag and not label.startswith("  ") else ""), str(shots), cells))

    if not rows:
        raise SystemExit(f"no results under {root} for a row of the table")
    w = max(len(r[0]) for r in rows) + 1
    cw = [max(10, len(m)) for m in models]
    head = f"{'metric':<{w}} {'shot':>4} " + " ".join(f"{m:>{c}}" for m, c in zip(models, cw))
    print(head); print("-" * len(head))
    for label, shot, cells in rows:
        print(f"{label:<{w}} {shot:>4} " + " ".join(f"{'-':>{c - 4}}    " if v is None else f"{v:>{c}.4f}"
                                                    for v, c in zip(cells, cw)))

    if args.csv:
        with open(proj(args.csv), "w", newline="") as fh:
            out = csv.writer(fh); out.writerow(["metric", "n_shot", *models])
            for label, shot, cells in rows:
                out.writerow([label.strip(), shot, *["" if v is None else round(v, 4) for v in cells]])
        print(f"\ncsv -> {args.csv}")
    if args.md:
        with open(proj(args.md), "w") as fh:
            fh.write("| metric | shot | " + " | ".join(models) + " |\n")
            fh.write("|---|---|" + "---|" * len(models) + "\n")
            for label, shot, cells in rows:
                fh.write(f"| {label.strip()} | {shot} | " + " | ".join("-" if v is None else f"{v:.4f}" for v in cells) + " |\n")
        print(f"md -> {args.md}")


if __name__ == "__main__":
    main()
