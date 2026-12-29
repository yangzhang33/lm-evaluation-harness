"""Every evaluation number in one long-format table: reports/eval_results/all_scores.csv.

    python -m greekeval.export_scores [--runs runs] [--out reports/eval_results/all_scores.csv]

Reads every lm-eval results json under <runs>/eval and writes one row per (model, run, task, metric): value, stderr,
shots, sample count, item limit, generation cap, and how the task was scored. The per-run jsons stay in runs/
(git-ignored); this file is the version-controlled record.

Columns
  model               registry key (the folder under <runs>/eval/)
  run                 the run's folder name: <task>__fs<shots>__<raw|chat>[__think-on|off][__cap<N>][__limit<N>]
  task                lm-eval task or subtask (e.g. greekmmlu, greekmmlu_stem, greekmmlu_law)
  metric, value, stderr
  scoring             loglik = rank the options' likelihood; generate = the model writes the answer
  template            raw = plain few-shot prompt; chat = the model's chat template
  think               closed / open = state of the think block; none = the model has no think block; n/a = no template
  n_shot, n_samples, limit (per-subtask cap, empty = full set)
  max_gen_toks        the generation cap that took effect (empty for loglik)
  fewshot             multiturn / one-turn: how the exemplars were given under the chat template (a template that
                      cannot hold several turns gets them inside one user turn); empty without exemplars or template
  note                known caveats
Everything but `note` is read from the results json itself, so a run made without the driver is described the same way.
Left out: the chat-template runs of a model whose registry entry has no `turn_end` (a base model runs raw prompts
only); their folders stay on disk, and the tool prints how many it left out.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os

from .models import raw_only
from .paths import proj
from .plan import model_args_of, parse_run_name, settings_from_results, top_level_tasks, subtree

OUT = "reports/eval_results/all_scores.csv"
NOTES = {"ilspgreekmgsm__fs8__chat__think-off__cap256":
         "lm-eval's 256-token default cuts Greek chain-of-thought answers; use the cap2048 run"}
FIELDS = ["model", "run", "task", "metric", "value", "stderr", "scoring", "template", "think",
          "n_shot", "n_samples", "limit", "max_gen_toks", "fewshot", "note"]


def protocol(r: dict) -> dict:
    """scoring, template, think, max_gen_toks and fewshot of a results json (one top-level task)."""
    s, margs = settings_from_results(r, top_level_tasks(r)[0]), model_args_of(r)
    if s["template"] == "raw":
        think = "n/a"
    elif s["think"] == "on":
        think = "open"
    elif margs.get("enable_thinking") is False or "chat_template_suffix" in margs:
        think = "closed"
    else:
        think = "none"
    fewshot = ""
    if s["template"] == "chat" and s["shots"] > 0:
        fewshot = "one-turn" if r.get("fewshot_as_multiturn") is False else "multiturn"
    return dict(scoring="generate" if s["generative"] else "loglik", template=s["template"], think=think,
                max_gen_toks="" if s["cap"] is None else s["cap"], fewshot=fewshot)


def latest_results(root: str) -> dict[tuple[str, str], str]:
    out = {}
    for f in glob.glob(f"{root}/*/*/**/results_*.json", recursive=True):
        model, run = os.path.relpath(f, root).split(os.sep)[:2]
        if (model, run) not in out or f > out[(model, run)]:
            out[(model, run)] = f
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs", help="folder that holds eval/ (default: runs)")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    rows, left_out = [], []
    for (model, run), f in sorted(latest_results(proj(os.path.join(args.runs, "eval"))).items()):
        if raw_only(model) and (parse_run_name(run) or {}).get("template") == "chat":
            left_out.append(model)                           # a base model is read from its raw runs only
            continue
        r = json.load(open(f))
        shots, ns, limit = r.get("n-shot", {}) or {}, r.get("n-samples", {}) or {}, (r.get("config") or {}).get("limit")
        how = protocol(r)
        for task, metrics in r["results"].items():
            for key, val in metrics.items():
                if not isinstance(val, (int, float)) or "_stderr" in key or key in ("sample_count", "sample_len"):
                    continue                                 # the item count is the n_samples column, not a score
                name, _, flt = key.partition(",")
                se = metrics.get(f"{name}_stderr,{flt}")
                leaves = [t for t in subtree(r, task) if isinstance(ns.get(t), dict)]      # a group: its subjects
                n_shot = shots.get(task, "")
                if n_shot == "" and len({shots.get(t) for t in leaves}) == 1:
                    n_shot = shots.get(leaves[0], "")
                rows.append({
                    "model": model, "run": run, "task": task, "metric": key,
                    "value": round(float(val), 6),
                    "stderr": "" if not isinstance(se, (int, float)) or math.isnan(se) else round(float(se), 6),
                    "n_shot": n_shot, "n_samples": sum(ns[t].get("effective", 0) for t in leaves) if leaves else "",
                    "limit": "" if limit is None else int(limit), "note": NOTES.get(run, ""), **how,
                })
    out = proj(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    print(f"{args.out}: {len(rows)} rows, {len({r['model'] for r in rows})} models, "
          f"{len({(r['model'], r['run']) for r in rows})} (model, run) folders")
    if left_out:
        print("left out, chat-template runs of models without `turn_end` in the registry (base models): "
              + ", ".join(f"{m} {left_out.count(m)}" for m in dict.fromkeys(left_out)))


if __name__ == "__main__":
    main()
