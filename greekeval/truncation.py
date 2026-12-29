"""Truncation rate of generative runs: the share of answers that ran into the generation cap.

    python -m greekeval.truncation [--runs runs]                 # every think-on run of every model
    python -m greekeval.truncation --all                         # every generative run, think off and raw too
    python -m greekeval.truncation --models <key> [<key> ...] [--csv reports/eval_results/truncation.csv]

An answer cut by the cap is scored as wrong, and how often that happens differs from model to model: with the think
block open one model reasons for a few hundred tokens and another for thousands. A think-on score is therefore
reported with its truncation rate, per model and per task. This tool reads the logged samples and each model's own
tokenizer (the registry's `tokenizer`, else `path`) and writes nothing into the run folders.

What counts as truncated:
  think on     the stored response, tokenised again, is within 16 tokens of the cap. lm-eval strips a closed think
               block before it stores the response, so a stored response that long is one whose block never closed:
               the reasoning itself filled the cap, and it is what got scored.
  think off,   the stored response has at least `cap` tokens.
  raw
Not seen here: with the think block open, an answer whose block did close but which was then cut by the cap (long
reasoning followed by a long answer). Only the part after the block is stored, so its length does not show the cut.
That matters for tasks with long answers (the IFEvals) more than for tasks that end in a letter or a number.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os

from .failure_profile import load_tokenizer, response_of
from .models import MODELS
from .paths import proj
from .plan import parse_run_name

SLACK = 16      # tokens: the tags and whitespace lm-eval strips around a think block that never closed


def truncation(run_dir: str, tok, cap: int, think_on: bool) -> tuple[int, int] | None:
    """(items, truncated) over the samples of one run folder, or None when it has no samples."""
    files = sorted(glob.glob(os.path.join(run_dir, "**", "samples_*.jsonl"), recursive=True))
    if not files:
        return None
    near = cap - SLACK if think_on else cap
    n = cut = 0
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                n += 1
                cut += len(tok.encode(response_of(json.loads(line)), add_special_tokens=False).ids) >= near
    return n, cut


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs", help="folder that holds eval/ (default: runs)")
    ap.add_argument("--models", nargs="+", metavar="KEY", help="registry keys (default: every model folder)")
    ap.add_argument("--all", action="store_true", help="every generative run, not only the think-on ones")
    ap.add_argument("--csv", help="also write the table to this file")
    args = ap.parse_args()
    root = os.path.join(proj(args.runs), "eval")
    models = args.models or sorted(d for d in (os.listdir(root) if os.path.isdir(root) else [])
                                   if os.path.isdir(os.path.join(root, d)))
    rows, notes = [], []
    for m in models:
        if m not in MODELS:
            notes.append(f"{m}: not in the model registry, so its tokenizer is unknown; left out")
            continue
        runs = []
        for run in sorted(os.listdir(os.path.join(root, m))) if os.path.isdir(os.path.join(root, m)) else []:
            p = parse_run_name(run)
            if p and p["cap"] and (args.all or p["think"] == "on"):
                runs.append((run, p))
        if not runs:
            continue
        tok = load_tokenizer(MODELS[m].get("tokenizer") or MODELS[m]["path"])
        for run, p in runs:
            got = truncation(os.path.join(root, m, run), tok, p["cap"], p["think"] == "on")
            if got is None:
                notes.append(f"{m}/{run}: no samples files")
                continue
            n, cut = got
            rows.append(dict(model=m, task=p["task"], run=run, cap=p["cap"], items=n, truncated=cut,
                             truncation_rate=round(cut / n, 4) if n else ""))
    if not rows:
        raise SystemExit(f"no {'generative' if args.all else 'think-on'} run with samples under {root}"
                         + "".join("\n  " + x for x in notes))
    w, wr = max(len(r["model"]) for r in rows) + 1, max(len(r["run"]) for r in rows) + 1
    head = f"{'model':<{w}}{'run':<{wr}}{'cap':>7}{'items':>8}{'truncated':>11}{'rate':>8}"
    print(head); print("-" * len(head))
    for r in rows:
        print(f"{r['model']:<{w}}{r['run']:<{wr}}{r['cap']:>7}{r['items']:>8}{r['truncated']:>11}{r['truncation_rate']:>8.1%}")
    for x in notes:
        print("note:", x)
    if args.csv:
        with open(proj(args.csv), "w", newline="", encoding="utf-8") as fh:
            out = csv.DictWriter(fh, fieldnames=list(rows[0])); out.writeheader(); out.writerows(rows)
        print(f"csv -> {args.csv}")


if __name__ == "__main__":
    main()
