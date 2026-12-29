"""Rescore finished greekmmlu_gen_boxed runs with the task's current extraction rule, from their logged samples.

    python -m greekeval.rescore_boxed                                  # every greekmmlu_gen_boxed* run of every model
    python -m greekeval.rescore_boxed runs/eval/<model>/<run> [...]    # these run folders
    python -m greekeval.rescore_boxed --csv reports/eval_results/boxed_rescored.csv

Since version 2.0 of the task (2026-12-29) a response that is nothing but one option letter counts; before, only the
letter inside a \\boxed{...} did. The samples of a run keep the raw responses, so a run made under the old rule is
scored again here without generating anything. Nothing is written into the run folders: the table is printed, and
written to --csv when asked.

Columns: `old` is the box-only rule (what a version 1.0 results file holds), `new` the current one. All values are
over every item of the run (the group score of greekmmlu_gen_boxed, which weights its subjects by size). `bare` is
the number of responses that count only under the new rule, `bare ok` how many of those are correct.
A run whose stored per-item scores do not match the box-only rule recomputed here is flagged: its samples were not
made by version 1.0 of the task (a version 2.0 run stores the new rule, and shows as `v2`).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os

from .paths import proj
from .plan import parse_run_name

TASK = "greekmmlu_gen_boxed"


def rescore(run_dir: str) -> dict | None:
    """Old and new scores of one run folder, or None when it holds no samples of the task."""
    from lm_eval.tasks.greekmmlu_gen_boxed.utils import score        # the task's own rule: one source of truth

    files = sorted(glob.glob(os.path.join(run_dir, "**", f"samples_{TASK}_*.jsonl"), recursive=True))
    if not files:
        return None
    n = bare = bare_ok = mismatch = v2 = 0
    tot = dict.fromkeys(("exact_match", "parsed", "exact_match_boxed_only", "parsed_boxed_only"), 0.0)
    stored = {"exact_match": 0.0, "parsed": 0.0}
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                s = score(r["resps"][0][0], r["target"])
                n += 1
                for k in tot:
                    tot[k] += s[k]
                for k in stored:
                    stored[k] += r[k]
                if "exact_match_boxed_only" in r:                    # a version 2.0 run: it stores the new rule
                    v2 += 1
                    mismatch += (r["exact_match"], r["parsed"]) != (s["exact_match"], s["parsed"])
                else:
                    mismatch += (r["exact_match"], r["parsed"]) != (s["exact_match_boxed_only"], s["parsed_boxed_only"])
                bare += s["parsed"] > s["parsed_boxed_only"]
                bare_ok += s["exact_match"] > s["exact_match_boxed_only"]
    results = sorted(glob.glob(os.path.join(run_dir, "**", "results_*.json"), recursive=True))
    in_results = None
    if results:
        with open(results[-1], encoding="utf-8") as fh:
            in_results = (json.load(fh).get("results") or {}).get(TASK, {}).get("exact_match,boxed")
    return dict(n=n, files=len(files), bare=bare, bare_ok=bare_ok, mismatch=mismatch, v2=v2 == n and n > 0,
                old_em=tot["exact_match_boxed_only"] / n, new_em=tot["exact_match"] / n,
                old_parsed=tot["parsed_boxed_only"] / n, new_parsed=tot["parsed"] / n,
                stored_em=stored["exact_match"] / n, results_em=in_results)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="*", help="run folders (default: every greekmmlu_gen_boxed* run under <runs>/eval)")
    ap.add_argument("--runs", default="runs", help="folder that holds eval/ (default: runs)")
    ap.add_argument("--csv", help="also write the table to this file")
    args = ap.parse_args()
    root = os.path.join(proj(args.runs), "eval")
    folders = [proj(f) for f in args.folders] or sorted(glob.glob(os.path.join(root, "*", f"{TASK}__*")))
    rows, notes = [], []
    for d in folders:
        d = os.path.normpath(d)
        model, run = d.split(os.sep)[-2:]
        p = parse_run_name(run)
        if not p or p["task"] != TASK:
            notes.append(f"{model}/{run}: not a {TASK} run, left out")
            continue
        s = rescore(d)
        if s is None:
            notes.append(f"{model}/{run}: no samples files, cannot be rescored")
            continue
        if s["mismatch"]:
            notes.append(f"{model}/{run}: {s['mismatch']} of {s['n']} stored item scores differ from the rule recomputed here")
        if s["results_em"] is not None and abs(s["results_em"] - s["stored_em"]) > 1e-9:
            notes.append(f"{model}/{run}: its results file says exact_match {s['results_em']:.4f}, its samples give {s['stored_em']:.4f}")
        rows.append(dict(model=model, run=run[len(TASK) + 2:] + (" v2" if s["v2"] else ""), n=s["n"],
                         exact_match_old=round(s["old_em"], 4), exact_match_new=round(s["new_em"], 4),
                         parsed_old=round(s["old_parsed"], 4), parsed_new=round(s["new_parsed"], 4),
                         bare=s["bare"], bare_ok=s["bare_ok"]))
    if not rows:
        raise SystemExit("no greekmmlu_gen_boxed run with samples found" + "".join("\n  " + x for x in notes))
    w = max(len(r["model"]) for r in rows) + 1
    wr = max(len(r["run"]) for r in rows) + 1
    head = (f"{'model':<{w}}{'run (greekmmlu_gen_boxed__...)':<{max(wr, 31)}}{'items':>7}"
            f"{'em old':>9}{'em new':>9}{'diff':>8}{'parsed old':>12}{'parsed new':>12}{'bare':>7}{'bare ok':>9}")
    print(head); print("-" * len(head))
    for r in rows:
        print(f"{r['model']:<{w}}{r['run']:<{max(wr, 31)}}{r['n']:>7}{r['exact_match_old']:>9.4f}{r['exact_match_new']:>9.4f}"
              f"{r['exact_match_new'] - r['exact_match_old']:>+8.4f}{r['parsed_old']:>12.4f}{r['parsed_new']:>12.4f}"
              f"{r['bare']:>7}{r['bare_ok']:>9}")
    for x in notes:
        print("note:", x)
    if args.csv:
        with open(proj(args.csv), "w", newline="", encoding="utf-8") as fh:
            out = csv.DictWriter(fh, fieldnames=list(rows[0])); out.writeheader(); out.writerows(rows)
        print(f"csv -> {args.csv}")


if __name__ == "__main__":
    main()
