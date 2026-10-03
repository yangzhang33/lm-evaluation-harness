"""Re-file lm-eval results into the toolkit's layout: one folder per task, named after the settings.

    python -m greekeval.migrate_layout SRC [SRC ...] --dst runs/eval [--map FILE] [--copy] [--dry-run]

Each SRC is a folder of the shape <SRC>/<model>/<anything>/<lm-eval's model-path folder>/results_*.json, e.g. the
group-based runs/eval and runs/eval_think of earlier versions, or an --output_path tree written with plain lm-eval.
For every results file, each top-level task gets its own folder <dst>/<model>/<run name>/<model-path folder>/, the
name built from what the file records (plan.name_from_results): task, shots, template, think state, generation cap,
item limit. A file holding several tasks is split: every task keeps its own entries of the per-task sections and a
`migrated_from` note; a single-task file is linked unchanged. Sample files are hard-linked (or copied with --copy).

The sources are never modified. Nothing is overwritten: a run folder that already exists in <dst>, or two sources
that give one model the same run name, stop the migration before anything is written.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import shutil

from .paths import proj
from .plan import name_from_results, subtree, top_level_tasks

PER_TASK = ("results", "groups", "group_subtasks", "configs", "versions", "n-shot", "higher_is_better", "n-samples",
            "task_hashes")


def split_results(r: dict, task: str, origin: str) -> dict:
    keep = set(subtree(r, task))
    out = {k: ({t: v for t, v in val.items() if t in keep} if k in PER_TASK and isinstance(val, dict) else val)
           for k, val in r.items()}
    out["migrated_from"] = {"path": origin, "tasks_in_original_call": top_level_tasks(r),
                            "note": "total_evaluation_time_seconds is that of the whole original call"}
    return out


def plan_moves(src: str, dst: str) -> tuple[list[dict], list[str]]:
    """Everything to create, without touching the disk: (moves, problems)."""
    moves, problems = [], []
    for model in sorted(os.listdir(src)):
        mdir = os.path.join(src, model)
        if not os.path.isdir(mdir):
            continue
        for group in sorted(os.listdir(mdir)):
            gdir = os.path.join(mdir, group)
            inners = [d for d in sorted(os.listdir(gdir)) if os.path.isdir(os.path.join(gdir, d))] if os.path.isdir(gdir) else []
            if not inners or not glob.glob(os.path.join(gdir, "*", "results_*.json")):
                continue                                             # not a results folder (logs, tables, ...)
            for inner in inners:
                idir = os.path.join(gdir, inner)
                results = sorted(glob.glob(os.path.join(idir, "results_*.json")))
                if len(results) != 1:
                    problems.append(f"{idir}: {len(results)} results files, expected 1")
                    continue
                with open(results[0], encoding="utf-8") as fh:
                    r = json.load(fh)
                samples = {os.path.basename(f)[len("samples_"):].rsplit("_", 1)[0]: f
                           for f in glob.glob(os.path.join(idir, "samples_*.jsonl"))}
                used, tops = set(), top_level_tasks(r)
                for task in tops:
                    try:
                        name = name_from_results(r, task)
                    except AssertionError as e:
                        problems.append(f"{results[0]}: {task}: {e}")
                        continue
                    leaves = [t for t in subtree(r, task) if t in r.get("configs", {})]
                    missing = [t for t in leaves if t not in samples]
                    if missing:
                        problems.append(f"{idir}: no samples file for {missing[:3]}")
                    used |= set(leaves)
                    moves.append(dict(model=model, src=src, group=group, task=task, run=name, results=results[0],
                                      split=len(tops) > 1, samples=[samples[t] for t in leaves if t in samples],
                                      target=os.path.join(dst, model, name, inner)))
                extra = sorted(set(os.listdir(idir)) - {os.path.basename(results[0])}
                               - {os.path.basename(samples[t]) for t in used if t in samples})
                if extra:
                    problems.append(f"{idir}: files that belong to no task: {extra[:3]}")
    return moves, problems


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", nargs="+", help="result trees to re-file (never modified)")
    ap.add_argument("--dst", required=True, help="the eval folder of the new layout, e.g. runs/eval")
    ap.add_argument("--map", help="write a csv of old folder -> new folder here")
    ap.add_argument("--copy", action="store_true", help="copy the sample files instead of hard-linking them")
    ap.add_argument("--dry-run", action="store_true", help="report what would be created, write nothing")
    args = ap.parse_args()
    dst = proj(args.dst)
    moves, problems = [], []
    for s in args.src:
        m, p = plan_moves(proj(s), dst)
        moves += m; problems += p
    seen = {}
    for mv in moves:
        key = (mv["model"], mv["run"])
        if key in seen:
            problems.append(f"{mv['model']}/{mv['run']}: made twice, from {seen[key]} and {mv['src']}/{mv['model']}/{mv['group']}")
        seen[key] = f"{mv['src']}/{mv['model']}/{mv['group']}"
        if os.path.exists(os.path.dirname(mv["target"])):
            problems.append(f"{os.path.dirname(mv['target'])} already exists")
    print(f"{len(moves)} runs from {len({(m['src'], m['model'], m['group']) for m in moves})} folders, "
          f"{sum(len(m['samples']) for m in moves)} sample files, {sum(m['split'] for m in moves)} from split results files")
    if problems:
        raise SystemExit("nothing written:\n  " + "\n  ".join(problems))
    if args.map and not args.dry_run:
        os.makedirs(os.path.dirname(proj(args.map)), exist_ok=True)
        with open(proj(args.map), "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh); w.writerow(["model", "old_folder", "task", "new_folder"])
            for mv in moves:
                w.writerow([mv["model"], f"{os.path.basename(os.path.normpath(mv['src']))}/{mv['model']}/{mv['group']}",
                            mv["task"], f"{os.path.basename(os.path.normpath(dst))}/{mv['model']}/{mv['run']}"])
    if args.dry_run:
        for mv in moves:
            print(f"  {os.path.basename(os.path.normpath(mv['src']))}/{mv['model']}/{mv['group']} [{mv['task']}] -> {mv['model']}/{mv['run']}")
        return
    place = shutil.copy2 if args.copy else os.link
    for mv in moves:
        os.makedirs(mv["target"])
        target = os.path.join(mv["target"], os.path.basename(mv["results"]))
        if mv["split"]:
            with open(mv["results"], encoding="utf-8") as fh:
                r = json.load(fh)
            with open(target, "w", encoding="utf-8") as fh:
                json.dump(split_results(r, mv["task"], os.path.relpath(mv["results"], os.path.dirname(os.path.normpath(mv["src"])))),
                          fh, indent=2, ensure_ascii=False, default=str)
        else:
            place(mv["results"], target)
        for f in mv["samples"]:
            place(f, os.path.join(mv["target"], os.path.basename(f)))
    print(f"written under {dst}")


if __name__ == "__main__":
    main()
