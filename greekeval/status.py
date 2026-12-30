"""Ground-truth status of the evaluation campaign, read off the filesystem rather than off driver logs.

    python -m greekeval.status              # per model: runs of the plan done, other runs, problems
    python -m greekeval.status --watch 300  # rewrite <runs>/eval/STATUS.md every 5 minutes
    python -m greekeval.status --runs runs/smoke --limit 1    # a folder of trial runs made with --limit 1

A run counts as done when its folder holds a `results_*.json`; that is the same test the driver uses to skip work.
Which run is done or still to do, line by line, is `run_suite --list`. This tool looks at the tree as a whole: every
folder must be a model key, then a run name, and the results inside must have been made the way the name says.
Live processes are found by inspecting /proc and keeping only entries whose executable really is python: matching on
the command line alone also matches the shell that launched the driver.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

from .models import MODELS
from .paths import CONFIG_DIR, proj
from .plan import known_tasks, load_plan, name_from_results, parse_run_name, plan_path

NOT_MODELS = {"logs"}          # folders allowed next to the model folders
MODEL_RECORDS = {"logs", "timing.tsv", "NOT_RUN.md"}   # a model's own records, allowed inside its folder next to its runs


def live_drivers() -> list[dict]:
    """Python processes running the driver or lm-eval, with the (model, run) each one is writing to, read out of
    its --output_path. Shells are excluded by construction: only processes whose executable is python are kept."""
    out = []
    if not os.path.isdir("/proc"):                       # not Linux: no process table to read
        return out
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            exe = os.path.realpath(f"/proc/{pid}/exe")
            if "python" not in os.path.basename(exe):
                continue
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().decode(errors="replace").replace("\0", " ").strip()
        except (OSError, PermissionError):
            continue
        if not any(k in cmd for k in ("lm_eval", "greekeval.run_suite", "greekeval.judge.generate")):
            continue
        parts = cmd.split()
        gpu = next((c for c in parts if c.startswith("cuda:")), "")
        model = run = where = ""
        if "--output_path" in parts:                     # .../eval/<model>/<run>
            where = parts[parts.index("--output_path") + 1]
            if not os.path.isabs(where):                 # relative to that process's directory, not to ours
                try:
                    where = os.path.join(os.readlink(f"/proc/{pid}/cwd"), where)
                except OSError:
                    pass
            where = os.path.abspath(where)
            model, run = where.split(os.sep)[-2:]
        else:                                            # a driver / the judge generator: models are on the command line
            model = " ".join(p for p in parts if p in MODELS)
            if "greekeval.judge.generate" in cmd:
                run = "judge-gen"
        out.append(dict(pid=pid, gpu=gpu or "-", model=model, run=run, out=where))
    return sorted(out, key=lambda d: d["pid"])


def check_run(rdir: str, run: str, tasks: set[str]) -> tuple[str, str | None]:
    """(state, problem) of one run folder: ok / partial / dup, and what is wrong with it if anything."""
    files = glob.glob(os.path.join(rdir, "**", "results_*.json"), recursive=True)
    if not files:
        return "partial", "has no results json (a crashed or still-running job)"
    if len(files) > 1:
        return "dup", "holds more than one results json: delete the folder and re-run it"
    p = parse_run_name(run)
    if not p:
        return "ok", "is not a run name (<task>__fs<N>__raw|chat...): re-file it with greekeval.migrate_layout"
    if p["task"] not in tasks:
        return "ok", f"is a run of {p['task']}, a task that no plan file in config/ names"
    try:
        with open(files[0], encoding="utf-8") as fh:
            made_as = name_from_results(json.load(fh), p["task"])
    except (AssertionError, KeyError) as e:
        return "ok", f"its results cannot be read as a run of {p['task']} ({e})"
    return "ok", None if made_as == run else f"holds results made as {made_as}"


def render(plan: list[dict], known: set[str], runs_root: str, limit: int | None = None) -> str:
    root, live = os.path.abspath(os.path.join(runs_root, "eval")), live_drivers()
    inflight = {(d["model"], d["run"]) for d in live if d["out"] and os.path.dirname(os.path.dirname(d["out"])) == root}
    names, problems, rows = [r["name"] + (f"__limit{limit}" if limit else "") for r in plan], [], []
    for d in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        if os.path.isdir(os.path.join(root, d)) and d not in MODELS and d not in NOT_MODELS:
            problems.append(f"{d}/ is not a model key of the registry")
    for m in MODELS:
        mdir = os.path.join(root, m)
        # a model folder may also hold the model's own records: timing.tsv and logs/ (not runs)
        have = sorted(d for d in os.listdir(mdir) if d not in MODEL_RECORDS and os.path.isdir(os.path.join(mdir, d))) \
            if os.path.isdir(mdir) else []
        if not have and not any(mm == m for mm, _ in inflight):
            continue
        states = {}
        for run in have:
            states[run], problem = check_run(os.path.join(mdir, run), run, known)
            if (m, run) in inflight:
                states[run] = "running"
            elif problem:
                problems.append(f"{m}/{run} {problem}")
        for mm, run in inflight:           # lm-eval creates the run folder only when it writes the results
            if mm == m:
                states[run] = "running"
        # the plan's lines that apply to the model: no think-on line without a think block, no chat line without
        # `turn_end` (a base model runs raw prompts only). A folder of a line that does not apply is an "other run".
        mine = [n for n in names
                if not (parse_run_name(n)["think"] == "on" and not MODELS[m].get("think"))
                and not (parse_run_name(n)["template"] == "chat" and not MODELS[m].get("turn_end"))]
        todo = [n for n in mine if n not in states]
        done = sum(states.get(n) == "ok" for n in mine)
        other = sum(1 for run, s in states.items() if run not in mine and s == "ok")
        rows.append((m, f"{done}/{done + len(todo) + sum(states.get(n) in ('partial', 'dup', 'running') for n in mine)}",
                     str(len(todo)), str(sum(states.get(n) == "running" for n in mine)), str(other)))
    w = max([len(r[0]) for r in rows] + [5]) + 1
    head = "model".ljust(w) + "plan done".rjust(11) + "to do".rjust(7) + "running".rjust(9) + "other runs".rjust(12)
    lines = [head, "-" * len(head)] + [m.ljust(w) + a.rjust(11) + b.rjust(7) + c.rjust(9) + d.rjust(12) for m, a, b, c, d in rows]
    lines += ["", "plan done = runs of the plan's lines that apply to the model; other runs = results that are no line of",
              "this plan (a task of another plan file, a cap or item limit it does not use, a commented-out line, a chat line",
              "of a model without `turn_end`).",
              "Line by line: run_suite --list.",
              "", f"live python jobs: {len(live)}"]
    for d in live:
        where = f"{d['model']}/{d['run']}" if d["run"] else f"driver for {d['model'] or '?'}"
        lines.append(f"  {d['pid']:>8}  {d['gpu']:7} {where}")
    if not live and any("no results json" in p for p in problems):
        problems.append("nothing is running, so the folders without results are dead, not in progress")
    if problems:
        lines += ["", "PROBLEMS:"] + [f"  - {p}" for p in problems]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", help="the plan to count against: plan_base.yaml or plan_instruct.yaml (default: "
                                   "config/plan.yaml, the short selection)")
    ap.add_argument("--runs", default="runs", help="folder that holds eval/ (default: runs)")
    ap.add_argument("--limit", type=int, help="the folder holds trial runs made with --limit N: count the plan's "
                                              "lines by their ...__limit<N> folders")
    ap.add_argument("--watch", type=int, metavar="SECONDS", help="loop, rewriting <runs>/eval/STATUS.md")
    ap.add_argument("--out", help="where --watch writes (default: <runs>/eval/STATUS.md)")
    args = ap.parse_args()
    path = plan_path(args.plan)
    plan, runs_root = load_plan(path), proj(args.runs)
    # a run of a task that no plan file names is a stranger; a task of another plan file is not
    known = known_tasks() | {r["task"] for r in plan + load_plan(path, commented=True)}
    out = proj(args.out) if args.out else os.path.join(runs_root, "eval", "STATUS.md")
    while True:
        text = f"# eval status — {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n```\n{render(plan, known, runs_root, args.limit)}\n```\n"
        if args.watch:
            tmp = out + ".tmp"
            with open(tmp, "w") as fh:
                fh.write(text)
            os.replace(tmp, out)          # readers never see a half-written file
        else:
            print(text)
            return
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
