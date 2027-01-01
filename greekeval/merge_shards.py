"""Join the N shards of a line (run_suite --shard K/N) into the line's own folder, as one run of the whole task.

    python -m greekeval.merge_shards --runs runs --models <key> [<key> ...] --run <run name> --of N [--check]

Reads <runs>/shards/<model>/<run name>__shard<K>of<N>/ for K = 1..N and writes <runs>/eval/<model>/<run name>/, with
one results file and one samples file laid out as lm-eval writes them, so that collect, the export and the checks
read it like any other run, plus MERGED.md saying what it was made from.

What it checks before it writes anything:
  - every shard is there, holds exactly one results file, and was made with the settings the line's name states;
  - the shards agree on every setting that is not the item selection: model, model args, generation settings,
    batch size, seeds, task configuration and version;
  - each shard holds exactly its own items (lm-eval stores an item of a --samples run under its index in the task),
    and the document stored with every item is the task's document at that index;
  - the shards together hold every item of the task exactly once, under every filter.
Then every metric is recomputed from the per-item scores with lm-eval's own aggregation (mean) and standard error
(sample standard deviation / sqrt n). A task whose metrics are not aggregated by the mean is refused.
--check does all of it and writes nothing.
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import math
import os
import sys

from .paths import HARNESS, proj
from .plan import name_from_results
from .run_suite import shard_ids

# settings that may differ between shards without changing how an item is scored
PER_SHARD = {"device", "batch_sizes", "limit"}


def one(pattern: str, what: str) -> str:
    fs = sorted(glob.glob(pattern, recursive=True))
    if len(fs) != 1:
        raise SystemExit(f"{what}: {len(fs)} files match {pattern}")
    return fs[0]


def task_docs(task: str) -> list:
    if HARNESS not in sys.path:
        sys.path.insert(0, HARNESS)
    import logging
    logging.disable(logging.WARNING)
    from lm_eval.tasks import TaskManager, get_task_dict
    t = get_task_dict([task], TaskManager())[task]
    logging.disable(logging.NOTSET)
    return list(t.eval_docs)


def canon(x) -> str:
    return json.dumps(x, sort_keys=True, ensure_ascii=False, default=str)


def mean(a: list[float]) -> float:
    return sum(a) / len(a)


def mean_stderr(a: list[float]) -> float:        # lm_eval.api.metrics.mean_stderr
    mu = mean(a)
    return math.sqrt(sum((x - mu) ** 2 for x in a) / (len(a) - 1)) / math.sqrt(len(a))


def merge(runs: str, model: str, run: str, n: int, check_only: bool) -> None:
    shards = [os.path.join(runs, "shards", model, f"{run}__shard{k}of{n}") for k in range(1, n + 1)]
    missing = [s for s in shards if not os.path.isdir(s)]
    if missing:
        raise SystemExit(f"{model}/{run}: shards missing: {', '.join(os.path.basename(s) for s in missing)}")
    target = os.path.join(runs, "eval", model, run)
    if glob.glob(os.path.join(target, "**", "results_*.json"), recursive=True) and not check_only:
        raise SystemExit(f"{target} already holds results: not overwritten")

    res, smp, meta = [], [], []
    for k, s in enumerate(shards, 1):
        rf = one(os.path.join(s, "**", "results_*.json"), os.path.basename(s))
        r = json.load(open(rf, encoding="utf-8"))
        if name_from_results(r) != run:
            raise SystemExit(f"{s}: its results were made as {name_from_results(r)}, not {run}")
        task = next(iter(r["results"]))
        if len(r["results"]) != 1 or r.get("group_subtasks"):
            raise SystemExit(f"{s}: not a single task")
        sf = one(os.path.join(s, "**", f"samples_{task}_*.jsonl"), os.path.basename(s))
        m = json.load(open(os.path.join(s, "shard.json"), encoding="utf-8")) if os.path.exists(os.path.join(s, "shard.json")) else None
        res.append((rf, r)); smp.append([json.loads(line) for line in open(sf, encoding="utf-8")]); meta.append(m)

    task = next(iter(res[0][1]["results"]))
    r0 = res[0][1]
    for key in ("configs", "versions", "n-shot", "higher_is_better", "fewshot_as_multiturn", "chat_template_sha",
                "system_instruction_sha", "model_name", "model_name_sanitized"):
        vals = {canon(r.get(key)) for _, r in res}
        if len(vals) > 1:
            raise SystemExit(f"{model}/{run}: the shards differ in {key}")
    cfg_keys = set().union(*(r["config"].keys() for _, r in res)) - PER_SHARD
    for key in sorted(cfg_keys):
        vals = {canon(r["config"].get(key)) for _, r in res}
        if len(vals) > 1:
            raise SystemExit(f"{model}/{run}: the shards differ in config.{key}: {sorted(vals)}")
    aggs = {m["metric"]: m.get("aggregation") for m in r0["configs"][task].get("metric_list", [])}
    if any(a != "mean" for a in aggs.values()):
        raise SystemExit(f"{task}: metrics {aggs} are not all aggregated by the mean; this tool does not join them")

    docs = task_docs(task)
    size = len(docs)
    merged, seen = [], {}
    for k, rows in enumerate(smp, 1):
        ids = shard_ids(size, k, n)
        if meta[k - 1] and meta[k - 1]["doc_ids"] != ids:
            raise SystemExit(f"shard {k}: its shard.json lists other items than i % {n} == {k - 1}")
        idset = set(ids)
        stored = {row["doc_id"] for row in rows}
        if stored != idset:
            raise SystemExit(f"shard {k}: it holds {len(stored - idset)} items that are not its own and lacks "
                             f"{len(idset - stored)} of its {len(ids)} items (i % {n} == {k - 1})")
        for row in rows:
            orig = row["doc_id"]
            if canon(row["doc"]) != canon(docs[orig]):
                raise SystemExit(f"shard {k}: the document stored as item {orig} is not item {orig} of {task}")
            key = (orig, row["filter"])
            if key in seen:
                raise SystemExit(f"item {orig} under filter {row['filter']} is in shard {seen[key]} and shard {k}")
            seen[key] = k
            merged.append(row)
    filters = sorted({f for _, f in seen})
    for f in filters:
        have = {i for i, ff in seen if ff == f}
        if have != set(range(size)):
            raise SystemExit(f"filter {f}: {size - len(have)} of {size} items are in no shard")
    merged.sort(key=lambda x: (x["doc_id"], filters.index(x["filter"])))

    out = dict(r0["results"][task])
    for f in filters:
        rows = [x for x in merged if x["filter"] == f]
        for metric in aggs:
            vals = [float(x[metric]) for x in rows]
            out[f"{metric},{f}"] = mean(vals)
            out[f"{metric}_stderr,{f}"] = mean_stderr(vals)
    out["sample_len"] = size

    print(f"{model}/{run}: {n} shards, {size} items, " +
          ", ".join(f"{k} {v:.4f}" for k, v in out.items() if "," in k and "_stderr" not in k))
    if check_only:
        return
    r = json.loads(json.dumps(r0))
    r["results"] = {task: out}
    r["n-samples"] = {task: {"original": size, "effective": size}}
    r["total_evaluation_time_seconds"] = str(sum(float(x["total_evaluation_time_seconds"]) for _, x in res))
    r["merged_from"] = [{"shard": os.path.basename(s), "items": f"i % {n} == {k - 1}",
                         "results_file": os.path.basename(rf), "date": x["date"],
                         "total_evaluation_time_seconds": x["total_evaluation_time_seconds"]}
                        for k, (s, (rf, x)) in enumerate(zip(shards, res), 1)]
    assert name_from_results(r) == run
    stamp = datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S.%f")
    sub = os.path.join(target, r0["model_name_sanitized"])
    os.makedirs(sub, exist_ok=True)
    with open(os.path.join(sub, f"samples_{task}_{stamp}.jsonl"), "w", encoding="utf-8") as fh:
        for x in merged:
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(os.path.join(sub, f"results_{stamp}.json"), "w", encoding="utf-8") as fh:
        json.dump(r, fh, indent=2, ensure_ascii=False)
    with open(os.path.join(target, "MERGED.md"), "w", encoding="utf-8") as fh:
        fh.write(f"# {run}: joined from {n} shards\n\nMade by `python -m greekeval.merge_shards` on "
                 f"{datetime.datetime.now():%Y-%m-%d %H:%M}. Shard K holds the items i of {task} with i % {n} == K-1; "
                 f"each shard was one lm-eval run with the same settings. Scores recomputed from the {size} per-item "
                 "scores (mean, and lm-eval's standard error).\n\n| shard | items | results file |\n|---|---:|---|\n")
        for k, (s, (rf, x)) in enumerate(zip(shards, res), 1):
            fh.write(f"| {os.path.basename(s)} | {len(shard_ids(size, k, n))} | {os.path.basename(rf)} |\n")
    print(f"  -> {target}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs", help="folder that holds shards/ and eval/ (default: runs)")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--run", required=True, help="the line's run name, without the __shard suffix")
    ap.add_argument("--of", type=int, required=True, help="N, the number of shards")
    ap.add_argument("--check", action="store_true", help="check and print the joined scores; write nothing")
    args = ap.parse_args()
    for m in args.models:
        merge(proj(args.runs), m, args.run, args.of, args.check)


if __name__ == "__main__":
    main()
