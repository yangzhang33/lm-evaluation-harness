"""Drive a Greek eval campaign: every model x every line of the plan, resumable.

    python -m greekeval.run_suite --list --models <key>                        # every run: its folder, done or todo
    python -m greekeval.run_suite --gpu 0 --models <key> [<key> ...]           # make the runs of the plan
    python -m greekeval.run_suite --gpu 0 --models <key> --plan plan_base.yaml                                    # a base model: raw prompts only
    python -m greekeval.run_suite --gpu 0 --models <key> --plan plan_instruct.yaml                                # an instruction- or chat-tuned model
    python -m greekeval.run_suite --gpu 0 --models <key> --plan plan_instruct.yaml --tasks greekmmlu ilspgreekmgsm   # only these tasks
    python -m greekeval.run_suite --gpu 0 --models org/name [key=/path/to/model]   # a model not in the registry yet
    python -m greekeval.run_suite --gpu 0 --models <key> --limit 1 --runs runs/smoke   # smoke test, 1 item per task or subject
    python -m greekeval.run_suite --dp 4 --models <key> --plan <plan> --tasks <run name> --shard 2/3   # one third of a line

What runs is decided by a plan file in config/ next to this package: one line per task and protocol; comment out
what you do not want. A campaign uses plan_base.yaml for a base model and
plan_instruct.yaml for an instruction- or chat-tuned one; the default, plan.yaml, is a short selection for a quick look.
Models come from the registry (models.py).
Each run lands in <runs>/eval/<model>/<run name>/, the name built from the settings (task, shots, raw or chat, think
on or off, generation cap, item limit; see plan.py). A run whose folder already holds a results json is skipped, so
a campaign is resumed by running the same command again.
--shard K/N runs only the items whose index i has i % N == K-1 (lm-eval's --samples, which stores each item under its index), into
<runs>/shards/<model>/<run name>__shard<K>of<N>/, so that a line too long for one job can be cut into N jobs; a 0-shot
line only (exemplars are drawn per item, and a cut run could draw others). `python -m greekeval.merge_shards` then
joins the N shards into the line's own folder under eval/.
Relative paths (model paths in the registry, --runs) are taken from the project root, not from the current
directory: see paths.py.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

from .hub import is_hub_id, local_path
from .models import MODELS, REGISTRY
from .paths import CONFIG_DIR, HARNESS, proj
from .plan import load_plan, name_from_results, plan_path, run_name
from .status import live_drivers

SHARD_RE = re.compile(r"__shard(\d+)of(\d+)$")


def task_size(task: str) -> int:
    """Number of items of a single lm-eval task (not a group), from the task's own dataset."""
    if HARNESS not in sys.path:
        sys.path.insert(0, HARNESS)
    import logging
    logging.disable(logging.WARNING)
    from lm_eval.tasks import TaskManager, get_task_dict
    t = get_task_dict([task], TaskManager()).get(task)
    logging.disable(logging.NOTSET)
    if t is None or not hasattr(t, "eval_docs"):
        raise SystemExit(f"--shard needs a single task, and {task} is a group of tasks")
    return len(t.eval_docs)


def shard_ids(size: int, k: int, n: int) -> list[int]:
    """The item indices of shard k of n (1-based): every n-th item, so that each shard gets short and long ones."""
    return [i for i in range(size) if i % n == k - 1]


# closing tag of the think block, per template style (the registry's `think` field)
THINK_END = {"enable_thinking": "</think>", "suffix": "</ifm|think>"}


def done(out_dir: str) -> bool:
    return any(f.startswith("results_") for _, _, fs in os.walk(out_dir) for f in fs) if os.path.isdir(out_dir) else False


BATCH_OVERRIDE: str | None = None     # --batch_size: one size for every line, over the plan and the model's policy


def resolve_batch(model: str, run: dict) -> str:
    """The plan's batch sizes fit a 4B model on a 48GB card; bigger models OOM at them on the long few-shot contexts of
    the multiple-choice forms (A and B). The registry's `mcq_batch` policy applies there: `half` halves the plan's
    size, `auto` hands sizing to lm-eval (`auto:4`, re-detected four times per run). `auto` is safe only when context
    lengths are uniform: it sizes the batch on the contexts it sees first and then OOMs on the long tail. --batch_size
    overrides both for every line. Batch size does not change a likelihood score, only the time and memory to compute
    it; for generation it can flip a few near-tied tokens (bf16), not the protocol."""
    if BATCH_OVERRIDE:
        return "auto:4" if BATCH_OVERRIDE == "auto" else BATCH_OVERRIDE
    policy = MODELS[model].get("mcq_batch")
    if not policy or run["form"] not in ("A", "B"):
        return run["batch"]
    return "auto:4" if policy == "auto" else str(max(1, int(run["batch"]) // 2))


def main_port() -> str:
    """The rendezvous port of a data-parallel run. Two such runs on one node (two jobs of a scheduler, or two drivers)
    must not share it, or the second fails with EADDRINUSE: under SLURM it is derived from the job id, otherwise from
    the process id."""
    seed = int(os.environ.get("SLURM_JOB_ID") or os.getpid())
    return str(29500 + seed % 20000)


def for_model(model: str, run: dict) -> dict:
    """The plan line as this model runs it: the registry's `gen_cap` replaces the cap of a generative line."""
    cap = MODELS[model].get("gen_cap")
    if cap and run["form"] != "A":
        return {**run, "max_gen_toks": int(cap), "cap": int(cap)}
    return run


def sampling_for(model: str, run: dict) -> dict:
    """The registry's `sampling` settings for a generative line, with do_sample; {} for greedy decoding."""
    s = MODELS[model].get("sampling")
    if not s or run["form"] == "A":
        return {}
    if run["template"] != "chat":
        key = "raw"
    elif run["think"] == "on":
        key = "think_on"
    else:
        key = "think_off_reasoning" if run["form"] == "D" and "think_off_reasoning" in s else "think_off"
    if key not in s:
        raise SystemExit(f"model {model}: its `sampling` has no `{key}` set, needed by {run['name']}")
    return {**s[key], "do_sample": True}


def build_cmd(model: str, run: dict, out_dir: str, gpu: int, limit: int | None, dp: int = 1,
              samples: dict | None = None) -> list[str]:
    m = MODELS[model]
    samp = sampling_for(model, run)
    chat, think = run["template"] == "chat", run["think"] == "on"
    margs = {"pretrained": local_path(m["path"], m.get("revision")), "dtype": "bfloat16"}
    if m.get("revision"):
        margs["revision"] = m["revision"]
    if m.get("trust_remote_code"):
        margs["trust_remote_code"] = True
    if m.get("tokenizer"):
        margs["tokenizer"] = local_path(m["tokenizer"], m.get("revision"))
    if m.get("parallelize"):
        # a model too large for one card: lm-eval splits its layers across every visible GPU (accelerate device_map
        # "auto") and runs one process. Restrict the GPUs with CUDA_VISIBLE_DEVICES.
        margs["parallelize"] = True
    if chat:
        # Think off (the default): the generation prompt carries an empty, CLOSED think block, the prefix a
        # non-thinking fine-tune is trained with. Two template styles, named by the registry's `think` field:
        #   enable_thinking (Qwen): the template has a switch; enable_thinking=False emits "<think>\n\n</think>\n\n".
        #   suffix (K2):            the template always opens the block, so the closing tag is appended verbatim.
        # Think on: the block is left OPEN so the model reasons first, and lm-eval strips everything up to
        # think_end_token before scoring. A model without a `think` field has no block to open or close.
        close = m.get("think_end") or THINK_END.get(m.get("think"))     # the registry may name another closing tag
        if m.get("think") == "enable_thinking":
            margs["enable_thinking"] = think
            if think:
                margs["think_end_token"] = close
        elif m.get("think") == "suffix":
            if think:
                margs["think_end_token"] = close
            else:
                margs["chat_template_suffix"] = close
    # --dp N: one lm-eval run data-parallel over GPUs 0..N-1 (accelerate splits the docs across ranks and rank 0 writes
    # a single results file and the gathered samples), so the output folder is the same as a one-GPU run
    launcher = [sys.executable, "-m", "lm_eval"] if dp == 1 else \
        [os.path.join(os.path.dirname(sys.executable), "accelerate"), "launch", "--multi_gpu", "--num_processes", str(dp),
         "--num_machines", "1", "--mixed_precision", "no", "--dynamo_backend", "no", "--main_process_port", main_port(),
         "-m", "lm_eval"]
    cmd = launcher + ["--model", "hf", "--model_args", json.dumps(margs), "--tasks", run["task"],
           "--num_fewshot", str(run["shots"]), "--batch_size", resolve_batch(model, run)] + \
          (["--device", f"cuda:{gpu}"] if dp == 1 and not m.get("parallelize") else []) + \
          ["--output_path", os.path.abspath(out_dir), "--log_samples", "--seed", "1234"]
    if chat:
        cmd.append("--apply_chat_template")
        # stop at the chat turn end: a base snapshot may ship no generation_config and a tokenizer eos that is not the
        # turn end, and task-level `until` lists such as MGSM's ["\n\n", "\n"] would cut a multi-line chat answer after
        # its first line. lm-eval replaces the task's `until` with this one.
        gk: dict = {"until": [m["turn_end"]]}
        if run["max_gen_toks"]:
            gk["max_gen_toks"] = run["max_gen_toks"]
        cmd += ["--gen_kwargs", json.dumps({**gk, **samp})]
        if run["shots"] > 0:
            # this fork auto-enables multi-turn few-shot with a chat template. A `suffix`-style template rejects
            # assistant messages without a `reasoning_content` field, which is what multi-turn few-shot builds, so
            # such a model gets the exemplars concatenated inside one user turn instead.
            cmd += ["--fewshot_as_multiturn", "false" if m.get("think") == "suffix" else "true"]
    elif run["max_gen_toks"] or samp:
        # raw completion keeps the task's own `until`; lm-eval merges the cap (and any sampling) into it
        cmd += ["--gen_kwargs", json.dumps({**({"max_gen_toks": run["max_gen_toks"]} if run["max_gen_toks"] else {}), **samp})]
    if limit:
        cmd += ["--limit", str(limit)]
    if samples:
        cmd += ["--samples", json.dumps(samples)]
    return cmd


IGNORED_MODEL_ARGS = {"pretrained", "tokenizer", "revision", "parallelize"}   # where the model is, not how it is run


def setting_diffs(out_dir: str, cmd: list[str], think_style: str | None = None) -> list[str]:
    """How the results already in out_dir were made differently from `cmd`. The folder name states the task, shots,
    template, think state, cap and item limit, so first the results must give that very name; then the settings a name
    does not carry: model args (closing suffix, think-end tag, ...), multi-turn exemplars and the stop strings. Model
    location and batch size are not settings. An empty list = the folder holds this very run. `think_style` is the
    registry's `think`: the `enable_thinking` arg only counts for a template that has the switch."""
    files = sorted(glob.glob(os.path.join(out_dir, "**", "results_*.json"), recursive=True))
    if not files:
        return []
    with open(files[-1], encoding="utf-8") as fh:
        r = json.load(fh)
    cfg, out = r.get("config") or {}, []
    arg = lambda flag: cmd[cmd.index(flag) + 1] if flag in cmd else None
    try:
        made_as = name_from_results(r, arg("--tasks"))
    except AssertionError as e:
        return [f"its results cannot be read as one run of {arg('--tasks')} ({e})"]
    if made_as != SHARD_RE.sub("", os.path.basename(os.path.normpath(out_dir))):    # a shard is made as its line
        out.append(f"its results were made as {made_as}")
    if arg("--fewshot_as_multiturn") is not None and r.get("fewshot_as_multiturn") is not None \
            and bool(r["fewshot_as_multiturn"]) != (arg("--fewshot_as_multiturn") == "true"):
        out.append(f"fewshot_as_multiturn {r['fewshot_as_multiturn']} instead of {arg('--fewshot_as_multiturn')}")
    have_m = cfg.get("model_args") if isinstance(cfg.get("model_args"), dict) else {}
    want_m = json.loads(arg("--model_args"))
    ignored = IGNORED_MODEL_ARGS | ({"enable_thinking"} if think_style != "enable_thinking" else set())
    for k in sorted((set(have_m) | set(want_m)) - ignored):
        if have_m.get(k) != want_m.get(k):
            out.append(f"model arg {k}={have_m.get(k)!r} instead of {want_m.get(k)!r}")
    want_g = json.loads(arg("--gen_kwargs")) if arg("--gen_kwargs") else {}
    effective = [c["generation_kwargs"] for c in (r.get("configs") or {}).values()
                 if isinstance(c, dict) and isinstance(c.get("generation_kwargs"), dict)]
    for k, v in want_g.items():          # what each task actually ran with, not how it was spelled
        wrong = sorted({repr(g.get(k)) for g in effective if g.get(k) != v})
        if wrong:
            out.append(f"generation {k}={', '.join(wrong)} instead of {v!r}")
    return out


def resolve_model_arg(arg: str) -> str:
    """A registry key as is; a model directory or Hub id (optionally key=..., ...@revision) becomes the key of its
    entry, which is added to the registry first if no entry points at that model yet."""
    if arg in MODELS:
        return arg
    key, _, spec = arg.rpartition("=") if "=" in arg else ("", "", arg)
    spec, _, revision = spec.partition("@") if is_hub_id(spec.partition("@")[0]) else (spec, "", "")
    if not (is_hub_id(spec) or os.path.isdir(spec)):
        raise SystemExit(f"{arg} is not a registry key ({', '.join(MODELS) or 'the registry is empty'}), "
                         "a model directory or a Hub id")
    from .add_model import find_entry, register
    found = find_entry(MODELS, spec, revision or None)
    if found and key and key != found:      # a second key would give the same model a second output folder
        raise SystemExit(f"{spec} is already registered as {found}; use that key, or rename the entry in {REGISTRY}")
    if found:
        print(f"[reg ] {arg} is already registered as {found}", flush=True)
        return found
    return register(spec, key or None, revision or None, models=MODELS)[0]


def main() -> None:
    # less fragmentation near the memory limit; PyTorch's own OOM message recommends it
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", type=int, default=0, help="the GPU for a model that fits on one (ignored for `parallelize` models)")
    ap.add_argument("--dp", type=int, default=1, help="data-parallel over GPUs 0..N-1 in one run (ignores --gpu)")
    ap.add_argument("--models", nargs="+", default=list(MODELS), metavar="MODEL",
                    help="registry keys (default: every model). A model that is not in the registry can be given by "
                         "its directory or Hub id (org/name, org/name@revision), as is or as key=<model>: its entry "
                         "is derived from its files and added to the registry first (see add_model)")
    ap.add_argument("--plan", help="the plan file: plan_base.yaml for a base model, plan_instruct.yaml for an instruction- "
                                   "or chat-tuned one (default: config/plan.yaml, a short selection). A path, or the name of "
                                   "a file in config/")
    ap.add_argument("--tasks", nargs="+", metavar="TASK",
                    help="only the plan lines of these tasks (default: every line that is not commented out). A task "
                         "name selects all its lines; a run name as --list prints it, or its beginning "
                         "(greekmmlu_gen_boxed__fs0__chat__think-off), selects fewer. Only lines that are not commented out "
                         "can be selected")
    ap.add_argument("--runs", default="runs", help="folder that holds eval/ (default: runs)")
    ap.add_argument("--limit", type=int, help="first N items per task (per subject for a task made of subjects), for smoke tests; needs a "
                                              "--runs other than runs. Pass the same --limit and --runs to --list")
    ap.add_argument("--shard", metavar="K/N", help="only shard K of N of each selected 0-shot line (items i with "
                                                   "i %% N == K-1), into <runs>/shards/; join them with merge_shards")
    ap.add_argument("--batch_size", metavar="N|auto",
                    help="one batch size for every line, over the plan's sizes and the model's mcq_batch policy "
                         "(the plan's sizes fit a 4B model on a 48 GB card)")
    ap.add_argument("--list", action="store_true", help="show the plan for these models and exit")
    args = ap.parse_args()
    global BATCH_OVERRIDE
    BATCH_OVERRIDE = args.batch_size

    if not args.models:
        raise SystemExit(f"the model registry ({REGISTRY}) lists no models: name one with --models <dir or org/name>")
    args.models = [resolve_model_arg(a) for a in args.models]
    plan = load_plan(plan_path(args.plan))
    if args.tasks:
        picked = lambda r, t: r["task"] == t or r["name"] == t or r["name"].startswith(t + "__")
        tail = f"__limit{args.limit}" if args.limit else ""       # --list prints trial runs with this ending
        args.tasks = [t[:-len(tail)] if tail and t.endswith(tail) else t for t in args.tasks]
        unknown = [t for t in args.tasks if not any(picked(r, t) for r in plan)]
        if unknown:
            raise SystemExit(f"no line of the plan (or only commented-out ones) for: {' '.join(unknown)}"
                             + ("" if args.plan else ". The default plan is a short selection; the complete ones are "
                                                     "--plan plan_base.yaml and --plan plan_instruct.yaml"))
        plan = [r for r in plan if any(picked(r, t) for t in args.tasks)]
    shard = None
    if args.shard:
        m_ = re.fullmatch(r"(\d+)/(\d+)", args.shard)
        if not m_ or not (1 <= int(m_.group(1)) <= int(m_.group(2))) or int(m_.group(2)) < 2:
            raise SystemExit(f"--shard {args.shard}: give K/N with 1 <= K <= N and N >= 2")
        if args.limit:
            raise SystemExit("--shard and --limit do not go together")
        shard = (int(m_.group(1)), int(m_.group(2)))
        few = [r["name"] for r in plan if r["shots"]]
        if few:
            raise SystemExit(f"--shard is for 0-shot lines only (exemplars are drawn per item): {' '.join(few)}")
    runs_root = proj(args.runs)
    if args.limit and os.path.abspath(runs_root) == os.path.abspath(proj("runs")):
        # a capped run names itself (__limit<N>), but probes do not belong among the campaign's results
        raise SystemExit("--limit results must not land in runs/; pass another folder, e.g. --runs runs/smoke")
    for key in args.models:
        if key not in MODELS:
            raise SystemExit(f"model {key} is not in the registry ({', '.join(MODELS)})")
        if MODELS[key].get("parallelize") and args.dp > 1:
            # each data-parallel rank would load its own split copy of the model: it needs dp x the GPUs
            raise SystemExit(f"model {key} is split across GPUs (`parallelize`); run it without --dp")
        if args.list:
            continue
        for field in ("path", "tokenizer"):         # fail fast: every model on local disk before the first run
            p = MODELS[key].get(field)
            if p and is_hub_id(p):
                print(f"[hub ] {key}: {p} -> {local_path(p, MODELS[key].get('revision'), download=True)}", flush=True)
            elif p and not os.path.isdir(proj(p)):
                raise SystemExit(f"model {key}: {field} is neither a local directory nor a Hub id: {proj(p)}")

    # folders another job on this machine is writing to: lm-eval creates a run's folder only at the end, so two
    # drivers on the same line would both run it and leave two results files
    writing = lambda: {d["out"]: d["pid"] for d in live_drivers() if d["out"]}
    listed = writing() if args.list else {}
    failed = []
    for m in args.models:
        for r in plan:
            r = for_model(m, r)
            name = run_name(r["task"], r["shots"], r["template"], r["think"], r["cap"], args.limit)
            out_dir = os.path.join(runs_root, "eval", m, name)
            samples = None
            if shard:
                name = f"{name}__shard{shard[0]}of{shard[1]}"
                out_dir = os.path.join(runs_root, "shards", m, name)
                samples = None if args.list else {r["task"]: shard_ids(task_size(r["task"]), *shard)}
            no_think = r["think"] == "on" and not MODELS[m].get("think")
            no_chat = r["template"] == "chat" and not MODELS[m].get("turn_end")     # the model has no chat template
            stale = done(out_dir) and not (no_think or no_chat) and \
                setting_diffs(out_dir, build_cmd(m, r, out_dir, args.gpu, args.limit, dp=args.dp, samples=samples),
                              MODELS[m].get("think"))
            if args.list:
                state = "skip" if no_think or no_chat else ("STALE" if stale else "DONE" if done(out_dir) else
                                                            "run" if os.path.abspath(out_dir) in listed else "todo")
                print(f"{state:5s} {m:16s} {r['form']} bs={resolve_batch(m, r):6s} {name}"
                      + (f"   <- made with other settings: {'; '.join(stale)}" if stale else ""))
                continue
            if no_think:
                print(f"[skip] {m}/{name}: the model has no think mode", flush=True)
                continue
            if no_chat:
                print(f"[skip] {m}/{name}: no `turn_end` in the registry (no chat template)", flush=True)
                continue
            if stale:     # the folder holds something else than its name and this model's entry say: never mix the two
                print(f"[stale] {m}/{name} holds results made with other settings ({'; '.join(stale)}). Not re-run: "
                      "delete or rename the folder to redo the run", flush=True)
                continue
            if done(out_dir):
                print(f"[skip] {m}/{name} already has results", flush=True)
                continue
            pid = writing().get(os.path.abspath(out_dir))
            if pid:
                print(f"[skip] {m}/{name}: another job is making it (pid {pid})", flush=True)
                continue
            cmd = build_cmd(m, r, out_dir, args.gpu, args.limit, dp=args.dp, samples=samples)
            if samples:      # the item list is long; the shard is named by K/N and the rule above
                shown = cmd[:cmd.index("--samples") + 1] + [f"<{len(samples[r['task']])} items: i % {shard[1]} == {shard[0] - 1}>"]
            else:
                shown = cmd
            print(f"\n[run ] {time.strftime('%m-%d %H:%M:%S')} {m}/{name}\n       {' '.join(shown)}", flush=True)
            t0 = time.time()
            res = subprocess.run(cmd, cwd=HARNESS)
            status = "ok" if res.returncode == 0 else f"FAILED rc={res.returncode}"
            print(f"[{status}] {m}/{name} in {(time.time()-t0)/60:.1f} min", flush=True)
            if res.returncode:
                failed.append(f"{m}/{name}")
            if res.returncode == 0 and shard:    # the items of this shard, for merge_shards to check against
                with open(os.path.join(out_dir, "shard.json"), "w", encoding="utf-8") as fh:
                    json.dump({"task": r["task"], "k": shard[0], "n": shard[1], "rule": f"i % {shard[1]} == {shard[0] - 1}",
                               "doc_ids": samples[r["task"]]}, fh)
            if res.returncode == 0:      # the name was built before the run; the results must give the same one
                wrong = setting_diffs(out_dir, cmd, MODELS[m].get("think"))
                if wrong:
                    print(f"[check] {m}/{name}: {'; '.join(wrong)}. The folder name does not describe its results: "
                          "rename it or delete it", flush=True)
    if failed:        # the other lines were still made; the exit code tells a script that something is missing
        raise SystemExit(f"{len(failed)} run(s) failed: {' '.join(failed)}")


if __name__ == "__main__":
    main()
