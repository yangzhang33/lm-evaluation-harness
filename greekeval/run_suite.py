"""Drive a Greek eval campaign: every model x every run in the plan, resumable.

    python -m greekeval.run_suite --list --models <key>                        # what would run, what is done
    python -m greekeval.run_suite --gpu 0 --models <key> [<key> ...]           # run the plan
    python -m greekeval.run_suite --gpu 0 --models org/name [key=/path/to/model]   # a model not in the registry yet
    python -m greekeval.run_suite --gpu 0 --models <key> --limit 1 --runs runs/smoke   # smoke test, 1 item per task

What runs is decided by the plan file, config/plan.yaml next to this package: one line per run; comment out what
you do not want. --groups narrows it to the named runs. Models come from the
project's registry (models.py).
Results land in <runs>/<root>/<model>/<name>/ (root = eval, or eval_think for think-on runs); a run whose folder
already holds a results json is skipped, so a campaign can be resumed by running the same command again.
Relative paths (model paths in the registry, --runs) are taken from the project root, not from the current
directory: see paths.py.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

from .hub import is_hub_id, local_path
from .models import MODELS, REGISTRY
from .paths import CONFIG_DIR, HARNESS, proj
from .plan import load_plan

# closing tag of the think block, per template style (the registry's `think` field)
THINK_END = {"enable_thinking": "</think>", "suffix": "</ifm|think>"}


def done(out_dir: str) -> bool:
    return any(f.startswith("results_") for _, _, fs in os.walk(out_dir) for f in fs) if os.path.isdir(out_dir) else False


def resolve_batch(model: str, run: dict) -> str:
    """The plan's batch sizes fit a 4B model on a 48GB card; bigger models OOM at them on the long few-shot contexts of
    the multiple-choice forms (A and B). The registry's `mcq_batch` policy applies there: `half` halves the plan's
    size, `auto` hands sizing to lm-eval (`auto:4`, re-detected four times per run). `auto` is safe only when context
    lengths are uniform: it sizes the batch on the contexts it sees first and then OOMs on the long tail. Batch size
    does not change a likelihood score, only the time and memory to compute it."""
    policy = MODELS[model].get("mcq_batch")
    if not policy or run["form"] not in ("A", "B"):
        return run["batch"]
    return "auto:4" if policy == "auto" else str(max(1, int(run["batch"]) // 2))


def build_cmd(model: str, run: dict, out_dir: str, gpu: int, limit: int | None, dp: int = 1) -> list[str]:
    m = MODELS[model]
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
         "--num_machines", "1", "--mixed_precision", "no", "--dynamo_backend", "no", "--main_process_port", "29533",
         "-m", "lm_eval"]
    cmd = launcher + ["--model", "hf", "--model_args", json.dumps(margs), "--tasks", run["tasks"],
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
        cmd += ["--gen_kwargs", json.dumps(gk)]
        if run["shots"] > 0:
            # this fork auto-enables multi-turn few-shot with a chat template. A `suffix`-style template rejects
            # assistant messages without a `reasoning_content` field, which is what multi-turn few-shot builds, so
            # such a model gets the exemplars concatenated inside one user turn instead.
            cmd += ["--fewshot_as_multiturn", "false" if m.get("think") == "suffix" else "true"]
    elif run["max_gen_toks"]:
        # raw completion keeps the task's own `until`; lm-eval merges the cap into it
        cmd += ["--gen_kwargs", json.dumps({"max_gen_toks": run["max_gen_toks"]})]
    if limit:
        cmd += ["--limit", str(limit)]
    return cmd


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
    ap.add_argument("--plan", default=os.path.join(CONFIG_DIR, "plan.yaml"), help="the plan file (default: config/plan.yaml)")
    ap.add_argument("--groups", nargs="+", metavar="NAME",
                    help="only the plan runs with these names (default: every line that is not commented out)")
    ap.add_argument("--runs", default="runs", help="folder that holds eval/ and eval_think/ (default: runs)")
    ap.add_argument("--limit", type=int, help="cap items per task, for smoke tests; needs a --runs other than runs")
    ap.add_argument("--list", action="store_true", help="show the plan for these models and exit")
    args = ap.parse_args()

    if not args.models:
        raise SystemExit(f"the model registry ({REGISTRY}) lists no models: name one with --models <dir or org/name>")
    args.models = [resolve_model_arg(a) for a in args.models]
    plan = load_plan(proj(args.plan))
    if args.groups:
        unknown = sorted(set(args.groups) - {r["name"] for r in plan})
        if unknown:
            raise SystemExit(f"not in the plan (or commented out): {' '.join(unknown)}")
        plan = [r for r in plan if r["name"] in args.groups]
    runs_root = proj(args.runs)
    if args.limit and os.path.abspath(runs_root) == os.path.abspath(proj("runs")):
        # a --limit result in the campaign tree would later be mistaken for a full result and skipped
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

    for m in args.models:
        for r in plan:
            out_dir = os.path.join(runs_root, r["root"], m, r["name"])
            no_think = r["think"] == "on" and not MODELS[m].get("think")
            no_chat = r["template"] == "chat" and not MODELS[m].get("turn_end")     # the model has no chat template
            if args.list:
                state = "skip" if no_think or no_chat else ("DONE" if done(out_dir) else "todo")
                print(f"{state}  {m:16s} {r['root']:10s} {r['name']:27s} {r['form']} fs={r['shots']:<2d} {r['template']:4s} "
                      f"think={r['think']:3s} bs={resolve_batch(m, r):6s} cap={str(r['max_gen_toks'] or '-'):5s} {r['tasks']}")
                continue
            if no_think:
                print(f"[skip] {m}/{r['root']}/{r['name']}: the model has no think mode", flush=True)
                continue
            if no_chat:
                print(f"[skip] {m}/{r['root']}/{r['name']}: no `turn_end` in the registry (no chat template)", flush=True)
                continue
            if done(out_dir):
                print(f"[skip] {m}/{r['root']}/{r['name']} already has results", flush=True)
                continue
            cmd = build_cmd(m, r, out_dir, args.gpu, args.limit, dp=args.dp)
            print(f"\n[run ] {time.strftime('%m-%d %H:%M:%S')} {m}/{r['root']}/{r['name']}\n       {' '.join(cmd)}", flush=True)
            t0 = time.time()
            res = subprocess.run(cmd, cwd=HARNESS)
            status = "ok" if res.returncode == 0 else f"FAILED rc={res.returncode}"
            print(f"[{status}] {m}/{r['root']}/{r['name']} in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
