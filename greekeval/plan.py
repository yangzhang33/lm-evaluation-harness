"""The evaluation plan (config/plan.yaml) and the name of every run's output folder.

One plan line = one lm-eval task under one protocol = one lm-eval call = one output folder. The folder name is not
written in the plan: it is built from the settings, so two runs with the same name were made the same way.

    <task>__fs<shots>__raw                                    raw prompt (no chat template)
    <task>__fs<shots>__chat__think-off                        chat template, think block closed (or the model has none)
    <task>__fs<shots>__chat__think-on                         chat template, think block left open
    ...__cap<N>                                               generation cap in new tokens; every generative run has it
    ...__limit<N>                                             only the first N items per task or subject were run

The cap in the name is the one that takes effect: the plan line's `max_gen_toks`, else the task's own, else lm-eval's
default. The same name is rebuilt from a results file (`name_from_results`), which is how a finished run is checked
and how results made by hand are filed.
"""
from __future__ import annotations

import json
import os
import re

import yaml

from .paths import CONFIG_DIR, EVAL_DIR, HARNESS, proj

FORMS = ("A", "B", "C", "D")
FIELDS = ("task", "form", "shots", "batch", "template", "think", "max_gen_toks")
DEFAULT_CAP = 256          # lm-eval's max_gen_toks when neither the task nor the command line sets one
LOGLIK = {"multiple_choice", "loglikelihood", "loglikelihood_rolling"}
RUN_RE = re.compile(r"^(?P<task>.+?)__fs(?P<shots>\d+)__(?P<template>raw|chat)(?:__think-(?P<think>on|off))?"
                    r"(?:__cap(?P<cap>\d+))?(?:__limit(?P<limit>\d+))?$")


# ----------------------------------------------------------------------------------------------- folder names
def run_name(task: str, shots: int, template: str, think: str = "off", cap: int | None = None,
             limit: int | None = None) -> str:
    assert "__" not in task, f"task name {task!r} contains the separator"
    parts = [task, f"fs{int(shots)}", "chat" if template == "chat" else "raw"]
    if template == "chat":
        parts.append("think-on" if think == "on" else "think-off")
    if cap is not None:
        parts.append(f"cap{int(cap)}")
    if limit:
        parts.append(f"limit{int(limit)}")
    return "__".join(parts)


def parse_run_name(name: str) -> dict | None:
    """The settings a folder name states, or None when it is not a run name."""
    m = RUN_RE.match(name)
    if not m or (m["template"] == "raw") != (m["think"] is None):
        return None
    return dict(task=m["task"], shots=int(m["shots"]), template=m["template"], think=m["think"],
                cap=int(m["cap"]) if m["cap"] else None, limit=int(m["limit"]) if m["limit"] else None)


def top_level_tasks(r: dict) -> list[str]:
    """The tasks a results file was run for: the result keys that are not a member of another group."""
    members = {t for sub in (r.get("group_subtasks") or {}).values() for t in sub}
    return [t for t in r["results"] if t not in members]


def subtree(r: dict, task: str) -> list[str]:
    """`task` and everything under it in a results file (sub-groups and leaf tasks)."""
    groups, out, todo = r.get("group_subtasks") or {}, [], [task]
    while todo:
        t = todo.pop()
        out.append(t)
        todo += groups.get(t, [])
    return out


def model_args_of(r: dict) -> dict:
    ma = (r.get("config") or {}).get("model_args")
    if isinstance(ma, dict):
        return ma
    return dict(kv.split("=", 1) for kv in str(ma or "").split(",") if "=" in kv)


def settings_from_results(r: dict, task: str | None = None) -> dict:
    """What a results file says about how `task` (default: its only top-level task) was run."""
    if task is None:
        tops = top_level_tasks(r)
        assert len(tops) == 1, f"results hold several tasks ({tops}); name one"
        task = tops[0]
    leaves = [t for t in subtree(r, task) if t in (r.get("configs") or {})]
    assert leaves, f"{task} is not in the results"
    shots = {r["n-shot"][t] for t in leaves if t in r.get("n-shot", {})}
    kinds = {r["configs"][t].get("output_type") for t in leaves}
    assert len(shots) == 1 and len(kinds) == 1, f"{task}: mixed shots {shots} or output types {kinds}"
    generative = not kinds <= LOGLIK
    caps = {(r["configs"][t].get("generation_kwargs") or {}).get("max_gen_toks", DEFAULT_CAP) for t in leaves} \
        if generative else {None}
    assert len(caps) == 1, f"{task}: its subtasks ran with different caps {caps}"
    margs, chat = model_args_of(r), bool(r.get("chat_template"))
    think_on = margs.get("enable_thinking") in (True, "True", "true") or "think_end_token" in margs
    assert chat or not think_on, f"{task}: a think-on run without a chat template"
    limit = (r.get("config") or {}).get("limit")
    return dict(task=task, shots=int(shots.pop()), template="chat" if chat else "raw",
                think=("on" if think_on else "off") if chat else None, cap=caps.pop(),
                limit=int(limit) if limit else None, generative=generative)


def name_from_results(r: dict, task: str | None = None) -> str:
    s = settings_from_results(r, task)
    return run_name(s["task"], s["shots"], s["template"], s["think"] or "off", s["cap"], s["limit"])


# ----------------------------------------------------------------------------------------------- task configs
_CACHE = os.path.join(EVAL_DIR, ".cache", "task_info.json")
_index = None


def _dir_stamp(d: str) -> float:
    return max((os.path.getmtime(os.path.join(d, f)) for f in os.listdir(d)), default=0.0) if os.path.isdir(d) else -1.0


def _leaf_configs(name: str) -> list[tuple[str, dict]]:
    global _index
    if _index is None:
        from lm_eval.tasks import TaskManager          # indexes every task yaml: a few seconds, hence the cache below
        _index = TaskManager().task_index
    e = _index.get(name)
    if e is None:
        raise SystemExit(f"{name} is not an lm-eval task or group (see {HARNESS}/lm_eval/tasks)")
    kind = e.kind.name
    if kind == "TAG":
        members = sorted(e.tags)
    elif kind == "GROUP":
        members, todo = [], list(e.cfg.get("task") or [])
        while todo:
            m = todo.pop(0)
            if isinstance(m, dict):
                inner = m.get("task")
                todo = (inner if isinstance(inner, list) else [inner]) + todo
            else:
                members.append(m)
    else:
        return [(str(e.yaml_path), e.cfg)]
    return [leaf for m in members for leaf in _leaf_configs(m)]


def task_info(task: str) -> dict:
    """{"generative": bool, "cap": the task's own max_gen_toks or None}, read from the task's yaml. Cached on disk;
    an entry is dropped when a file in the task's folder changes."""
    cache = {}
    if os.path.exists(_CACHE):
        with open(_CACHE, encoding="utf-8") as fh:
            cache = json.load(fh)
    hit = cache.get(task)
    if hit and all(_dir_stamp(d) == stamp for d, stamp in hit["dirs"].items()):
        return hit["info"]
    leaves = _leaf_configs(task)
    kinds = {c.get("output_type", "generate_until") for _, c in leaves}
    if len(kinds) != 1:
        raise SystemExit(f"{task}: its subtasks mix output types {sorted(kinds)}; plan them one by one")
    generative = not kinds <= LOGLIK
    caps = {(c.get("generation_kwargs") or {}).get("max_gen_toks") for _, c in leaves} if generative else {None}
    if len(caps) != 1:
        raise SystemExit(f"{task}: its subtasks have different caps {sorted(map(str, caps))}; set max_gen_toks in the plan")
    info = {"generative": generative, "cap": caps.pop()}
    cache[task] = {"info": info, "dirs": {d: _dir_stamp(d) for d in {os.path.dirname(p) for p, _ in leaves}}}
    os.makedirs(os.path.dirname(_CACHE), exist_ok=True)
    with open(_CACHE + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(cache, fh)
    os.replace(_CACHE + ".tmp", _CACHE)
    return info


# ----------------------------------------------------------------------------------------------- the plan
def _entry(r, where: str) -> dict:
    if not isinstance(r, dict):
        raise SystemExit(f"{where}: not a mapping")
    for k in ("task", "form", "shots", "batch"):
        if k not in r:
            raise SystemExit(f"{where}: missing {k!r}")
    unknown = set(r) - set(FIELDS)
    if unknown:
        raise SystemExit(f"{where}: unknown field(s) {sorted(unknown)}. A line names one task; its output folder is "
                         "named after its settings (see the header of config/plan.yaml)")
    task, form = str(r["task"]), str(r["form"]).upper()
    if "," in task or "__" in task:
        raise SystemExit(f"{where}: one task per line (got {task!r})")
    if form not in FORMS:
        raise SystemExit(f"{where}: form must be one of {FORMS}, got {r['form']!r}")
    template = str(r.get("template") or "raw").lower()
    template = "raw" if template == "none" else template
    if template not in ("raw", "chat"):
        raise SystemExit(f"{where}: template must be chat or raw, got {r['template']!r}")
    think = r.get("think", "off")                       # YAML reads a bare `on` as True
    think = "on" if think is True or str(think).lower() in ("on", "true", "yes") else "off"
    if think == "on" and template != "chat":
        raise SystemExit(f"{where}: think: on needs template: chat (the think block lives in the template)")
    info = task_info(task)
    if info["generative"] == (form == "A"):
        raise SystemExit(f"{where}: form {form}, but the task is scored by "
                         f"{'generation' if info['generative'] else 'log-likelihood'}")
    if form == "A" and (template == "chat" or r.get("max_gen_toks")):
        raise SystemExit(f"{where}: form A is log-likelihood on a raw prompt; it takes no template and no cap")
    given = int(r["max_gen_toks"]) if r.get("max_gen_toks") is not None else None
    cap = (given or info["cap"] or DEFAULT_CAP) if info["generative"] else None
    return dict(task=task, form=form, shots=int(r["shots"]), batch=str(r["batch"]), template=template, think=think,
                max_gen_toks=given, cap=cap, name=run_name(task, int(r["shots"]), template, think, cap))


def plan_path(arg: str | None = None) -> str:
    """The plan file an option names: an absolute path, a path from the project root or from the toolkit folder, or
    just the name of a file in config/ (`plan_full.yaml`). No argument: the default plan, config/plan.yaml."""
    if not arg:
        return os.path.join(CONFIG_DIR, "plan.yaml")
    tries = [arg] if os.path.isabs(arg) else [proj(arg), os.path.join(EVAL_DIR, arg), os.path.join(CONFIG_DIR, arg)]
    for p in tries:
        if os.path.isfile(p):
            return p
    raise SystemExit(f"no plan file {arg} (looked in {', '.join(os.path.dirname(p) or '.' for p in tries)})")


def known_tasks() -> set[str]:
    """Every task named in a plan file of config/, commented-out lines included."""
    out = set()
    for f in sorted(os.listdir(CONFIG_DIR)):
        if f.startswith("plan") and f.endswith(".yaml"):
            p = os.path.join(CONFIG_DIR, f)
            out |= {r["task"] for r in load_plan(p) + load_plan(p, commented=True)}
    return out


def load_plan(path: str | None = None, commented: bool = False) -> list[dict]:
    """The plan's lines with every field filled in, plus `cap` (the generation cap that takes effect) and `name` (the
    output folder). With `commented`, the lines that are commented out instead: runs the plan knows but does not make."""
    path = path or os.path.join(CONFIG_DIR, "plan.yaml")
    if not os.path.exists(path):
        raise SystemExit(f"no plan at {path}: the toolkit ships it as {os.path.join(CONFIG_DIR, 'plan.yaml')}; "
                         "restore it or pass --plan")
    if commented:
        rows = []
        for line in open(path, encoding="utf-8"):
            s = line.strip()
            if not s.startswith("#"):
                continue
            s = s.lstrip("# ")
            if s.startswith("- {") and "}" in s:
                try:
                    rows.append(yaml.safe_load(s[2:s.rindex("}") + 1]))      # drops a trailing comment
                except yaml.YAMLError:
                    continue
    else:
        with open(path, encoding="utf-8") as fh:
            rows = (yaml.safe_load(fh) or {}).get("runs") or []
    out, seen = [], set()
    for i, r in enumerate(rows, 1):
        tag = f" ({r.get('task')})" if isinstance(r, dict) and r.get("task") else ""
        e = _entry(r, f"{path}: {'commented ' if commented else ''}run {i}{tag}")
        if e["name"] in seen:
            raise SystemExit(f"{path}: two lines make the same run, {e['name']}")
        seen.add(e["name"])
        out.append(e)
    return out
