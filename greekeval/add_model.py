"""Write the registry entry for a new model: read its files, fill in every field, append it to config/models.yaml.

    python -m greekeval.add_model /path/to/model                     # key from the folder name
    python -m greekeval.add_model /path/to/model --key mymodel_base  # choose the key
    python -m greekeval.add_model /path/to/model --dry-run           # print the entry, write nothing
    python -m greekeval.add_model org/name [--revision R]           # a Hugging Face Hub id

The driver does the same by itself when it is given a model instead of a key (`run_suite --models org/name`).

The weights are not loaded: only the config, the tokenizer and its chat template are read. For a Hub id only those
small files are downloaded (into the HF cache); the entry keeps the id, and the driver fetches the weights before the
first run.
Every field is derived from the files and printed with the evidence it came from, so it can be checked before a run:

  turn_end           the special token the chat template puts right after an assistant message; left out when the
                     tokenizer has no chat template, and the driver then skips the chat lines of the plan
  think              enable_thinking: the template output changes with `enable_thinking`;
                     suffix: the generation prompt ends with an open think tag the template cannot close;
                     absent: the template has no think block
  think_end          the closing tag, written only when it differs from the driver's default for that style
  trust_remote_code  config.json maps the architecture to code shipped with the model (`auto_map`)
  mcq_batch          half: the weights are larger than a 4B bf16 model (~9 GiB), the size the plan's batches fit
  parallelize        true: the weights take more than 3/4 of the smallest GPU here
  judge_max_new      new-token budget for ~5,000 Greek characters, measured on the judge's Civics reference answers
                     when data/judge/civics_el.jsonl exists (else 1024)

Two things cannot be read off the files and are left to you: whether the model is a base model (not instruction- or
chat-tuned), and a key that says what the model is (`<family>_<stage>`). A base model runs raw prompts only, also
when its tokenizer ships a chat template: delete `turn_end` and `think` from its entry, and the driver skips the
plan's chat and think-on lines for it.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re

import yaml

from .hub import is_hub_id, local_path
from .paths import REGISTRY, proj

THINK_END = {"enable_thinking": "</think>", "suffix": "</ifm|think>"}   # the driver's defaults (run_suite.THINK_END)
OPEN_THINK = re.compile(r"<([^<>/\s]*think)>\s*$")
MARK = "QZXJKV"                                                    # a string no template contains
REF_WEIGHTS = 9 * 2**30                                           # a 4B model in bf16, the size the plan's batches fit
GREEK_CHARS = 5000


def default_key(path: str) -> str:
    parts = [p for p in os.path.normpath(path).split(os.sep) if p]
    hub = next((p for p in reversed(parts) if p.startswith("models--")), None)   # an HF cache snapshot
    name = hub.split("--")[-1] if hub else parts[-1]
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


SMALL_FILES = ["*.json", "*.jinja", "*.model", "*.tiktoken", "*.txt", "*.py"]    # config, tokenizer, template, code


def weights_bytes(path: str, repo: str | None = None, revision: str | None = None) -> int | None:
    """Bytes of weights: the files on disk, else the shard index's total_size, else the Hub's file sizes."""
    local = sum(os.path.getsize(os.path.join(path, f)) for f in os.listdir(path)
                if f.endswith((".safetensors", ".bin")) and not f.startswith("."))
    if local or not repo:
        return local
    for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        f = os.path.join(path, name)
        if os.path.exists(f):                                   # bf16/fp16 indexes count the stored bytes
            total = (json.load(open(f, encoding="utf-8")).get("metadata") or {}).get("total_size")
            if total:
                return int(total)
    try:
        from huggingface_hub import HfApi
        info = HfApi().model_info(repo, revision=revision, files_metadata=True)
        return sum(s.size or 0 for s in info.siblings if s.rfilename.endswith((".safetensors", ".bin"))) or None
    except Exception:  # noqa: BLE001  offline, or the Hub does not list sizes
        return None


def render(tok, messages, **kw):
    """The template output; retried with an empty reasoning field for templates that demand one on assistant turns."""
    try:
        return tok.apply_chat_template(messages, tokenize=False, **kw)
    except Exception:  # noqa: BLE001
        fixed = [dict(m, reasoning_content="") if m["role"] == "assistant" else m for m in messages]
        return tok.apply_chat_template(fixed, tokenize=False, **kw)


def detect_turn_end(tok) -> tuple[str | None, str]:
    """The first special token after an assistant message in a conversation that goes on: the turn-end token, or, for
    a template without one (`<|user|>` straight after the answer), the token that opens the next turn."""
    text = render(tok, [{"role": "user", "content": "U"}, {"role": "assistant", "content": MARK},
                        {"role": "user", "content": "V"}], add_generation_prompt=False)
    rest = text[text.index(MARK) + len(MARK):]
    specials = set(tok.all_special_tokens) | set(tok.get_added_vocab())
    hits = sorted((rest.find(s), s) for s in specials if s and s in rest)
    if hits and hits[0][0] <= 8:
        return hits[0][1], f"the template writes {rest[:40]!r} after an assistant message"
    if tok.eos_token:
        return tok.eos_token, f"no special token follows an assistant message ({rest[:40]!r}); using eos {tok.eos_token!r}"
    return None, f"no special token follows an assistant message ({rest[:40]!r}) and there is no eos token"


def detect_think(tok) -> tuple[str | None, str | None, str]:
    msgs = [{"role": "user", "content": "U"}]
    plain = render(tok, msgs, add_generation_prompt=True)
    on = render(tok, msgs, add_generation_prompt=True, enable_thinking=True)
    off = render(tok, msgs, add_generation_prompt=True, enable_thinking=False)
    if on != off:
        tail = off[max(0, len(os.path.commonprefix([on, off])) - 12):]    # the tag may start inside the common prefix
        close = re.search(r"</[^<>\s]*think>", tail)
        return "enable_thinking", close.group(0) if close else None, \
            f"enable_thinking changes the prompt end: on {on[-30:]!r}, off {off[-30:]!r}"
    m = OPEN_THINK.search(plain)
    if m:
        return "suffix", f"</{m.group(1)}>", f"the generation prompt ends with an open think tag: {plain[-30:]!r}"
    return None, None, f"no think block in the generation prompt ({plain[-30:]!r})"


def chars_per_token(tok) -> tuple[float | None, str]:
    f = proj("data/judge/civics_el.jsonl")
    if not os.path.exists(f):
        return None, "data/judge/civics_el.jsonl not found"
    text = "\n".join(ref for line in open(f, encoding="utf-8") for ref in json.loads(line)["reference"] if ref)
    n = len(tok(text, add_special_tokens=False).input_ids)
    return len(text) / n, f"{len(text):,} characters of Civics reference answers -> {n:,} tokens"


def gpu_memory() -> list[int]:
    try:
        import torch
        return [torch.cuda.get_device_properties(i).total_memory for i in range(torch.cuda.device_count())]
    except Exception:  # noqa: BLE001
        return []


def build_entry(path: str, repo: str | None = None, revision: str | None = None) -> tuple[dict, list[str], list[str]]:
    """`path` is the local directory to read; `repo` the Hub id it came from (kept as the entry's path)."""
    from transformers import AutoTokenizer

    entry, why, warn = {"path": repo or path}, [], []
    if revision:
        entry["revision"] = revision
    cfg = json.load(open(os.path.join(path, "config.json"), encoding="utf-8"))
    trc = "auto_map" in cfg
    if trc:
        entry["trust_remote_code"] = True
        why.append("trust_remote_code: config.json has an auto_map (the model ships its own code)")
        if repo:
            warn.append("the model ships its own Python code, which trust_remote_code runs on this machine: "
                        "look at the .py files in the snapshot before the first run")
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=trc)
    if tok.chat_template:
        turn_end, how = detect_turn_end(tok)
        if turn_end:
            entry["turn_end"] = turn_end
        why.append(f"turn_end: {how}")
        think, close, how = detect_think(tok)
        why.append(f"think: {how}")
        if think:
            entry["think"] = think
            if close and close != THINK_END[think]:
                entry["think_end"] = close
            elif not close:
                warn.append("thinking is switched without a closing tag in the prompt: think-off runs are fine, think-on "
                            "runs need `think_end` (the tag the model writes when it stops thinking)")
    else:
        why.append("turn_end: left out, the tokenizer has no chat template: the driver skips the plan's chat lines")
        warn.append("no chat template: only the plan's raw lines (those without `template: chat`) run for this model. "
                    "To borrow a sibling's template, add `tokenizer` and `turn_end` by hand")
    size, gpus = weights_bytes(path, repo, revision), gpu_memory()
    if size is None:
        warn.append("the size of the weights is unknown (offline?): mcq_batch and parallelize not decided")
        size = 0
    if size > REF_WEIGHTS:
        entry["mcq_batch"] = "half"
    why.append(f"mcq_batch: weights {size / 2**30:.1f} GiB ({'above' if size > REF_WEIGHTS else 'within'} the ~9 GiB the plan's batches fit)")
    if gpus:
        if size > 0.75 * min(gpus):
            entry["parallelize"] = True
        why.append(f"parallelize: weights {size / 2**30:.1f} GiB vs smallest GPU {min(gpus) / 2**30:.0f} GiB")
        if size > 0.85 * sum(gpus):
            warn.append(f"the weights ({size / 2**30:.0f} GiB) leave no room for a batch on all {len(gpus)} GPUs "
                        f"together ({sum(gpus) / 2**30:.0f} GiB): the model cannot run here without quantization")
    else:
        warn.append("no GPU visible: parallelize not decided")
    cpt, how = chars_per_token(tok)
    if cpt:
        entry["judge_max_new"] = int(math.ceil(GREEK_CHARS / cpt / 256) * 256)
        why.append(f"judge_max_new: {cpt:.2f} chars/token ({how})")
    else:
        why.append(f"judge_max_new: default 1024 ({how})")
    return entry, why, warn


def entry_yaml(key: str, entry: dict) -> str:
    lines = [f"  {key}:"]
    for k, v in entry.items():
        lines.append(f"    {k}: {json.dumps(v, ensure_ascii=False) if isinstance(v, str) else str(v).lower()}")
    return "\n".join(lines) + "\n"


def find_entry(models: dict, path: str, revision: str | None = None) -> str | None:
    """The key of an entry that already points at this model: the same directory, or the same Hub id (and the same
    revision when one is asked for; entries are pinned to a commit when they are added)."""
    want = path if is_hub_id(path) else os.path.abspath(proj(path))
    for key, m in models.items():
        p = m.get("path", "")
        have = p if is_hub_id(p) else os.path.abspath(proj(p))
        if have == want and (not revision or m.get("revision") == revision):
            return key
    return None


def register(spec: str, key: str | None = None, revision: str | None = None, dry_run: bool = False,
             models: dict | None = None) -> tuple[str, dict]:
    """Derive the entry for `spec` (a local model directory or a Hub id), print it with its evidence, and append it to
    the registry unless `dry_run`. Returns (key, entry). `models` is the registry as loaded (to update in place)."""
    repo = spec if is_hub_id(spec) else None
    if repo:
        path = local_path(repo, revision, download=True, allow_patterns=SMALL_FILES)
        commit = os.path.basename(path)                 # .../snapshots/<commit>
        pinned = not revision and bool(re.fullmatch(r"[0-9a-f]{40}", commit))
        if pinned:                                      # `main` can move: later runs load what was inspected here
            revision = commit
    else:
        path = os.path.abspath(spec)                    # abspath, not realpath: lm-eval names folders after it
    if not os.path.isfile(os.path.join(path, "config.json")):
        raise SystemExit(f"{spec} is not a model directory (no config.json) and not a Hub id")
    key = key or default_key(repo or path)
    existing = models if models is not None else (
        ((yaml.safe_load(open(REGISTRY, encoding="utf-8")) or {}).get("models") or {}) if os.path.exists(REGISTRY) else {})
    if key in existing:
        raise SystemExit(f"{key} is already in {REGISTRY} for another model; choose another key (`--key`, or "
                         f"`--models <key>=<model>` in the driver)")

    entry, why, warn = build_entry(path, repo, revision)
    if repo and pinned:
        why.append("revision: the commit `main` points at now, pinned so that every run loads the same files; "
                   "delete the field to follow `main`")
    print(f"[new ] registry entry for {spec}:\n" + entry_yaml(key, entry))
    for w in why:
        print(f"  # {w}")
    for w in warn:
        print(f"  WARNING: {w}")
    if entry.get("turn_end"):
        print("  Not checked here: whether this is a base model (not instruction- or chat-tuned). A base model runs raw "
              "prompts only: delete `turn_end` and `think` from the entry, so that the driver skips the plan's chat "
              "and think-on lines.", flush=True)
    if dry_run:
        return key, entry

    if not os.path.exists(REGISTRY):
        os.makedirs(os.path.dirname(REGISTRY), exist_ok=True)
        with open(REGISTRY, "w", encoding="utf-8") as fh:
            fh.write("# Model registry, read by greekeval.models (fields: config/models.example.yaml).\n"
                     "# project_root: /path/to/your/project   # where models/, runs/, data/ and reports/ live\n\nmodels:\n")
    text = open(REGISTRY, encoding="utf-8").read()
    head = re.search(r"(?m)^models:[ \t]*(#.*)?$", text)
    if not head or re.search(r"(?m)^[^\s#][^:\n]*:", text[head.end():]):    # appending works only into the last mapping
        raise SystemExit(f"{REGISTRY} does not end with its `models:` mapping; add the entry above by hand")
    with open(REGISTRY, "a", encoding="utf-8") as fh:
        fh.write(("" if text.endswith("\n") else "\n") + entry_yaml(key, entry))
    got = (yaml.safe_load(open(REGISTRY, encoding="utf-8")) or {}).get("models", {}).get(key)
    assert got == entry, f"the registry did not read back the entry: {got}"
    print(f"  added {key} to {REGISTRY}", flush=True)
    if models is not None:
        models[key] = entry
    return key, entry


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", help="local model directory, or a Hugging Face Hub id (org/name)")
    ap.add_argument("--revision", help="Hub branch, tag or commit to pin (default: main)")
    ap.add_argument("--key", help="registry key (default: from the folder name)")
    ap.add_argument("--dry-run", action="store_true", help="print the entry, do not write it")
    args = ap.parse_args()
    register(args.path, args.key, args.revision, args.dry_run)


if __name__ == "__main__":
    main()
