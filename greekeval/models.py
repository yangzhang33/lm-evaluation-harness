"""The model registry: which models exist, by key.

The registry is local configuration: `config/models.yaml` next to this package (git-ignored, so local paths and
model names never leave the machine), or the file named by $GREEKEVAL_MODELS. Start from `config/models.example.yaml`.
The columns of every score table follow the order of the file.

Fields of one model:
  path               local model directory (a relative path is taken from the project root, see paths.proj), or a
                     Hugging Face Hub id `org/name`, downloaded into the HF cache before the first run (see hub.py)
  revision           with a Hub id: the branch, tag or commit to use (default: main)
  turn_end           the chat template's end-of-turn token, used as the generation stop. Only for instruction- or
                     chat-tuned models. Absent = raw prompts only: the plan's chat lines are skipped. That is the
                     entry of a base model, whether or not its tokenizer ships a chat template, and of a model
                     without a template
  think              how the think block is closed: "enable_thinking" (template switch) or "suffix" (closing tag appended).
                     Only with turn_end; absent = the think-on lines are skipped
  think_end          the closing think tag, when it is not "</think>" (enable_thinking) or "</ifm|think>" (suffix)
  trust_remote_code  passed to lm-eval / transformers
  mcq_batch          "half" = run the likelihood and letter groups at half the group's batch size
  tokenizer          load the tokenizer from this directory instead of `path`
  parallelize        true = the model is too large for one GPU: split it across every visible GPU
  judge_max_new      new-token budget of the judge generator (default 1024)
  judge              false = the judge generator refuses this model
  sampling           decode by sampling instead of greedily, on the generative lines only (log-likelihood lines do
                     not generate). A map of lm-eval generation settings (temperature, top_p, top_k, ...) per kind of
                     line: `raw` (raw completion), `think_off`, `think_off_reasoning` (the reasoning lines, form D;
                     falls back to think_off), `think_on`. Merged into --gen_kwargs with do_sample=true. Give such an
                     entry its own key (a second key for the same model), so its runs get their own folders
  gen_cap            one generation cap for every generative line of the plan, instead of the plan's own (a model
                     card's output length, say). The folder names carry it (cap<N>), so such runs never share a
                     folder with the plan's; usually set together with `sampling`, on its own key
Top level: `project_root`, where models/, runs/, data/ and reports/ live (default: the toolkit folder), and
`judge_baseline`, the model key the pairwise judge rubric compares against.
"""
from __future__ import annotations

import os

import yaml

from .paths import REGISTRY

_cfg = {}
if os.path.exists(REGISTRY):           # missing = empty: the driver creates it when it is given a model to add
    with open(REGISTRY, encoding="utf-8") as _fh:
        _cfg = yaml.safe_load(_fh) or {}

MODELS: dict[str, dict] = _cfg.get("models") or {}
JUDGE_BASELINE: str | None = _cfg.get("judge_baseline")


def raw_only(key: str) -> bool:
    """True for a registry model without `turn_end`: a base model (or one without a chat template), which runs raw
    prompts only. Chat-template results that exist for such a model (made before its entry lost `turn_end`) are
    left on disk and left out of the tables. A model that is not in the registry is not judged here: False."""
    return key in MODELS and not MODELS[key].get("turn_end")
