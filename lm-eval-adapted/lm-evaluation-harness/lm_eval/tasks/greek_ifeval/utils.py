"""Greek-IFEval for lm-eval: data loader, scoring and aggregation.

Part of the reference implementation of Greek-IFEval v1.3. The scoring functions are copied
from the evaluation_main.py that scored the v1.3 release (M-IFEval's, lightblue-tech/M-IFEval,
built on Google's IFEval; Apache License 2.0), so the four metrics are exactly the ones reported
for v1.3. The only change: they take the response directly instead of looking it up by prompt
in a response file.
"""

import dataclasses
import json
import os
from typing import Dict, Optional, Union

import nltk

from lm_eval.tasks.greek_ifeval import instructions_registry


DATA_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "greek_ifeval_v1_3.jsonl"
)


def download_nltk_resources():
    """Download NLTK punkt_tab (Greek and English sentence models) if not already installed."""
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab")


download_nltk_resources()


def load_dataset(greek_ifeval_split=None, **kwargs):
    """The v1.3 questions from the jsonl beside this file (no download).

    greek_ifeval_split: "standard", "hard", or None for all 650. kwargs (the task metadata)
    are ignored. Each row's kwargs list is stored as a JSON string: Arrow would merge the
    per-instruction dicts (and the keyword `forms` dicts) into one schema padded with nulls.
    """
    import datasets

    rows = []
    with open(DATA_FILE, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if greek_ifeval_split is None or row["split"] == greek_ifeval_split:
                row["kwargs"] = json.dumps(row["kwargs"], ensure_ascii=False)
                rows.append(row)
    return datasets.DatasetDict({"test": datasets.Dataset.from_list(rows)})


@dataclasses.dataclass
class InputExample:
    key: int
    instruction_id_list: list[str]
    prompt: str
    kwargs: list[Dict[str, Optional[Union[str, int]]]]


@dataclasses.dataclass
class OutputExample:
    instruction_id_list: list[str]
    prompt: str
    response: str
    follow_all_instructions: bool
    follow_instruction_list: list[bool]


def test_instruction_following_strict(inp, response):
    """Tests response to see if instrutions are followed."""
    instruction_list = inp.instruction_id_list
    is_following_list = []

    for index, instruction_id in enumerate(instruction_list):
        instruction_cls = instructions_registry.INSTRUCTION_DICT[instruction_id]
        instruction = instruction_cls(instruction_id)

        instruction.build_description(**inp.kwargs[index])
        args = instruction.get_instruction_args()
        if args and "prompt" in args:
            instruction.build_description(prompt=inp.prompt)

        if (
            isinstance(response, str)
            and response.strip()
            and instruction.check_following(response)
        ):
            is_following_list.append(True)
        else:
            is_following_list.append(False)

    return OutputExample(
        instruction_id_list=inp.instruction_id_list,
        prompt=inp.prompt,
        response=response,
        follow_all_instructions=all(is_following_list),
        follow_instruction_list=is_following_list,
    )


def test_instruction_following_loose(inp, response):
    """Tests response for an upper bound for following instructions."""
    if isinstance(response, str):
        r = response.split("\n")
        response_remove_first = "\n".join(r[1:]).strip()
        response_remove_last = "\n".join(r[:-1]).strip()
        response_remove_both = "\n".join(r[1:-1]).strip()
        revised_response = response.replace("*", "")
        revised_response_remove_first = response_remove_first.replace("*", "")
        revised_response_remove_last = response_remove_last.replace("*", "")
        revised_response_remove_both = response_remove_both.replace("*", "")
        all_responses = [
            response,
            revised_response,
            response_remove_first,
            response_remove_last,
            response_remove_both,
            revised_response_remove_first,
            revised_response_remove_last,
            revised_response_remove_both,
        ]
    else:
        all_responses = []

    instruction_list = inp.instruction_id_list
    is_following_list = []

    for index, instruction_id in enumerate(instruction_list):
        instruction_cls = instructions_registry.INSTRUCTION_DICT[instruction_id]
        instruction = instruction_cls(instruction_id)

        instruction.build_description(**inp.kwargs[index])
        args = instruction.get_instruction_args()
        if args and "prompt" in args:
            instruction.build_description(prompt=inp.prompt)

        is_following = False
        for r in all_responses:
            if r.strip() and instruction.check_following(r):
                is_following = True
                break

        is_following_list.append(is_following)

    return OutputExample(
        instruction_id_list=inp.instruction_id_list,
        prompt=inp.prompt,
        response=response,
        follow_all_instructions=all(is_following_list),
        follow_instruction_list=is_following_list,
    )


def process_results(doc, results):
    inp = InputExample(
        key=doc["key"],
        instruction_id_list=doc["instruction_id_list"],
        prompt=doc["prompt"],
        kwargs=json.loads(doc["kwargs"]),
    )
    response = results[0]

    out_strict = test_instruction_following_strict(inp, response)
    out_loose = test_instruction_following_loose(inp, response)

    return {
        "prompt_level_strict_acc": out_strict.follow_all_instructions,
        "inst_level_strict_acc": out_strict.follow_instruction_list,
        "prompt_level_loose_acc": out_loose.follow_all_instructions,
        "inst_level_loose_acc": out_loose.follow_instruction_list,
    }


def agg_inst_level_acc(items):
    flat_items = [item for sublist in items for item in sublist]
    inst_level_acc = sum(flat_items) / len(flat_items)
    return inst_level_acc
