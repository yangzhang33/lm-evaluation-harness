# Greeklish (fixed) copy of lm_eval/tasks/xquad/utils.py (greek-eval toolkit 8e854247), see ../README.md
import re
from itertools import product

import evaluate
import transformers.data.metrics.squad_metrics as squad_metrics

from lm_eval.utils import general_detokenize


def process_results_qa(doc, results):
    preds = results[0]
    reference = doc["answers"]["text"][0]
    f1_sum = squad_metrics.compute_f1(reference, preds)
    exact_match = squad_metrics.compute_exact(reference, preds)
    return {"f1": f1_sum, "exact_match": exact_match}


def load_dataset(parquet_dir, **kwargs):
    """Every split in ../parquet/<parquet_dir>/ (<split>-NNNNN-of-NNNNN.parquet, shards in order), shipped in this
    repository and read with the datasets parquet builder: nothing is downloaded. Called by lm-eval (custom_dataset)
    with the task's dataset_kwargs and metadata."""
    import glob
    import os

    import datasets

    d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "parquet", parquet_dir)
    files = {}
    for f in sorted(glob.glob(os.path.join(d, "*.parquet"))):
        files.setdefault(os.path.basename(f).split("-")[0], []).append(f)
    return datasets.load_dataset("parquet", data_files=files)
