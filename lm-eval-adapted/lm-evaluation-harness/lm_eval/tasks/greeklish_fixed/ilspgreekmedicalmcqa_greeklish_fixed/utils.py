# Greeklish (fixed) copy of lm_eval/tasks/ilspgreekmedicalmcqa/utils.py (greek-eval toolkit 8e854247), see ../README.md
def doc_to_target(doc):
    """The gold is the index where multiple_choice_scores is 1.0."""
    scores = doc["multiple_choice_scores"]
    return max(range(len(scores)), key=scores.__getitem__)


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
