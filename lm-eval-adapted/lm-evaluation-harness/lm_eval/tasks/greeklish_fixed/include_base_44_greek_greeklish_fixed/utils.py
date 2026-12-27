# Greeklish (fixed) copy of lm_eval/tasks/include/default/Greek/utils.py (greek-eval toolkit 8e854247), see ../README.md
from functools import partial


CATEGORIES = [
    "Applied Science",
    "Arts & Humanities",
    "Business & Commerce",
    "Driving License",
    "General knowledge",
    "Health oriented education",
    "Marine License",
    "Medical License",
    "Professional certification",
    "STEM",
    "Social Science",
]


def process_docs(dataset, category):
    return dataset.filter(lambda x: x["domain"] == category)


process_functions = {
    f"process_{category.lower().replace(' & ', '_').replace(' ', '_')}": partial(
        process_docs, category=category
    )
    for category in CATEGORIES
}

globals().update(process_functions)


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
