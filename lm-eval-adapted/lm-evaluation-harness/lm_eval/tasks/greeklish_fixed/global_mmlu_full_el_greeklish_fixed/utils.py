# Greeklish (fixed) copy of lm_eval/tasks/global_mmlu/full/el/utils.py (greek-eval toolkit 8e854247), see ../README.md
from functools import partial


SUBJECTS = [
    "abstract_algebra",
    "anatomy",
    "astronomy",
    "business_ethics",
    "clinical_knowledge",
    "college_biology",
    "college_chemistry",
    "college_computer_science",
    "college_mathematics",
    "college_medicine",
    "college_physics",
    "computer_security",
    "conceptual_physics",
    "econometrics",
    "electrical_engineering",
    "elementary_mathematics",
    "formal_logic",
    "global_facts",
    "high_school_biology",
    "high_school_chemistry",
    "high_school_computer_science",
    "high_school_european_history",
    "high_school_geography",
    "high_school_government_and_politics",
    "high_school_macroeconomics",
    "high_school_mathematics",
    "high_school_microeconomics",
    "high_school_physics",
    "high_school_psychology",
    "high_school_statistics",
    "high_school_us_history",
    "high_school_world_history",
    "human_aging",
    "human_sexuality",
    "international_law",
    "jurisprudence",
    "logical_fallacies",
    "machine_learning",
    "management",
    "marketing",
    "medical_genetics",
    "miscellaneous",
    "moral_disputes",
    "moral_scenarios",
    "nutrition",
    "philosophy",
    "prehistory",
    "professional_accounting",
    "professional_law",
    "professional_medicine",
    "professional_psychology",
    "public_relations",
    "security_studies",
    "sociology",
    "us_foreign_policy",
    "virology",
    "world_religions",
]


def process_docs(dataset, subject):
    return dataset.filter(lambda x: x["subject"] == subject)


process_functions = {
    f"process_{subject}": partial(process_docs, subject=subject) for subject in SUBJECTS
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
