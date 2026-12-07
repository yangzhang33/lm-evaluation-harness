"""
Greek MMLU in Greeklish (fixed spelling): utility functions for formatting questions and choices, and the local data loader.
Same as ../greekmmlu/utils.py except for the prompt, the subject names and the labels (Latin script).
"""

PROMPT = "Afto einai mia erotisi {}. Epilekse ti sosti apantisi!\n\nErotisi: {}\n{}\n\n Apantisi:"


# subjects_gr
subjects_gr = {
    "Economics": "Oikonomikon",
    "Education": "Paidagogikis",
    "Medicine": "Iatrikis",
    "Electrical Engineering": "Ilektrologon Mixanikon",
    "Greek Mythology": "Ellinikis Mythologias",
    "Computer Networks & Security": "Diktyon Ypologiston kai Asfaleias",
    "Law": "Nomikis",
    "Physics": "Fysikis",
    "Government and Politics": "Diakyvernisis kai Politikis",
    "Art": "Texnis",
    "Greek Literature": "Neoellinikis Logotexnias",
    "World History": "Pagkosmias Istorias",
    "General Knowledge": "Genikon Gnoseon",
    "World Religions": "Pagkosmion Thriskeion",
    "Mathematics": "Mathimatikon",
    "Clinical Knowledge": "Klinikon Gnoseon",
    "Driving Rules": "Kanonon Odikis Kykloforias",
    "Biology": "Viologias",
    "Civil Engineering": "Politikon Mixanikon",
    "Computer Science": "Epistimis Ypologiston",
    "Geography": "Geografias",
    "Chemistry": "Ximeias",
    "Prehistory": "Proistorias",
    "Agriculture": "Georgias",
    "Modern Greek Language": "Neoellinikis Glossas",
    "Accounting": "Logistikis",
    "Greek History": "Ellinikis Istorias",
    "Management": "Dioikisis Epixeiriseon",
    "Greek Traditions": "Ellinikon Paradoseon",
    "Maritime Safety and Rescue Operations": "Navagosostikon Leitourgion kai Asfaleias sti Thalassa",
}


# Latin choice labels (by position)
LABELS = ["A.", "B.", "C.", "D."]


def doc_to_text(doc):
    """
    Format the question with choices for Greek MMLU.

    Args:
        doc: Dictionary with 'question' and 'choices' fields

    Returns:
        Formatted question string
    """
    question = doc["question"]
    choices = doc["choices"]
    subject = doc["subject"]

    # Convert English subject to Greek
    subject_gr = subjects_gr.get(subject, subject)

    # Format choices with Latin labels
    formatted_choices = []
    for i, choice in enumerate(choices):
        formatted_choices.append(f"{LABELS[i]} {choice}")

    choices_text = "\n".join(formatted_choices)

    return PROMPT.format(subject_gr, question, choices_text)


def doc_to_choice(doc):
    """
    Extract choice labels based on number of choices.

    Args:
        doc: Dictionary with 'choices' field

    Returns:
        List of choice labels (e.g., ['A', 'B', 'C', 'D'])
    """
    num_choices = len(doc["choices"])
    return [LABELS[i][0] for i in range(num_choices)]

def load_dataset(subject, **kwargs):
    """The subject's dev and test splits from the parquet files shipped beside this file (no download)."""
    import os

    import datasets

    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "parquet", subject)
    return datasets.load_dataset(
        "parquet",
        data_files={s: os.path.join(d, f"{s}-00000-of-00001.parquet") for s in ("dev", "test")},
    )
