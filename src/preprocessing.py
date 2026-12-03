import re


def clean_text(text):
    """
    Basic text cleaning for medical questions and answers.
    """

    if not isinstance(text, str):
        return ""

    # Remove excessive whitespace
    text = re.sub(r"\s+", " ", text)

    # Remove leading/trailing spaces
    text = text.strip()

    return text


def clean_dataframe(df):
    """
    Clean the medical QA DataFrame.
    """

    df = df.copy()

    # Clean question and answer text
    df["question"] = df["question"].apply(clean_text)
    df["answer"] = df["answer"].apply(clean_text)

    # Remove empty records
    df = df[
        (df["question"] != "") &
        (df["answer"] != "")
    ]

    # Remove duplicate question-answer pairs
    df = df.drop_duplicates(
        subset=["question", "answer"]
    )

    # Reset index
    df = df.reset_index(drop=True)

    return df