import pandas as pd


DATA_PATH = "data/processed/medical_qa.csv"


def main():

    print("=" * 70)
    print("             MEDQUAD DATASET ANALYSIS")
    print("=" * 70)

    # ----------------------------------------
    # Load dataset
    # ----------------------------------------

    df = pd.read_csv(DATA_PATH)

    print("\nDataset shape:")
    print(df.shape)

    # ----------------------------------------
    # Columns
    # ----------------------------------------

    print("\nColumns:")
    for column in df.columns:
        print("-", column)

    # ----------------------------------------
    # Missing values
    # ----------------------------------------

    print("\nMissing values:")
    print(df.isnull().sum())

    # ----------------------------------------
    # Duplicate records
    # ----------------------------------------

    print("\nDuplicate question-answer pairs:")

    duplicates = df.duplicated(
        subset=["question", "answer"]
    ).sum()

    print(duplicates)

    # ----------------------------------------
    # Sources
    # ----------------------------------------

    print("\nTop sources:")

    print(
        df["source"]
        .value_counts()
        .head(15)
    )

    # ----------------------------------------
    # Question types
    # ----------------------------------------

    print("\nQuestion types:")

    print(
        df["qtype"]
        .value_counts()
    )

    # ----------------------------------------
    # Question length
    # ----------------------------------------

    df["question_length"] = (
        df["question"]
        .astype(str)
        .str.len()
    )

    print("\nQuestion length statistics:")

    print(
        df["question_length"]
        .describe()
    )

    # ----------------------------------------
    # Answer length
    # ----------------------------------------

    df["answer_length"] = (
        df["answer"]
        .astype(str)
        .str.len()
    )

    print("\nAnswer length statistics:")

    print(
        df["answer_length"]
        .describe()
    )

    # ----------------------------------------
    # Shortest questions
    # ----------------------------------------

    print("\nShortest questions:")

    print(
        df.sort_values(
            "question_length"
        )[[
            "question",
            "answer"
        ]].head(10).to_string(
            index=False
        )
    )

    # ----------------------------------------
    # Longest questions
    # ----------------------------------------

    print("\nLongest questions:")

    print(
        df.sort_values(
            "question_length",
            ascending=False
        )[[
            "question",
            "answer"
        ]].head(10).to_string(
            index=False
        )
    )

    # ----------------------------------------
    # Sample records
    # ----------------------------------------

    print("\nRandom sample:")

    print(
        df.sample(
            min(5, len(df)),
            random_state=42
        )[[
            "focus",
            "qtype",
            "question",
            "answer"
        ]].to_string(
            index=False
        )
    )

    print("\n" + "=" * 70)
    print("                  EDA COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()