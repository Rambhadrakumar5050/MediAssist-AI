import os
import sys

import pandas as pd

# Allow Python to find the src package
sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            ".."
        )
    )
)

from src.data_loader import load_medquad
from src.preprocessing import clean_dataframe


RAW_PATH = "data/raw/MedQuAD"
OUTPUT_PATH = "data/processed/medical_qa.csv"


def main():

    print("======================================")
    print("      MedQuAD Data Preparation")
    print("======================================")

    # ----------------------------------
    # 1. Load raw dataset
    # ----------------------------------

    print("\n[1/4] Loading MedQuAD...")

    df = load_medquad(RAW_PATH)

    if df.empty:

        print(
            "ERROR: No usable records were found."
        )

        return

    print(
        f"Loaded {len(df)} usable QA pairs."
    )

    # ----------------------------------
    # 2. Clean dataset
    # ----------------------------------

    print("\n[2/4] Cleaning dataset...")

    df = clean_dataframe(df)

    print(
        f"Records after cleaning: {len(df)}"
    )

    # ----------------------------------
    # 3. Create output directory
    # ----------------------------------

    print("\n[3/4] Creating output directory...")

    os.makedirs(
        os.path.dirname(OUTPUT_PATH),
        exist_ok=True
    )

    # ----------------------------------
    # 4. Save processed dataset
    # ----------------------------------

    print("\n[4/4] Saving processed dataset...")

    df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8"
    )

    print(
        f"\nDataset saved to:\n{OUTPUT_PATH}"
    )

    print("\nDataset shape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 5 records:")
    print(
        df[
            [
                "question",
                "answer"
            ]
        ].head()
    )

    print("\n======================================")
    print("       Data preparation complete!")
    print("======================================")


if __name__ == "__main__":
    main()