import os
import sys
import pickle

import numpy as np
import pandas as pd


sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            ".."
        )
    )
)

from src.embeddings import EmbeddingModel


DATA_PATH = "data/processed/medical_qa.csv"

EMBEDDING_PATH = (
    "data/embeddings/embeddings.npy"
)

METADATA_PATH = (
    "data/embeddings/metadata.pkl"
)


def main():

    print("=" * 70)
    print("          CREATING MEDICAL QUESTION EMBEDDINGS")
    print("=" * 70)

    # ------------------------------------------
    # Load dataset
    # ------------------------------------------

    print("\nLoading dataset...")

    df = pd.read_csv(DATA_PATH)

    print(
        f"Loaded {len(df)} records."
    )

    # ------------------------------------------
    # Load embedding model
    # ------------------------------------------

    model = EmbeddingModel()

    # ------------------------------------------
    # Extract questions
    # ------------------------------------------

    questions = (
        df["question"]
        .fillna("")
        .tolist()
    )

    print(
        f"\nCreating embeddings for "
        f"{len(questions)} questions..."
    )

    # ------------------------------------------
    # Create embeddings
    # ------------------------------------------

    embeddings = model.encode(
        questions
    )

    print(
        "\nEmbedding shape:"
    )

    print(
        embeddings.shape
    )

    # ------------------------------------------
    # Create directory
    # ------------------------------------------

    os.makedirs(
        "data/embeddings",
        exist_ok=True
    )

    # ------------------------------------------
    # Save embeddings
    # ------------------------------------------

    np.save(
        EMBEDDING_PATH,
        embeddings
    )

    # ------------------------------------------
    # Save metadata
    # ------------------------------------------

    with open(
        METADATA_PATH,
        "wb"
    ) as file:

        pickle.dump(
            df,
            file
        )

    # ------------------------------------------
    # Final information
    # ------------------------------------------

    print("\nFiles created:")

    print(
        f"Embeddings: {EMBEDDING_PATH}"
    )

    print(
        f"Metadata:   {METADATA_PATH}"
    )

    print("\n" + "=" * 70)
    print("       EMBEDDING CREATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()