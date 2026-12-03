import os
import sys

import numpy as np

sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            ".."
        )
    )
)

from src.embeddings import EmbeddingModel


def cosine_similarity(a, b):

    return np.dot(a, b)


def main():

    model = EmbeddingModel()

    sentences = [
        "What are the symptoms of diabetes?",
        "How can I know if I have diabetes?",
        "What is diabetes?",
        "What causes diabetes?",
        "What is the weather today?"
    ]

    embeddings = model.encode(sentences)

    print("\nSemantic Similarity Results\n")
    print("=" * 70)

    query_index = 0

    for i in range(len(sentences)):

        if i == query_index:
            continue

        similarity = cosine_similarity(
            embeddings[query_index],
            embeddings[i]
        )

        print(
            f"\nQuery: {sentences[query_index]}"
        )

        print(
            f"Comparison: {sentences[i]}"
        )

        print(
            f"Similarity: {similarity:.4f}"
        )

        print("-" * 70)


if __name__ == "__main__":
    main()