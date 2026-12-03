import os
import sys


sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            ".."
        )
    )
)


from src.retriever import MedicalRetriever
from src.generator import MedicalGenerator


EMBEDDING_PATH = (
    "data/embeddings/embeddings.npy"
)

METADATA_PATH = (
    "data/embeddings/metadata.pkl"
)


def main():

    print("=" * 70)
    print("                 RAG PIPELINE TEST")
    print("=" * 70)

    retriever = MedicalRetriever(
        EMBEDDING_PATH,
        METADATA_PATH
    )

    generator = MedicalGenerator()

    query = (
        "What are the symptoms of diabetes?"
    )

    print("\n")
    print("=" * 70)
    print("USER QUESTION")
    print("=" * 70)

    print(query)

    results = retriever.retrieve(
        query,
        k=5,
        threshold=0.50
    )

    print("\n")
    print("=" * 70)
    print("RETRIEVED INFORMATION")
    print("=" * 70)

    for i, result in enumerate(
        results,
        start=1
    ):

        print(
            f"\n[{i}] "
            f"{result['question']}"
        )

        print(
            f"Similarity: "
            f"{result['score']:.4f}"
        )

        print(
            f"Source: "
            f"{result['source']}"
        )

    prompt = generator.generate(
        query,
        results
    )

    print("\n")
    print("=" * 70)
    print("GENERATED RAG PROMPT")
    print("=" * 70)

    print(prompt)

    print("\n")
    print("=" * 70)
    print("RAG PIPELINE TEST COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()