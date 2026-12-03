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
    print("              MEDICAL RAG CHATBOT TEST")
    print("=" * 70)

    print("\nInitializing retriever...")

    retriever = MedicalRetriever(
        EMBEDDING_PATH,
        METADATA_PATH
    )

    print("\nInitializing LLM...")

    generator = MedicalGenerator()

    query = (
        "What are the symptoms of diabetes?"
    )

    print("\n")
    print("=" * 70)
    print("USER QUESTION")
    print("=" * 70)

    print(query)

    print("\nRetrieving medical information...")

    results = retriever.retrieve(
        query,
        k=3,
        threshold=0.50
    )

    print(
        f"Retrieved {len(results)} "
        f"relevant sources."
    )

    print("\nGenerating answer...")

    answer = generator.generate(
        query,
        results
    )

    print("\n")
    print("=" * 70)
    print("CHATBOT RESPONSE")
    print("=" * 70)

    print(answer)

    print("\n")
    print("=" * 70)
    print("TEST COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()