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


EMBEDDING_PATH = (
    "data/embeddings/embeddings.npy"
)

METADATA_PATH = (
    "data/embeddings/metadata.pkl"
)


def main():

    print("=" * 70)
    print("          MEDICAL RETRIEVER TEST")
    print("=" * 70)

    retriever = MedicalRetriever(
        EMBEDDING_PATH,
        METADATA_PATH
    )

    queries = [

        "What causes COPD?",

        "What are the symptoms of diabetes?",

        "How is cancer diagnosed?",

        "What are the symptoms of asthma?",

        "What is the treatment for pneumonia?",

        "What is the capital of France?"

    ]

    for query in queries:

        print("\n")
        print("=" * 70)
        print(f"QUERY: {query}")
        print("=" * 70)

        results = retriever.retrieve(
            query,
            k=5,
            threshold=0.50
        )

        if not results:

            print(
                "No sufficiently relevant "
                "medical information found."
            )

            continue

        for i, result in enumerate(
            results,
            start=1
        ):

            print(
                f"\nResult {i}"
            )

            print(
                f"Similarity: "
                f"{result['score']:.4f}"
            )

            print(
                f"Question: "
                f"{result['question']}"
            )

            print(
                f"Focus: "
                f"{result['focus']}"
            )

            print(
                f"Source: "
                f"{result['source']}"
            )

            print(
                f"Answer: "
                f"{result['answer'][:400]}"
            )

            print("-" * 70)


if __name__ == "__main__":
    main()