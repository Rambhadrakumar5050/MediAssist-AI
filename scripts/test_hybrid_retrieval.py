# ============================================================
# Test Hybrid Medical Retrieval
# ============================================================

import os
import sys
import time


# ============================================================
# Project Root
# ============================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        ".."
    )
)

sys.path.append(PROJECT_ROOT)


# ============================================================
# Import Hybrid Retriever
# ============================================================

from src.hybrid_retriever import (
    HybridMedicalRetriever
)


# ============================================================
# Test Queries
# ============================================================

TEST_QUERIES = [

    "What is diabetes?",

    "What are the symptoms of diabetes?",

    "What are the symptoms of asthma?",

    "What causes COPD?",

    "What are the treatments for pneumonia?",

    "What is fever?",

    "What is cancer?",

    "What is the capital of France?",
]


# ============================================================
# Main
# ============================================================

def main():

    print(
        "======================================"
    )

    print(
        "     HYBRID RETRIEVAL TEST"
    )

    print(
        "======================================"
    )


    # --------------------------------------------------------
    # Initialize
    # --------------------------------------------------------

    print(
        "\nInitializing hybrid retriever..."
    )


    retriever = (
        HybridMedicalRetriever()
    )


    # --------------------------------------------------------
    # Test each query
    # --------------------------------------------------------

    for index, query in enumerate(
        TEST_QUERIES,
        start=1
    ):

        print(
            "\n"
            + "=" * 70
        )

        print(
            f"TEST {index}/{len(TEST_QUERIES)}"
        )

        print(
            "=" * 70
        )


        print(
            f"\nQuery: {query}"
        )


        start_time = time.time()


        results = (
            retriever.retrieve(
                query=query,
                k=5,
                threshold=0.35
            )
        )


        elapsed = (
            time.time()
            - start_time
        )


        print(
            f"\nRetrieved "
            f"{len(results)} results "
            f"in {elapsed:.3f} seconds."
        )


        if not results:

            print(
                "\nNo relevant results found."
            )

            continue


        print(
            "\nTop Hybrid Results:"
        )


        for rank, result in enumerate(
            results,
            start=1
        ):

            print(
                f"\n{rank}. "
                f"Hybrid Score: "
                f"{result.get('hybrid_score', 0):.4f}"
            )

            print(
                f"   Retrieval Method: "
                f"{result.get('retrieval_method', 'Unknown')}"
            )

            print(
                f"   Question: "
                f"{result.get('question', '')}"
            )

            print(
                f"   Source: "
                f"{result.get('source', '')}"
            )

            if result.get("topic"):

                print(
                    f"   KG Topic: "
                    f"{result.get('topic')}"
                )

            print(
                f"   Answer Preview: "
                f"{result.get('answer', '')[:250]}"
            )


    # --------------------------------------------------------
    # Finish
    # --------------------------------------------------------

    print(
        "\n"
        + "=" * 70
    )

    print(
        "Hybrid retrieval testing complete."
    )

    print(
        "=" * 70
    )


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":
    main()