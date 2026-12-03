# ============================================================
# Test Medical Knowledge Graph
# ============================================================

import os
import sys


# ============================================================
# Project Root
# ============================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        ".."
    )
)

sys.path.append(
    PROJECT_ROOT
)


# ============================================================
# Import Retriever
# ============================================================

from src.knowledge_retriever import (
    MedicalKnowledgeGraphRetriever
)


# ============================================================
# Main
# ============================================================

def main():

    print(
        "======================================"
    )

    print(
        "     Medical Knowledge Graph Test"
    )

    print(
        "======================================\n"
    )


    # ========================================================
    # Load Graph
    # ========================================================

    retriever = (
        MedicalKnowledgeGraphRetriever()
    )


    # ========================================================
    # Graph Statistics
    # ========================================================

    statistics = (
        retriever.statistics()
    )


    print(
        "\n======================================"
    )

    print(
        "Graph Statistics"
    )

    print(
        "======================================"
    )

    print(
        f"Nodes: "
        f"{statistics['nodes']}"
    )

    print(
        f"Edges: "
        f"{statistics['edges']}"
    )


    # ========================================================
    # Test Queries
    # ========================================================

    test_queries = [

        "diabetes",

        "asthma",

        "pneumonia",

        "fever",

        "COPD",

        "cancer",

        "What are the symptoms of diabetes?",

        "What are the symptoms of asthma?",

        "What causes COPD?",

    ]


    # ========================================================
    # Run Tests
    # ========================================================

    for query in test_queries:

        print(
            "\n"
            + "=" * 60
        )

        print(
            f"QUERY: {query}"
        )

        print(
            "=" * 60
        )


        results = retriever.retrieve(
            query=query,
            max_topics=3,
            max_results_per_topic=2
        )


        if not results:

            print(
                "NO KNOWLEDGE GRAPH RESULTS FOUND."
            )

            continue


        # ----------------------------------------------------
        # Display results
        # ----------------------------------------------------

        for index, result in enumerate(
            results,
            start=1
        ):

            print(
                f"\nResult #{index}"
            )

            print(
                f"Topic: "
                f"{result.get('topic', '')}"
            )

            print(
                f"Topic score: "
                f"{result.get('topic_score', 0):.4f}"
            )

            print(
                f"Source: "
                f"{result.get('source', '')}"
            )

            print(
                "Information:"
            )

            answer = result.get(
                "answer",
                ""
            )


            # Keep terminal output readable.
            if len(answer) > 500:

                answer = (
                    answer[:500]
                    + "..."
                )


            print(
                answer
            )


    # ========================================================
    # Direct Question Search
    # ========================================================

    print(
        "\n"
        + "=" * 60
    )

    print(
        "DIRECT QUESTION SEARCH TEST"
    )

    print(
        "=" * 60
    )


    question_query = (
        "symptoms of diabetes"
    )


    question_results = (
        retriever.search_questions(
            question_query,
            max_results=5
        )
    )


    print(
        f"\nQuery: {question_query}"
    )


    if not question_results:

        print(
            "No matching questions found."
        )

    else:

        for index, result in enumerate(
            question_results,
            start=1
        ):

            print(
                f"\nQuestion #{index}"
            )

            print(
                f"Score: "
                f"{result['score']:.4f}"
            )

            print(
                f"Question: "
                f"{result['question']}"
            )

            print(
                f"Source: "
                f"{result['source']}"
            )


    # ========================================================
    # Complete
    # ========================================================

    print(
        "\n"
        + "=" * 60
    )

    print(
        "Knowledge Graph testing complete."
    )

    print(
        "=" * 60
    )


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":

    main()