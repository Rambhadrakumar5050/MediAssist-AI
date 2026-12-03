# ============================================================
# Build Medical Knowledge Graph
# ============================================================

import os
import sys

import pandas as pd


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
# Import Knowledge Graph
# ============================================================

from knowledge_graph.graph_builder import (
    MedicalKnowledgeGraph
)


# ============================================================
# Paths
# ============================================================

DATA_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "medical_qa.csv"
)

OUTPUT_PATH = os.path.join(
    PROJECT_ROOT,
    "knowledge_graph",
    "medical_graph.pkl"
)


# ============================================================
# Main
# ============================================================

def main():

    print(
        "======================================"
    )

    print(
        "      Medical Knowledge Graph"
    )

    print(
        "======================================\n"
    )


    # ========================================================
    # Check Dataset
    # ========================================================

    if not os.path.exists(
        DATA_PATH
    ):

        print(
            "ERROR: Processed MedQuAD dataset "
            "was not found."
        )

        print(
            f"Expected path:\n{DATA_PATH}"
        )

        return


    # ========================================================
    # Load Dataset
    # ========================================================

    print(
        "[1/4] Loading processed MedQuAD..."
    )

    dataframe = pd.read_csv(
        DATA_PATH
    )

    print(
        f"Loaded {len(dataframe)} records."
    )


    # ========================================================
    # Create Graph
    # ========================================================

    print(
        "\n[2/4] Creating knowledge graph..."
    )

    knowledge_graph = (
        MedicalKnowledgeGraph()
    )


    # ========================================================
    # Build Graph
    # ========================================================

    print(
        "\n[3/4] Building graph..."
    )

    knowledge_graph.build_from_dataframe(
        dataframe
    )


    # ========================================================
    # Save Graph
    # ========================================================

    print(
        "\n[4/4] Saving graph..."
    )

    knowledge_graph.save(
        OUTPUT_PATH
    )


    # ========================================================
    # Statistics
    # ========================================================

    statistics = (
        knowledge_graph.statistics()
    )


    print(
        "\n======================================"
    )

    print(
        "       Knowledge Graph Statistics"
    )

    print(
        "======================================"
    )

    print(
        f"Total nodes : "
        f"{statistics['nodes']}"
    )

    print(
        f"Total edges : "
        f"{statistics['edges']}"
    )


    print(
        "\nNode types:"
    )

    for node_type, count in (
        statistics["node_types"].items()
    ):

        print(
            f"  {node_type}: {count}"
        )


    print(
        "\nRelationship types:"
    )

    for relation, count in (
        statistics[
            "relationship_types"
        ].items()
    ):

        print(
            f"  {relation}: {count}"
        )


    print(
        "\n======================================"
    )

    print(
        "Knowledge graph created successfully!"
    )

    print(
        "======================================"
    )


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":

    main()