# ============================================================
# Medical Knowledge Graph Builder
# ============================================================

import os
import pickle
import re

import networkx as nx
import pandas as pd


# ============================================================
# Medical Knowledge Graph
# ============================================================

class MedicalKnowledgeGraph:

    def __init__(self):

        self.graph = nx.MultiDiGraph()

        print(
            "Medical Knowledge Graph initialized."
        )


    # ========================================================
    # Normalize Text
    # ========================================================

    @staticmethod
    def normalize_text(text):

        if not isinstance(text, str):
            return ""

        text = re.sub(
            r"\s+",
            " ",
            text
        )

        return text.strip()


    # ========================================================
    # Create Safe Node ID
    # ========================================================

    @staticmethod
    def make_node_id(
        node_type,
        value
    ):

        normalized = (
            str(value)
            .lower()
            .strip()
        )

        normalized = re.sub(
            r"\s+",
            "_",
            normalized
        )

        normalized = re.sub(
            r"[^a-z0-9_]",
            "",
            normalized
        )

        return (
            f"{node_type}:{normalized}"
        )


    # ========================================================
    # Add Entity Node
    # ========================================================

    def add_entity(
        self,
        node_id,
        label,
        node_type,
        **attributes
    ):

        if node_id not in self.graph:

            self.graph.add_node(
                node_id,
                label=label,
                type=node_type,
                **attributes
            )

        return node_id


    # ========================================================
    # Add Relationship
    # ========================================================

    def add_relationship(
        self,
        source,
        target,
        relation
    ):

        self.graph.add_edge(
            source,
            target,
            relation=relation
        )


    # ========================================================
    # Extract Medical Topics
    # ========================================================

    def extract_topics(
        self,
        focus,
        question
    ):

        topics = []

        focus = self.normalize_text(
            focus
        )

        question = self.normalize_text(
            question
        )

        if focus:

            topics.append(
                focus
            )

        # ----------------------------------------------------
        # Common medical topic patterns
        # ----------------------------------------------------

        patterns = [

            r"\b(?:what is|what are)\s+(.+?)(?:\?|$)",

            r"\bsymptoms of\s+(.+?)(?:\?|$)",

            r"\bcauses of\s+(.+?)(?:\?|$)",

            r"\btreatment of\s+(.+?)(?:\?|$)",

            r"\btreatments for\s+(.+?)(?:\?|$)",

            r"\bprevention of\s+(.+?)(?:\?|$)",

            r"\bdiagnosis of\s+(.+?)(?:\?|$)",
        ]

        question_lower = question.lower()

        for pattern in patterns:

            match = re.search(
                pattern,
                question_lower
            )

            if match:

                topic = (
                    match.group(1)
                    .strip()
                )

                if topic:

                    topics.append(
                        topic
                    )

        # ----------------------------------------------------
        # Remove duplicates
        # ----------------------------------------------------

        unique_topics = []

        seen = set()

        for topic in topics:

            normalized = topic.lower()

            if normalized not in seen:

                seen.add(
                    normalized
                )

                unique_topics.append(
                    topic
                )

        return unique_topics


    # ========================================================
    # Add MedQuAD Record
    # ========================================================

    def add_record(
        self,
        row,
        record_number
    ):

        question = self.normalize_text(
            row.get(
                "question",
                ""
            )
        )

        answer = self.normalize_text(
            row.get(
                "answer",
                ""
            )
        )

        focus = self.normalize_text(
            row.get(
                "focus",
                ""
            )
        )

        source = self.normalize_text(
            row.get(
                "source",
                ""
            )
        )

        url = self.normalize_text(
            row.get(
                "url",
                ""
            )
        )

        document_id = self.normalize_text(
            row.get(
                "document_id",
                ""
            )
        )

        qid = self.normalize_text(
            row.get(
                "qid",
                ""
            )
        )

        if not question or not answer:

            return


        # ====================================================
        # Question Node
        # ====================================================

        question_id = self.make_node_id(
            "question",
            f"{record_number}_{question}"
        )

        self.add_entity(
            question_id,
            question,
            "question",
            answer=answer,
            source=source,
            url=url,
            document_id=document_id,
            qid=qid
        )


        # ====================================================
        # Answer Node
        # ====================================================

        answer_id = self.make_node_id(
            "answer",
            f"{record_number}_{question}"
        )

        self.add_entity(
            answer_id,
            answer,
            "answer",
            source=source,
            url=url
        )


        self.add_relationship(
            question_id,
            answer_id,
            "has_answer"
        )


        # ====================================================
        # Source Node
        # ====================================================

        if source:

            source_id = self.make_node_id(
                "source",
                source
            )

            self.add_entity(
                source_id,
                source,
                "source",
                url=url
            )

            self.add_relationship(
                question_id,
                source_id,
                "from_source"
            )


        # ====================================================
        # Document Node
        # ====================================================

        if document_id:

            document_node_id = self.make_node_id(
                "document",
                document_id
            )

            self.add_entity(
                document_node_id,
                document_id,
                "document"
            )

            self.add_relationship(
                question_id,
                document_node_id,
                "belongs_to_document"
            )


        # ====================================================
        # Medical Topic Nodes
        # ====================================================

        topics = self.extract_topics(
            focus=focus,
            question=question
        )

        for topic in topics:

            topic_id = self.make_node_id(
                "medical_topic",
                topic
            )

            self.add_entity(
                topic_id,
                topic,
                "medical_topic"
            )

            self.add_relationship(
                question_id,
                topic_id,
                "about"
            )

            self.add_relationship(
                topic_id,
                answer_id,
                "has_information"
            )


    # ========================================================
    # Build Graph From DataFrame
    # ========================================================

    def build_from_dataframe(
        self,
        dataframe
    ):

        print(
            "\n======================================"
        )

        print(
            "     Building Medical Knowledge Graph"
        )

        print(
            "======================================\n"
        )

        total_records = len(
            dataframe
        )

        print(
            f"Records to process: "
            f"{total_records}"
        )

        processed = 0

        for index, row in dataframe.iterrows():

            self.add_record(
                row,
                index
            )

            processed += 1

            if processed % 1000 == 0:

                percentage = (
                    processed
                    / total_records
                    * 100
                )

                print(
                    f"Processed "
                    f"{processed}/"
                    f"{total_records} "
                    f"({percentage:.1f}%)"
                )

        print(
            "\n======================================"
        )

        print(
            "Knowledge Graph Construction Complete"
        )

        print(
            "======================================"
        )

        print(
            f"Nodes : "
            f"{self.graph.number_of_nodes()}"
        )

        print(
            f"Edges : "
            f"{self.graph.number_of_edges()}"
        )

        print(
            "======================================\n"
        )

        return self.graph


    # ========================================================
    # Save Graph
    # ========================================================

    def save(
        self,
        output_path
    ):

        directory = os.path.dirname(
            output_path
        )

        if directory:

            os.makedirs(
                directory,
                exist_ok=True
            )

        with open(
            output_path,
            "wb"
        ) as file:

            pickle.dump(
                self.graph,
                file
            )

        print(
            f"Knowledge graph saved to:\n"
            f"{output_path}"
        )


    # ========================================================
    # Load Graph
    # ========================================================

    @staticmethod
    def load(
        input_path
    ):

        with open(
            input_path,
            "rb"
        ) as file:

            graph = pickle.load(
                file
            )

        print(
            f"Knowledge graph loaded from:\n"
            f"{input_path}"
        )

        return graph


    # ========================================================
    # Get Topic Information
    # ========================================================

    def get_topic_information(
        self,
        topic
    ):

        topic_id = self.make_node_id(
            "medical_topic",
            topic
        )

        if topic_id not in self.graph:

            return []


        information = []

        for _, target, data in self.graph.out_edges(
            topic_id,
            data=True
        ):

            if data.get(
                "relation"
            ) != "has_information":

                continue

            answer_node = self.graph.nodes[
                target
            ]

            information.append(
                {
                    "answer": answer_node.get(
                        "label",
                        ""
                    ),
                    "source": answer_node.get(
                        "source",
                        ""
                    ),
                    "url": answer_node.get(
                        "url",
                        ""
                    )
                }
            )

        return information


    # ========================================================
    # Find Related Questions
    # ========================================================

    def get_related_questions(
        self,
        topic
    ):

        topic_id = self.make_node_id(
            "medical_topic",
            topic
        )

        if topic_id not in self.graph:

            return []


        questions = []

        for source, _, data in self.graph.in_edges(
            topic_id,
            data=True
        ):

            if data.get(
                "relation"
            ) != "about":

                continue

            question_node = self.graph.nodes[
                source
            ]

            questions.append(
                {
                    "question": question_node.get(
                        "label",
                        ""
                    ),
                    "source": question_node.get(
                        "source",
                        ""
                    ),
                    "url": question_node.get(
                        "url",
                        ""
                    )
                }
            )

        return questions


    # ========================================================
    # Get Graph Statistics
    # ========================================================

    def statistics(self):

        node_types = {}

        for _, data in self.graph.nodes(
            data=True
        ):

            node_type = data.get(
                "type",
                "unknown"
            )

            node_types[node_type] = (
                node_types.get(
                    node_type,
                    0
                ) + 1
            )

        relationship_types = {}

        for _, _, data in self.graph.edges(
            data=True
        ):

            relation = data.get(
                "relation",
                "unknown"
            )

            relationship_types[relation] = (
                relationship_types.get(
                    relation,
                    0
                ) + 1
            )

        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "node_types": node_types,
            "relationship_types": relationship_types
        }