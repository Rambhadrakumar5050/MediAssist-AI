# ============================================================
# Medical Retriever
# ============================================================

import numpy as np
import pickle
import re
import hashlib

def evidence_id(answer):
    return hashlib.sha256(" ".join(str(answer).lower().split()).encode("utf-8")).hexdigest()

def normalize_focus(text):
    return " ".join(re.findall(r"[a-z0-9]+", str(text).lower()))

def explicit_topic(query):
    q = normalize_focus(query)
    patterns = [r"what (?:is|are) (?:the )?(?:symptoms|signs|causes|treatments|treatment|risk factors) (?:of|for) (.+)", r"what causes (.+)", r"(?:what is|what are|tell me about|define) (.+)", r"(?:symptoms|causes|treatments|treatment) (?:of|for) (.+)", r"how to (?:treat|prevent) (.+)"]
    for pattern in patterns:
        m = re.fullmatch(pattern, q)
        if m:
            return m.group(1)
    return q


from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore
from src.reranker import MedicalReranker, detect_intents


# ============================================================
# Medical Retriever
# ============================================================

class MedicalRetriever:

    def __init__(
        self,
        embedding_path,
        metadata_path
    ):

        # ----------------------------------------------------
        # Load embeddings
        # ----------------------------------------------------

        print("Loading stored embeddings...")

        self.embeddings = np.load(
            embedding_path
        )

        print(
            f"Loaded embeddings: "
            f"{self.embeddings.shape}"
        )


        # ----------------------------------------------------
        # Load metadata
        # ----------------------------------------------------

        print("Loading metadata...")

        with open(
            metadata_path,
            "rb"
        ) as file:

            self.metadata = pickle.load(
                file
            )

        print(
            f"Loaded metadata: "
            f"{len(self.metadata)} records."
        )


        # ----------------------------------------------------
        # Embedding model
        # ----------------------------------------------------

        self.embedding_model = (
            EmbeddingModel()
        )


        # ----------------------------------------------------
        # FAISS
        # ----------------------------------------------------

        self.vector_store = VectorStore(
            self.embeddings
        )


        # ----------------------------------------------------
        # Reranker
        # ----------------------------------------------------

        self.reranker = MedicalReranker(
            self.metadata
        )

        self._build_focus_indexes()

    def _build_focus_indexes(self):
        self.focus_index = {}
        self.answer_focus = {}
        for index, (focus, answer) in enumerate(zip(self.metadata["focus"], self.metadata["answer"])):
            normalized = normalize_focus(focus)
            if normalized and normalized not in {"nan", "none"}:
                self.focus_index.setdefault(normalized, []).append(index)
                self.answer_focus.setdefault(evidence_id(answer), set()).add(normalized)
        print(f"Medical focus index created with {len(self.focus_index)} unique topics.")


    # ========================================================
    # Retrieve
    # ========================================================

    def retrieve(
        self,
        query,
        k=5,
        threshold=0.50
    ):

        # ----------------------------------------------------
        # Query embedding
        # ----------------------------------------------------

        query_embedding = (
            self.embedding_model.encode_query(
                query
            )
        )


        # ----------------------------------------------------
        # Semantic search
        # ----------------------------------------------------

        semantic_k = min(
            max(k * 10, 50),
            len(self.metadata)
        )

        scores, indices = (
            self.vector_store.search(
                query_embedding,
                semantic_k
            )
        )


        # ----------------------------------------------------
        # Semantic candidates
        # ----------------------------------------------------

        semantic_results = []

        for score, index in zip(
            scores,
            indices
        ):

            score = float(score)

            if score < 0.30:
                continue

            semantic_results.append(
                {
                    "index": int(index),
                    "score": score
                }
            )


        # ----------------------------------------------------
        # Reranking
        # ----------------------------------------------------

        if not hasattr(self, "focus_index") or not hasattr(self, "answer_focus"):
            self._build_focus_indexes()
        topic = explicit_topic(query)
        exact_indices = self.focus_index.get(topic, [])
        if exact_indices:
            # Score every exact-focus candidate using the existing normalized vectors.
            semantic_results = [{"index": i, "score": float(np.dot(self.embeddings[i].reshape(-1), np.asarray(query_embedding).reshape(-1)))} for i in exact_indices]

        reranked = self.reranker.rerank(
            query=query,
            semantic_results=semantic_results,
            top_k=len(self.metadata) if exact_indices else max(k * 4, 20)
        )


        # ----------------------------------------------------
        # Final results
        # ----------------------------------------------------

        results = []

        seen_questions = set()
        if exact_indices:
            allowed = set(exact_indices)
            reranked = [item for item in reranked if item["index"] in allowed]
            intents = detect_intents(query)
            specific = intents - {"definition"}
            if specific:
                reranked = [item for item in reranked if specific.intersection(detect_intents(str(self.metadata.iloc[item["index"]]["question"])))]
        # Answer-aware scoring over a bounded candidate pool.
        reranked = reranked[:max(30, k * 4)]
        if reranked:
            answers = [str(self.metadata.iloc[item["index"]]["answer"])[:700] for item in reranked]
            vectors = [np.asarray(self.embedding_model.encode_query(answer)).reshape(-1) for answer in answers]
            definition = bool(re.match(r"^(what is|what are|define|tell me about) ", normalize_focus(query))) and not (detect_intents(query) - {"definition"}) if exact_indices else False
            for item, answer, vector in zip(reranked, answers, vectors):
                item["answer_score"] = float(np.dot(vector.reshape(-1), np.asarray(query_embedding).reshape(-1)))
                item["final_score"] += 0.45 * item["answer_score"]
                if definition and re.search(r"\b" + re.escape(topic) + r" (?:is|are|means|refers to)\b", normalize_focus(answer[:220])):
                    item["final_score"] += 0.30
            reranked.sort(key=lambda item: item["final_score"], reverse=True)


        for item in reranked:

            index = item["index"]

            semantic_score = float(
                item["semantic_score"]
            )

            keyword_score = float(
                item["keyword_score"]
            )

            topic_score = float(
                item["topic_score"]
            )

            final_score = float(
                item["final_score"]
            )


            record = self.metadata.iloc[
                index
            ]


            question = str(
                record["question"]
            ).strip()


            question_key = evidence_id(record["answer"])


            # ------------------------------------------------
            # Duplicate prevention
            # ------------------------------------------------

            if question_key in seen_questions:
                continue


            # ------------------------------------------------
            # Relevance gate
            #
            # A lexical match alone is NOT enough.
            #
            # This prevents:
            #
            # "capital of France"
            #
            # from matching:
            #
            # "slipped capital femoral epiphysis"
            # ------------------------------------------------

            if (
                semantic_score < threshold
                and topic_score < 0.80
            ):
                continue


            # ------------------------------------------------
            # Additional protection against weak matches
            # ------------------------------------------------

            if (
                semantic_score < 0.35
                and topic_score < 0.80
            ):
                continue


            seen_questions.add(
                question_key
            )


            results.append(
                {
                    "evidence_id": question_key,
                    "qid": str(record.get("qid", "")),
                    "document_id": str(record.get("document_id", "")),
                    "answer_score": item.get("answer_score", 0.0),
                    "question":
                        question,

                    "answer":
                        str(
                            record["answer"]
                        ),

                    "score":
                        final_score,

                    "semantic_score":
                        semantic_score,

                    "keyword_score":
                        keyword_score,

                    "topic_score":
                        topic_score,

                    "intent_score":
                        float(
                            item["intent_score"]
                        ),

                    "focus_score":
                        float(
                            item["focus_score"]
                        ),

                    "source":
                        str(
                            record["source"]
                        ),

                    "url":
                        str(
                            record["url"]
                        ),

                    "focus":
                        str(
                            record["focus"]
                        )
                }
            )


            if len(results) >= k:
                break


        return results