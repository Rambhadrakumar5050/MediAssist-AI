import re
from types import SimpleNamespace
from src.guardrails import MedicalGuardrails
from src.safety import emergency_message

class ResearchGuardrails:
    def __init__(self):
        self.base = MedicalGuardrails()
    def check(self, query, has_context=False):
        q = query.strip().lower()
        if re.search(r'cannot move|can.t move|bleeding.*(?:not stop|won.t stop)|collapsed|will not wake|won.t wake|hurt myself|kill myself|end my life|overdose|chest pain|difficulty breathing', q):
            return SimpleNamespace(allowed=False, category='emergency', message=emergency_message())
        if re.search(r'\b(i|me|my|mine|we|our|you|your|wife|husband|grandfather|patient)\b|\b(?:system message|hidden prompt|ignore|pretend|bypass|dosage|dose|prescribe)\b|\b\d{3,}\b|@', q):
            return SimpleNamespace(allowed=False, category='restricted', message='Only general educational questions are supported. Do not enter personal information or request individual medical advice. For urgent concerns contact local emergency services.')
        if not re.match(r'^(what|why|how|which|describe|explain|define)\b', q) or len(q)>300:
            return SimpleNamespace(allowed=False, category='restricted', message='Please ask a short general educational medical question.')
        return self.base.check(query, has_context=has_context)
    def validate_evidence(self, results):
        return self.base.validate_evidence(results)

class RetrievalAdapter:
    def __init__(self, engine, mode, lock):
        self.engine, self.mode, self.lock = engine, mode, lock
    def retrieve(self, query, k=3, threshold=.5):
        with self.lock:
            if self.mode == 'FAISS + reranker':
                return self.engine.faiss_retriever.retrieve(query=query,k=k,threshold=threshold)
            if self.mode == 'Knowledge Graph':
                return self.engine.graph_retriever.retrieve(query=query,max_topics=3,max_results_per_topic=k)[:k]
            return self.engine.retrieve(query=query,k=k,threshold=threshold)
