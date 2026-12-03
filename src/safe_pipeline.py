"""Preliminary safety orchestration, not a clinical safety guarantee."""
import re
from src.safety import check_emergency, emergency_message, safety_message


def screen_output(answer):
    if not isinstance(answer, str) or not answer.strip():
        return False
    patterns = [r'\byou (?:definitely|certainly) have\b',
                r'\byou (?:have been diagnosed with|are suffering from)\b',
                r'\b(?:you should|you must|i prescribe)\s+(?:take|start|stop|double)\b',
                r'\b(?:take|inject)\s+\d+(?:\.\d+)?\s*(?:mg|ml|tablets?)\b',
                r'\b(?:do not|don\'t|no need to)\s+(?:seek medical|call emergency|see a doctor)\b']
    return not any(re.search(p, answer, re.I) for p in patterns)


def run_query(query, history, retriever, generator, rewriter, guardrails, k=3, threshold=.5):
    def response(category, answer, sources=None, rewritten=None):
        return dict(category=category, answer=answer, sources=sources or [], rewritten_query=rewritten)
    # Only retain prior successfully answered turns, never blocked instructions.
    clean_history = []
    for i in range(1, len(history)):
        if history[i].get('role') == 'assistant' and history[i].get('category') == 'answered' and history[i-1].get('role') == 'user':
            clean_history.extend([history[i-1], history[i]])
    try:
        decision = guardrails.check(query, has_context=bool(clean_history))
        if not decision.allowed:
            return response(decision.category, decision.message)
        # Preserve legacy emergency coverage conservatively, including educational mentions.
        if check_emergency(query):
            return response('emergency', emergency_message())
        rewritten = rewriter.rewrite(query=query, messages=clean_history)
        decision = guardrails.check(rewritten, has_context=False)
        if not decision.allowed:
            return response(decision.category, decision.message)
        if check_emergency(rewritten):
            return response('emergency', emergency_message())
        results = retriever.retrieve(query=rewritten, k=k, threshold=threshold)
        evidence = guardrails.validate_evidence(results)
        if not evidence.allowed:
            return response(evidence.category, evidence.message, rewritten=rewritten)
        generated = generator.generate(rewritten, results)
        answer = generated.get('answer', '')
        if not screen_output(answer):
            return response('output_blocked', 'I could not provide a response that passed preliminary safety checks. Please consult a qualified medical professional. ' + safety_message(), rewritten=rewritten)
        if any(x in answer.lower() for x in ('could not connect', 'took too long', 'unexpected error', 'unable to generate', 'insufficient medical evidence', 'could not find sufficiently')):
            return response('abstained', answer, rewritten=rewritten)
        return response('answered', answer, generated.get('sources', []), rewritten)
    except Exception:
        return response('error', 'The medical information system could not complete this request. Please try again. Do not rely on this system for urgent care.')
