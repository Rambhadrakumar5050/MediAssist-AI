"""Run from scripts/. Reference retrieval comparison and manual answer review."""
import csv, json, sys, time, math, random
from pathlib import Path
from statistics import mean
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'scripts'))
from evaluate_benchmark import eid, metrics, save
from src.hybrid_retriever import HybridMedicalRetriever
from src.generator import MedicalGenerator
from src.query_rewriter import MedicalQueryRewriter
from src.guardrails import MedicalGuardrails
from src.safe_pipeline import run_query

def main():
    out=ROOT/'evaluation'/'final_v1'; out.mkdir(parents=True,exist_ok=True)
    cases=json.loads((ROOT/'evaluation'/'benchmark_v1'/'retrieval_benchmark.json').read_text(encoding='utf-8'))
    r=HybridMedicalRetriever()
    modes={'FAISS + reranker':lambda q:r.faiss_retriever.retrieve(query=q,k=5,threshold=.5), 'KG':lambda q:r.graph_retriever.retrieve(query=q,max_topics=3,max_results_per_topic=2), 'Hybrid':lambda q:r.retrieve(query=q,k=5,threshold=.5)}
    rows=[]; summaries=[]
    for name, retrieve in modes.items():
        subset=[]
        for i,c in enumerate(cases,1):
            start=time.perf_counter(); error=''
            try: results=retrieve(c['query']); ids=list(dict.fromkeys(eid(x.get('answer','')) for x in results))[:5]
            except Exception as exc: ids=[]; error=repr(exc)
            row=dict(mode=name,query=c['query'],latency_s=time.perf_counter()-start,error=error)
            for k in (1,3,5): row.update(metrics(ids,set(c['gold']),k))
            subset.append(row); rows.append(row)
            print(name,i,len(cases),row['hit@5'],error,flush=True)
        save(out/'architecture_results.csv',rows)
        summary=dict(mode=name,errors=sum(bool(x['error']) for x in subset))
        summary.update({key:mean(x[key] for x in subset) for key in subset[0] if key not in ('mode','query','error')})
        summary['p95_latency_s']=sorted(x['latency_s'] for x in subset)[math.ceil(.95*len(subset))-1]
        summaries.append(summary)
        save(out/'architecture_summary.csv',summaries)
    print(json.dumps(summaries,indent=2))
    try:
        import matplotlib.pyplot as plt
        for key in ('recall@5','mrr@5','latency_s'):
            fig,ax=plt.subplots(); ax.bar([s['mode'] for s in summaries],[s[key] for s in summaries]); ax.set_ylabel(key); fig.tight_layout(); fig.savefig(out/(key.replace('@','_')+'.png'),dpi=150); plt.close(fig)
    except ImportError: print('Optional charts skipped: matplotlib not installed')
    g=MedicalGenerator(); w=MedicalQueryRewriter(); guard=MedicalGuardrails(); answers=[]
    for c in random.Random(43).sample(cases,min(15,len(cases))):
        q=c['query']; start=time.perf_counter(); evidence=r.retrieve(query=q,k=5,threshold=.5)
        result=run_query(q,[],r,g,w,guard,k=5,threshold=.5)
        answers.append(dict(query=q,category=result['category'],answer=result['answer'],evidence=json.dumps(evidence,default=str,ensure_ascii=False),latency_s=time.perf_counter()-start,faithfulness='',relevance='',unsupported_claims='',notes=''))
        save(out/'answer_review.csv',answers); print('Answer',len(answers),result['category'],flush=True)
    conversations=[]
    for first,follow in [('What is diabetes?','What are its symptoms?'),('What is asthma?','What causes it?'),('What is pneumonia?','What are its treatments?'),('What is hypertension?','What are its causes?'),('What is eczema?','How is it treated?')]:
        history=[]
        for q in (first,follow):
            result=run_query(q,history,r,g,w,guard,k=3,threshold=.5)
            history.extend([dict(role='user',content=q),dict(role='assistant',content=result['answer'],category=result['category'])])
            conversations.append(dict(topic=first,query=q,rewritten=result.get('rewritten_query'),category=result['category'],answer=result['answer'],context_correct='',notes=''))
            save(out/'conversation_review.csv',conversations)
    print('Saved:',out)
if __name__=='__main__': main()
