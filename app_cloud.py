import os
import time
import threading
import streamlit as st
from dotenv import load_dotenv
from src.hybrid_retriever import HybridMedicalRetriever
from src.cloud_generator import CloudGenerator
from src.guardrails import MedicalGuardrails
from src.safe_pipeline import screen_output

load_dotenv()
st.set_page_config(page_title='MediAssist AI', page_icon='🧬', layout='wide')
st.title('MediAssist AI')
st.caption('Hybrid RAG • Knowledge Graph • Retrieval research demo')
st.warning('Educational research prototype only. Not clinically validated. Do not use for diagnosis, treatment or emergencies. For urgent symptoms contact local emergency services.')
QUESTIONS = ('What is diabetes?', 'What are the symptoms of diabetes?', 'What is asthma?', 'What causes asthma?', 'What is pneumonia?', 'What is dengue?')
@st.cache_resource
def load_retriever():
    return HybridMedicalRetriever(), threading.Lock()

mode = st.sidebar.radio('Retrieval architecture', ['FAISS + reranker','Knowledge Graph','Hybrid RAG'])
question = st.selectbox('Choose an educational question', QUESTIONS)
st.sidebar.caption('Fixed questions only. No personal health data is collected by this interface.')
st.sidebar.markdown('**Local benchmark (100 corpus questions)**\n\nFAISS: Recall@5 100%\n\nKG: Recall@5 73%\n\nHybrid: Recall@5 100%')
st.sidebar.caption('Reference retrieval scores, not medical accuracy. Additional safety benchmark: 70% accuracy.')
if st.button('Retrieve and summarize', type='primary'):
    if question not in QUESTIONS:
        st.stop()
    decision = MedicalGuardrails().check(question, has_context=False)
    if not decision.allowed:
        st.warning(decision.message); st.stop()
    try:
        key = os.getenv('GROQ_API_KEY')
        model = os.getenv('GROQ_MODEL', 'openai/gpt-oss-20b')
        if not key:
            st.error('GROQ_API_KEY is not configured.'); st.stop()
        with st.spinner('Loading retrieval engine and searching evidence...'):
            engine, lock = load_retriever()
            start = time.perf_counter()
            with lock:
                if mode == 'FAISS + reranker':
                    results = engine.faiss_retriever.retrieve(query=question,k=3,threshold=.5)
                elif mode == 'Knowledge Graph':
                    results = engine.graph_retriever.retrieve(query=question,max_topics=3,max_results_per_topic=2)[:3]
                else:
                    results = engine.retrieve(query=question,k=3,threshold=.5)
            elapsed = time.perf_counter()-start
        results = [r for r in results if str(r.get('answer') or '').strip()]
        if not results:
            st.info('No usable evidence retrieved.'); st.stop()
        st.metric('Retrieval latency', f'{elapsed:.2f} s')
        for i,r in enumerate(results,1):
            with st.expander(f'Evidence {i}: {r.get("question") or r.get("source") or "Retrieved record"}'):
                st.text(str(r.get('answer','')))
                st.text(str(r.get('source','')))
                st.text(str(r.get('url','')))
        with st.spinner('Generating experimental summary...'):
            start = time.perf_counter()
            answer = CloudGenerator(key,model).generate(question,results)['answer']
        st.metric('Generation latency', f'{time.perf_counter()-start:.2f} s')
        if screen_output(answer):
            st.subheader('Unverified AI summary')
            st.text(answer)
            st.caption('Retrieved evidence is not independently verified. The summary may be inaccurate.')
        else:
            st.warning('Summary withheld by preliminary output screening.')
    except RuntimeError as exc:
        st.error(str(exc) if str(exc).startswith('Hosted inference returned HTTP ') else 'Runtime initialization or inference failed. Check server logs.')
    except Exception as exc:
        st.error(f'Application could not complete the request ({type(exc).__name__}). Check local configuration and server logs.')
