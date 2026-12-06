# MediAssist AI

# Deplyment Link = https://mediassist-ai-123.streamlit.app/


Educational medical information retrieval research prototype using FAISS, NetworkX knowledge graphs and retrieval-augmented generation. Not a clinical tool.

## Architecture
- MiniLM-L6-v2: 16,359 QA embeddings, 384 dimensions.
- Knowledge graph: 50,385 nodes and 103,746 edges.
- Local app: Ollama Llama 3.2 3B, conversation rewriting and preliminary guardrails.
- Cloud app: fixed educational questions, three retrieval modes, Groq hosted inference and retrieved evidence inspection.

## Local evaluation
100 corpus-derived questions per retrieval mode, one labeled reference per question.

| Mode | Recall@1 | Recall@5 | MRR@5 | Mean retrieval seconds |
|---|---:|---:|---:|---:|
| FAISS + reranker | 1.00 | 1.00 | 1.00 | 0.577 |
| KG | 0.63 | 0.73 | 0.6775 | 0.682 |
| Hybrid | 0.89 | 1.00 | 0.9403 | 1.335 |

300 retrieval executions without execution errors. These exact corpus questions favor reference matching and do not establish clinical accuracy. Additional standalone safety benchmark: 21/30 correct, emergency recall 4/8. Generated answer correctness is not established. Cloud inference has not been benchmarked.

## Run
Use the existing local environment and trusted locally built assets. Set GROQ_API_KEY in an ignored .env file; optionally set GROQ_MODEL (default openai/gpt-oss-20b). Run `streamlit run app_cloud.py`. For local Ollama use `streamlit run app.py`.

Required assets: data/embeddings/embeddings.npy, data/embeddings/metadata.pkl, knowledge_graph/medical_graph.pkl. Only load trusted pickle files. Verify source redistribution permissions before publishing assets. Never commit credentials. Cloud installation and memory compatibility require testing.
