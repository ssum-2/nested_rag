import time
import numpy as np
from langchain_openai import OpenAIEmbeddings
# from src.cms import CMS
from src.hybrid_cms import HybridCMS

embedder = OpenAIEmbeddings(model="text-embedding-3-small")

# Initialize Reranker with "Sweet Spot" params found in benchmark
reranker = HybridCMS(input_dim=1536, learning_rate=0.01, hybrid_weight=0.4, top_k_prf=3)


def cms_rerank_node(state):
    print("--- [Node] Hybrid CMS Re-ranking ---")
    start_time = time.time()

    question = state["question"]
    documents = state["documents"]

    if not documents:
        return {"documents": [], "rerank_time": 0}

    # 1. Embedding
    doc_texts = [doc.page_content for doc in documents]
    doc_vectors = embedder.embed_documents(doc_texts)
    q_vector = embedder.embed_query(question)

    # 2. Hybrid Reranking (Native + PRF + CMS)
    # This single line now handles all the complex logic we tested
    final_scores, ranked_indices = reranker.rerank(q_vector, doc_vectors)

    # 3. Sort Documents
    ranked_docs = [documents[i] for i in ranked_indices]

    # Slice top 3 documents (Prevent noise propagation to LLM)
    final_top_k = 3
    ranked_docs = ranked_docs[:final_top_k]

    elapsed = time.time() - start_time
    print(f"Top 1 Score: {final_scores[ranked_indices[0]]:.4f}")

    return {"documents": ranked_docs, "rerank_time": elapsed}