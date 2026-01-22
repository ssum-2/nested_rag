import numpy as np
from src.cms import CMS


class HybridCMS:
    """
    Production-ready Hybrid Reranker.
    Combines Native Vector Search (Dot Product) + CMS Contextual Scoring.
    Implements Pseudo-Relevance Feedback (PRF) for robust learning.
    """

    def __init__(self, input_dim=1536, learning_rate=0.01, hybrid_weight=0.4, top_k_prf=3):
        self.cms = CMS(input_dim=input_dim, learning_rate=learning_rate)
        self.hybrid_w = hybrid_weight
        self.top_k_prf = top_k_prf

    def _normalize(self, scores):
        if len(scores) == 0: return scores
        min_s, max_s = np.min(scores), np.max(scores)
        if max_s == min_s: return np.zeros_like(scores)
        return (scores - min_s) / (max_s - min_s)

    def rerank(self, query_vec, doc_vecs):
        """
        Input: Query Vector, Document Vectors
        Output: Final Hybrid Scores
        """
        # 1. Native Score (Cosine Similarity if normalized, else Dot Product)
        # Native is fast and good baseline.
        scores_native = np.dot(doc_vecs, query_vec)

        # 2. PRF (Pseudo-Relevance Feedback) Selection
        # Learn context only from the "Top-K" trusted documents (Clean Signal)
        top_k_indices = np.argsort(scores_native)[::-1][:self.top_k_prf]
        top_k_vectors = [doc_vecs[i] for i in top_k_indices]

        # 3. CMS Learning (Inner Loop)
        self.cms.clear()  # Always reset before new query
        self.cms.learn_context(top_k_vectors)

        # 4. CMS Scoring (Contextual Recall)
        # Score ALL documents based on the learned pattern
        scores_cms = self.cms.score_documents(query_vec, doc_vecs)

        # 5. Hybrid Combination
        norm_native = self._normalize(scores_native)
        norm_cms = self._normalize(scores_cms)

        final_scores = norm_native + (self.hybrid_w * norm_cms)

        return final_scores, np.argsort(final_scores)[::-1]