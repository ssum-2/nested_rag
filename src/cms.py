import torch
import numpy as np


class CMS:
    """
    Nested Learning: Continuum Memory System (CMS) for CPU.
    Performs 'Test-Time Training' to learn context and re-rank documents.
    """

    def __init__(self, input_dim=1536, learning_rate=0.1, decay_rate=0.9):
        self.device = torch.device('cpu')
        self.input_dim = input_dim
        self.lr = learning_rate
        self.decay = decay_rate
        # Initialize memory state (The "Brain")
        self.memory = torch.zeros((input_dim, input_dim), device=self.device)

    def learn_context(self, vectors: list[list[float]]):
        """
        Inner Loop: Update memory matrix with retrieved document context.
        Formula: M_new = (Decay * M_old) + (LR * (X^T @ X))
        """
        if not vectors:
            return

        with torch.no_grad():
            # Convert list to tensor
            if isinstance(vectors, list):
                x = torch.tensor(vectors, dtype=torch.float32, device=self.device)
            else:
                x = vectors

            # Hebbian Learning Update
            # X^T @ X captures the correlation matrix of the input context
            update_signal = torch.matmul(x.T, x)

            # Normalize by batch size to prevent exploding values
            update_signal = update_signal / (x.shape[0] + 1e-6)

            # Update State (Inner Loop Optimization)
            self.memory = (self.decay * self.memory) + (self.lr * update_signal)

    def score_documents(self, query_vector: list[float], doc_vectors: list[list[float]]) -> np.ndarray:
        """
        Recall & Re-rank based on the learned context.
        """
        with torch.no_grad():
            q = torch.tensor(query_vector, dtype=torch.float32, device=self.device).unsqueeze(0)
            docs = torch.tensor(doc_vectors, dtype=torch.float32, device=self.device)

            # 1. Recall: Extract context-aware features activated by query
            # y = q @ M
            recalled_features = torch.matmul(q, self.memory)

            # 2. Score: Similarity between recalled features and original docs
            # score = docs @ recalled_features^T
            # This measures: "How well does this doc fit the context activated by the query?"
            scores = torch.matmul(docs, recalled_features.T).squeeze()

            return scores.numpy()

    def clear(self):
        """
        Reset memory for the next query session.
        This prevents context pollution between different user queries.
        """
        self.memory = torch.zeros((self.input_dim, self.input_dim), device=self.device)