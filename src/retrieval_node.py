import time
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever

# Sample data for demonstration (includes homonyms)
SAMPLE_DOCS = [
    "Apple released the new iPhone 15 with titanium frame.",
    "Apple pie recipe: you need 5 red apples and sugar.",
    "Apple reported strong Q4 earnings despite market volatility.",
    "To plant an apple tree, choose a sunny location.",
    "Tech giant Apple faces new EU regulations.",
    "Fresh apples are rich in fiber and vitamin C.",
    "Microsoft and Apple are major competitors in OS market.",
    "Granny Smith apples are best for baking pies."
]


def retrieval_node(state):
    """
    LangGraph Node: Primary Retrieval (BM25 Simulation)
    """
    print("--- [Node] Retrieval (BM25) ---")
    start_time = time.time()
    question = state["question"]

    # Primary retrieval with BM25 (Wide retrieval, e.g., Top 6)
    retriever = BM25Retriever.from_texts(SAMPLE_DOCS)
    retriever.k = 6
    retrieved_docs = retriever.invoke(question)

    elapsed = time.time() - start_time
    return {"documents": retrieved_docs, "search_time": elapsed}