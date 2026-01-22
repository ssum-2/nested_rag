import sys
import os
from dotenv import load_dotenv

load_dotenv()

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)

from src.graph import build_graph


def run_rag_demo():
    print(f"\n### Nested-RAG LangGraph Pipeline Demo ###")
    print("=" * 60)

    # 1. Build Graph (App)
    # (Compiles the LangGraph workflow defined in graph.py into an executable app)
    print(">>  Compiling LangGraph Workflow...")
    app = build_graph()

    # 2. Question to test
    # Scenario: User asks about Apple's financial status (Context: Company, not Fruit)
    user_query = "Tell me about Apple's recent financial performance."
    print(f"\n❓ User Question: {user_query}")
    print("-" * 60)

    # 3. Run LangGraph (Streaming or Invoke)
    # invoke() sends input and waits for the final State.
    print(">> Running Pipeline (Retrieval -> CMS Re-ranking -> Generation)...")

    inputs = {"question": user_query}
    result = app.invoke(inputs)

    # 4. Analyze and print results
    print("\n>> Execution Complete!")
    print("-" * 60)

    # [State Check 1] Retrieved Documents (After CMS Re-ranking)
    final_docs = result.get("documents", [])
    print(f" [Final Context] Top {len(final_docs)} Documents used for generation:")
    for i, doc in enumerate(final_docs):
        # Truncate output if document content is too long
        preview = doc.page_content[:80].replace("\n", " ") + "..."
        print(f"   {i + 1}. {preview}")

    # [State Check 2] Performance Measurement (Using fields defined in state.py)
    search_time = result.get("search_time", 0)
    rerank_time = result.get("rerank_time", 0)
    print(f"\n️  [Performance]")
    print(f"   - Retrieval (BM25): {search_time:.4f}s")
    print(f"   - Re-ranking (CMS): {rerank_time:.4f}s  <-- Nested Learning Speed")

    # [State Check 3] Final Answer
    generation = result.get("generation", "No answer generated.")
    print(f"\n [LLM Answer]")
    print(f"{generation}")
    print("=" * 60)


if __name__ == "__main__":
    # Check API Key
    if not os.environ.get("OPENAI_API_KEY"):
        print("❌ Error: OPENAI_API_KEY not found in environment variables.")
        print("   Make sure you have a .env file or set the variable.")
    else:
        run_rag_demo()