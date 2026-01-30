# Nested RAG: Hybrid CMS for Real-Time Re-ranking

This repository implements **Hybrid CMS (Continuum Memory System)**, a CPU-optimized re-ranking architecture designed for **Real-time RAG** applications.

It combines the speed of **Native Vector Search** with the context-awareness of **Matrix Learning**, achieving a "Sweet Spot" between latency and accuracy that neither heavy Cross-Encoders nor expensive APIs can match.

---

## 1. Benchmark Results (The "Sweet Spot")

We benchmarked Hybrid CMS against industry standards (Cohere, BGE) on the **HotpotQA (Long Context)** dataset.

**Summary:**
* **Efficiency**: Hybrid CMS is **49x faster than Cohere** and **247x faster than BGE**.
* **Effectiveness**: It boosts Native Search accuracy by **+5.11%** with negligible latency overhead (~12ms).
* **Positioning**: The *only* viable solution for **Strict Real-time (< 20ms)** constraints.

| Model | Type | Latency | Speedup | MRR (Accuracy) | Gain vs Native |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Hybrid CMS** | **CPU / On-Prem** | **12.5 ms** | **247.6x** | **0.5020** | **+5.11%** |
| Native Search | Vector (Dot Product) | 0.8 ms | 3957.8x | 0.4776 | Baseline |
| Cohere Rerank | Cloud API | 617.6 ms | 5.0x | 0.6509 | +36.28% |
| BGE-Large | Cross-Encoder | 3,090 ms | 1.0x | 0.6281 | +31.53% |

> **[Automated Executive Summary]**
> * The Hybrid model demonstrated a response speed (**12.5ms**) that is **49.4x faster** than the commercial Cohere Rerank API (617.6ms).
> * It achieved a performance improvement of **5.11% in MRR** compared to standard Native Vector Search without relying on external APIs or heavy Cross-Encoders.


** 26.01.30 ) Added results evaluated with real data **
* We performed evaluations on a synthetically generated dataset using LLM.
* Evaluation Method:
  1. Randomly extract documents from the qdrant collection.
  2. Instruct LLM to generate data that is as similar to the actual query as possible, excluding key keywords from the extracted documents.
  3. Perform evaluation on the generated dataset.
  4. Measure accuracy by marking the correct document in the top_k list of documents after reranking.

|Model      | Accuracy   | Latency|
| :--- | :--- | :--- |
|nativeRAG  | 38.00%     | 441.0 ms|
|hybrid     | 45.00%     | 437.4 ms|
|bge        | 49.00%     | 605.9 ms|
|cohere     | 47.00%     | 969.4 ms|



---

## 2. Demo Execution (Proof of Concept)

We tested the pipeline with an ambiguous query: *"Tell me about Apple's recent financial performance."*
(Context contains mixed documents about **"Apple (Company)"** and **"Apple (Fruit)"**).

**Execution Log:**
```text
❓ User Question: Tell me about Apple's recent financial performance.
------------------------------------------------------------
>> Running Pipeline (Retrieval -> CMS Re-ranking -> Generation)...
--- [Node] Retrieval (BM25) ---
--- [Node] Hybrid CMS Re-ranking ---
Top 1 Score: 1.4000  <-- (Perfect Context Match)
--- [Node] Generation (GPT-4o) ---

>> Execution Complete!
------------------------------------------------------------
 [Final Context] Top 3 Documents used for generation:
   1. Apple reported strong Q4 earnings despite market volatility....
   2. Microsoft and Apple are major competitors in OS market....
   3. Tech giant Apple faces new EU regulations....

```

**Result Analysis:**

* **Context Filtering**: Successfully filtered out noise (fruit-related docs) and prioritized company-related docs.
* **Top 1 Score (1.4000)**: Indicates the document had high vector similarity (Native) AND perfect context alignment (CMS).
* **LLM Answer**: "Apple reported strong Q4 earnings..." (Accurate generation based on filtered context).

---

## 3. Architecture: Hybrid CMS

Unlike standard re-rankers that process document pairs (expensive), Hybrid CMS uses a **One-Shot Matrix Learning** approach.

1. **Retrieval**: Fetch Top-K documents from Vector DB.
2. **PRF (Pseudo-Relevance Feedback)**: Assume the top-3 documents are "True Context" and perform rapid **Test-Time Training (TTT)** to update the CMS memory matrix.
3. **Hybrid Scoring**:


* Combines the robustness of vector search with the contextual sharpening of CMS.



---

## 4. Directory Structure

Refactored for production-ready modularity.

```plaintext
nested_rag/
├── src/                  # [Core Logic]
│   ├── hybrid_cms.py     # Hybrid Reranker (Native + CMS)
│   ├── cms.py            # CMS Math Engine (Pure Matrix Ops)
│   ├── graph.py          # LangGraph Pipeline Definition
│   ├── cms_node.py       # Re-ranking Node
│   ├── retrieval_node.py # Retrieval Node
│   └── state.py          # Graph State Definition
│
├── benchmarks/           # [Evaluation]
│   └── benchmark_report.py # Performance Test & Chart Generation
│
├── examples/             # [Demos]
│   └── demo_rag.py       # E2E Pipeline Demo Script
│
├── .env                  # Environment Variables (API Keys)
├── requirements.txt
└── README.md

```

---

## 5. Usage

### 1. Installation

```bash
# Clone repository
git clone [https://github.com/ssum-2/nested-rag.git](https://github.com/ssum-2/nested-rag.git)
cd nested-rag

# Install dependencies
pip install -r requirements.txt

```

### 2. Environment Setup

Create a `.env` file and add your OpenAI API Key.

```bash
OPENAI_API_KEY=sk-proj-...
# Optional: AZURE_COHERE_API_KEY=... (For benchmarking)

```

### 3. Run Demo

Test the full RAG pipeline (Retrieval -> Hybrid Rerank -> Generation).

```bash
python examples/demo_rag.py

```

### 4. Run Benchmark

Reproduce the benchmark results and generate the Pareto chart.

```bash
python benchmarks/benchmark_report.py

```