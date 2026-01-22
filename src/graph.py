import os
import sys
from dotenv import load_dotenv
from langgraph.graph import END, StateGraph
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from .state import GraphState
from .retrieval_node import retrieval_node
from .cms_node import cms_rerank_node

load_dotenv()

# --- Generation Node ---
llm = ChatOpenAI(model="gpt-4o", temperature=0)


def generate_node(state):
    print("--- [Node] Generation (GPT-4o) ---")
    question = state["question"]
    documents = state["documents"]

    # Construct context
    context = "\n\n".join([f"[{i + 1}] {d.page_content}" for i, d in enumerate(documents)])

    prompt = ChatPromptTemplate.from_template(
        """You are a helpful assistant. Use the following context to answer the user's question.
            If the answer is not in the context, say you don't know.

            Context:
            {context}

            Question: {question}
            Answer:"""
    )

    chain = prompt | llm
    response = chain.invoke({"context": context, "question": question})

    return {"generation": response.content}


# --- Graph Construction ---
def build_graph():
    workflow = StateGraph(GraphState)

    # 1. Add Nodes
    workflow.add_node("retrieve", retrieval_node)  # Retrieval (BM25)
    workflow.add_node("cms_rerank", cms_rerank_node)  # Re-ranking (Hybrid CMS)
    workflow.add_node("generate", generate_node)  # Answer Generation

    # 2. Add Edges (Linear Pipeline)
    # Retrieval -> Re-ranking -> Generation -> End
    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "cms_rerank")
    workflow.add_edge("cms_rerank", "generate")
    workflow.add_edge("generate", END)

    return workflow.compile()


app = build_graph()