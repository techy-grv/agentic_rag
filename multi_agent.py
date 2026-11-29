# 5-Agent Collaborative RAG in LangGraph
# Five specialists pass one shared clipboard (MultiAgentState) down a line:
#   orchestrator -> researcher -> analyst -> critic -> synthesizer -> END
# Each agent reads what the previous one wrote and adds its own part.
import os
from typing import TypedDict, Literal
from pydantic import BaseModel
from langgraph.graph import StateGraph, END
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import CSVLoader
from dotenv import load_dotenv

load_dotenv()

# 1. Setup Models
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
llm = ChatGoogleGenerativeAI(model="gemini-3.6-flash")

# 2. Load the Knowledge Bases (one FAISS index per domain)
KB = "kb"

# Used only if a CSV file is missing, so the demo still runs
FALLBACK_DATA = {
    "order.csv": [
        "order_id: 5001\nuser_name: John Doe\nproduct_name: Wireless Mouse\nstatus: Delivered",
    ],
    "product.csv": [
        "product_id: 101\nproduct_name: Wireless Mouse\ndescription: Ergonomic wireless mouse\nprice: 19.99",
    ],
    "support_catalogue.csv": [
        "question: How do I return a product?\nanswer: You can return a product within 30 days using the returns portal.",
        "question: Can I return used products?\nanswer: No, only unused products in original condition are eligible for return.",
    ],
}

def build_retriever(file_name):
    index_path = f"faiss_index/{file_name}"
    csv_path = f"{KB}/{file_name}"
    if os.path.exists(index_path):
        store = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
    else:
        if os.path.exists(csv_path):
            docs = CSVLoader(csv_path, encoding="utf-8").load()
        else:
            print(f" {csv_path} not found, using fallback data")
            docs = [Document(page_content=text) for text in FALLBACK_DATA[file_name]]
        store = FAISS.from_documents(docs, embeddings)
        store.save_local(index_path)
    return store.as_retriever(search_kwargs={"k": 3})

RETRIEVERS = {
    "orders": build_retriever("order.csv"),
    "products": build_retriever("product.csv"),
    "support": build_retriever("support_catalogue.csv"),
}

# 3. Define Graph State (The Shared Clipboard)
class MultiAgentState(TypedDict):
    question: str
    domains: list[str]   # written by orchestrator
    context: str         # written by researcher
    findings: str        # written by analyst
    critique: dict       # written by critic
    answer: str          # written by synthesizer

# 4. Define the 5 Agents (The Specialists)

# Agent 1: decides WHICH knowledge bases are needed
def orchestrator(state: MultiAgentState):
    print("\n [1/5] ORCHESTRATOR: Planning which domains to search")
    prompt = f"""List ALL knowledge domains needed to answer the question, comma-separated, from:
        orders   - order status, tracking, a specific order id or customer's orders
        products - product details, features, prices
        support  - returns, refunds, warranty, shipping, account help, policies

        Question: {state['question']}
        Answer with domain words only (e.g. products, support):"""
    raw = llm.invoke(prompt).text.lower()
    domains = [d.strip() for d in raw.split(",") if d.strip() in RETRIEVERS]
    domains = list(dict.fromkeys(domains)) or ["support"]  # dedupe, fallback
    print(f"   -> domains: {domains}")
    return {"domains": domains}

# Agent 2: searches each selected index and labels the chunks
def researcher(state: MultiAgentState):
    print("\n [2/5] RESEARCHER: Querying each selected index")
    chunks = []
    for domain in state["domains"]:
        docs = RETRIEVERS[domain].invoke(state["question"])
        print(f"   -> {domain}: {len(docs)} chunks")
        for d in docs:
            chunks.append(f"[{domain}] {d.page_content}")
    context = "\n\n".join(chunks)
    return {"context": context}

# Agent 3: turns raw chunks into short factual bullets
def analyst(state: MultiAgentState):
    print("\n [3/5] ANALYST: Extracting facts from the context")
    prompt = f"""Extract concise, factual bullet points from the context that help answer the question.
        Use ONLY facts in the context. Do not invent anything. Ignore irrelevant chunks.
        Keep the [domain] label at the start of each bullet.

        Context:
        {state['context']}

        Question: {state['question']}
        Findings (bullet points):"""
    findings = llm.invoke(prompt).text.strip()
    print(f"   -> findings:\n{findings}")
    return {"findings": findings}

# Agent 4: checks whether the findings are enough to answer
class Critique(BaseModel):
    verdict: Literal["sufficient", "insufficient"]
    reason: str

def critic(state: MultiAgentState):
    print("\n [4/5] CRITIC: Reviewing the findings")
    prompt = f"""Do the findings fully and accurately answer EVERY part of the question?
        Reply 'sufficient' or 'insufficient' with a one-sentence reason.

        Question: {state['question']}
        Findings:
        {state['findings']}"""
    review = llm.with_structured_output(Critique).invoke(prompt)
    print(f"   -> verdict: {review.verdict} | reason: {review.reason}")
    return {"critique": review.model_dump()}

# Agent 5: writes the final answer using only findings + critique
def synthesizer(state: MultiAgentState):
    print("\n [5/5] SYNTHESIZER: Writing the final answer")
    prompt = f"""You are a helpful customer support agent.
        Answer the question using ONLY the findings below.
        If the critic says the findings are insufficient, clearly say what information is missing.

        Question: {state['question']}
        Findings:
        {state['findings']}
        Critic review: {state['critique']['verdict']} - {state['critique']['reason']}
        Answer:"""
    return {"answer": llm.invoke(prompt).text.strip()}

# 5. Build & Compile the Graph (a straight assembly line)
workflow = StateGraph(MultiAgentState)

workflow.add_node("orchestrator", orchestrator)
workflow.add_node("researcher", researcher)
workflow.add_node("analyst", analyst)
workflow.add_node("critic", critic)
workflow.add_node("synthesizer", synthesizer)

workflow.set_entry_point("orchestrator")
workflow.add_edge("orchestrator", "researcher")
workflow.add_edge("researcher", "analyst")
workflow.add_edge("analyst", "critic")
workflow.add_edge("critic", "synthesizer")
workflow.add_edge("synthesizer", END)

app = workflow.compile()

# 6. Run the Graph
questions = [
    "What is the price of the Wireless Mouse, and what is your return policy if I do not like it?",
    # "What's the status of order 5003, and does it come with a warranty?",
]
for q in questions:
    print(f"\n❓ Question: {q}")
    result = app.invoke({"question": q})
    print(f"\n💡 Final Answer: {result['answer']}\n")
