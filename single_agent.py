# Single Agent Router in LangGraph
# The Router Node inspects the ticket, classifies the intent into
# orders, products, support, or general,
# and flips the track switch so the train only goes to the right database.
import os
import operator
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import CSVLoader
from dotenv import load_dotenv

load_dotenv()

# 1. Setup Models
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
llm = ChatGoogleGenerativeAI(model="gemini-3.6-flash")

# 2. Load the Knowledge Base (one database per CSV)
KB = "kb"

def build_retriever(file_name):
    index_path = f"faiss_index/{file_name}"
    if os.path.exists(index_path):
        store = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
    else:
        docs = CSVLoader(f"{KB}/{file_name}", encoding="utf-8").load()
        store = FAISS.from_documents(docs, embeddings)
        store.save_local(index_path)
    return store.as_retriever(search_kwargs={"k": 3})

order_retriever = build_retriever("order.csv")
product_retriever = build_retriever("product.csv")
support_retriever = build_retriever("support_catalogue.csv")

# 3. Define Graph State (The Shared Clipboard)
class AgentState(TypedDict):
    question: str
    intents: list[str]
    context: Annotated[list[str], operator.add]  # merges context from parallel nodes
    answer: str

# 4. Define Nodes (The Workers)
INTENTS = ("orders", "products", "support", "general")

def router_agent(state: AgentState):
    prompt = f"""List ALL intents in the customer question, comma-separated, from:
        orders   - order status, tracking, a specific order id or customer's orders
        products - product details, features, prices
        support  - returns, refunds, warranty, shipping, account help, policies
        general  - anything else (greetings, small talk)

        Question: {state['question']}
        Answer with intent words only (e.g. orders, support):"""
    raw = llm.invoke(prompt).text.lower()
    intents = [i.strip() for i in raw.split(",") if i.strip() in INTENTS]
    intents = list(dict.fromkeys(intents)) or ["general"]  # dedupe, fallback
    print(f"Router: '{state['question']}' -> {intents}")
    return {"intents": intents}

def retrieve(retriever, question):
    return "\n".join(d.page_content for d in retriever.invoke(question))

def order_retriever_node(state: AgentState):
    print("Node 'orders': Searching order.csv")
    return {"context": [retrieve(order_retriever, state["question"])]}

def product_retriever_node(state: AgentState):
    print("Node 'products': Searching product.csv")
    return {"context": [retrieve(product_retriever, state["question"])]}

def support_retriever_node(state: AgentState):
    print("Node 'support': Searching support_catalogue.csv")
    return {"context": [retrieve(support_retriever, state["question"])]}

def general_node(state: AgentState):
    print("Node 'general': No database needed")
    return {"context": []}

def generate_node(state: AgentState):
    print("Node 'generate': Calling Gemini")
    prompt = f"""You are a helpful customer support agent.
        Answer every part of the question using only the context below.
        If the context is empty, reply politely and briefly.

        Context: {chr(10).join(state['context'])}
        Question: {state['question']}
        Answer:"""
    return {"answer": llm.invoke(prompt).text}

# 5. Route Decision (The Track Switch)
def route_decision(state: AgentState):
    return state["intents"]  # e.g. ["orders", "support"] -> both run in parallel

# 6. Build & Compile the Graph
workflow = StateGraph(AgentState)

workflow.add_node("router", router_agent)
workflow.add_node("orders", order_retriever_node)
workflow.add_node("products", product_retriever_node)
workflow.add_node("support", support_retriever_node)
workflow.add_node("general", general_node)
workflow.add_node("generate", generate_node)

workflow.set_entry_point("router")
workflow.add_conditional_edges(
    "router",
    route_decision,
    {
        "orders": "orders",
        "products": "products",
        "support": "support",
        "general": "general",
    },
)
for node in ["orders", "products", "support", "general"]:
    workflow.add_edge(node, "generate")
workflow.add_edge("generate", END)

app = workflow.compile()

# 7. Run the Graph
questions = [
    "What is the status of order 6001?",
    # "How much does the 4K Monitor cost?",
    # "How do I return a product?",
    # "Hi there!",
    # "Hi there, and What's the status of order 5003, and how do I return a product?",
]
for q in questions:
    result = app.invoke({"question": q})
    print(f"💡 Answer: {result['answer']}\n")
