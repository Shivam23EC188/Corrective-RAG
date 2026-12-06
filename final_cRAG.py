from typing import List, TypedDict
from pydantic import BaseModel, Field
import re

from dotenv import load_dotenv

# LangChain imports
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

# LangGraph imports
from langgraph.graph import StateGraph, START, END

# Tavily
from langchain_tavily import TavilySearch


# ==========================================
# 1. INITIALIZATION
# ==========================================

load_dotenv()

# Hugging Face Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load existing FAISS vector store
vector_store = FAISS.load_local(
    "vector_store",
    embeddings,
    allow_dangerous_deserialization=True
)

# Retriever
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)

# Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

# Tavily Search
tavily = TavilySearch(
    max_results=5,
    topic="general",
    search_depth="basic"
)


# ==========================================
# 2. THRESHOLDS
# ==========================================

UPPER_TH = 0.7
LOWER_TH = 0.3


# ==========================================
# 3. STATE
# ==========================================

class State(TypedDict, total=False):

    question: str

    docs: List[Document]
    good_docs: List[Document]

    verdict: str
    reason: str

    strips: List[str]
    kept_strips: List[str]
    refined_context: str

    web_query: str
    web_docs: List[Document]

    answer: str


# ==========================================
# 4. RETRIEVAL NODE
# ==========================================

def retrieve_node(state: State) -> State:

    q = state["question"]

    retrieved_docs = retriever.invoke(q)

    return {
        "docs": retrieved_docs
    }


# ==========================================
# 5. DOCUMENT EVALUATION
# ==========================================

class DocEvalScore(BaseModel):

    score: float = Field(ge=0.0, le=1.0)
    reason: str


doc_eval_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict retrieval evaluator for RAG.\n"
            "You will be given ONE retrieved chunk and a question.\n"
            "Return a relevance score in [0.0, 1.0].\n"
            "- 1.0: chunk alone is sufficient to answer fully/mostly\n"
            "- 0.0: chunk is irrelevant\n"
            "Be conservative with high scores.\n"
            "Also return a short reason."
        ),
        (
            "human",
            "Question: {question}\n\nChunk:\n{chunk}"
        ),
    ]
)


doc_eval_chain = (
    doc_eval_prompt
    | llm.with_structured_output(DocEvalScore)
)


def eval_each_doc_node(state: State) -> State:

    q = state["question"]

    scores: List[float] = []
    good: List[Document] = []

    for d in state["docs"]:

        out = doc_eval_chain.invoke(
            {
                "question": q,
                "chunk": d.page_content
            }
        )

        scores.append(out.score)

        # Keep weakly relevant documents
        if out.score > LOWER_TH:
            good.append(d)

    # CORRECT: At least one document scores above UPPER_TH
    if any(s > UPPER_TH for s in scores):

        return {
            "good_docs": good,
            "verdict": "CORRECT",
            "reason": f"At least one retrieved chunk scored > {UPPER_TH}."
        }

    # INCORRECT: No documents or all documents score below LOWER_TH
    if not scores or all(s < LOWER_TH for s in scores):

        return {
            "good_docs": [],
            "verdict": "INCORRECT",
            "reason": f"No documents found or all retrieved chunks scored < {LOWER_TH}."
        }

    # AMBIGUOUS: Mixed or moderate relevance
    return {
        "good_docs": good,
        "verdict": "AMBIGUOUS",
        "reason": f"No chunk scored > {UPPER_TH}, but not all were < {LOWER_TH}."
    }


# ==========================================
# 6. SENTENCE DECOMPOSITION
# ==========================================

def decompose_to_sentences(text: str) -> List[str]:

    text = re.sub(r"\s+", " ", text).strip()

    sentences = re.split(
        r"(?<=[.!?])\s+",
        text
    )

    return [
        s.strip()
        for s in sentences
        if len(s.strip()) > 20
    ]


# ==========================================
# 7. SENTENCE-LEVEL FILTERING
# ==========================================

class KeepOrDrop(BaseModel):

    keep: bool


filter_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict relevance filter.\n"
            "Return keep=true only if the sentence directly helps answer the question.\n"
            "Use ONLY the sentence."
        ),
        (
            "human",
            "Question: {question}\n\nSentence:\n{sentence}"
        ),
    ]
)


filter_chain = (
    filter_prompt
    | llm.with_structured_output(KeepOrDrop)
)


# ==========================================
# 8. KNOWLEDGE REFINEMENT
# ==========================================

def refine(state: State) -> State:

    q = state["question"]

    # Select documents based on verdict
    if state.get("verdict") == "CORRECT":

        docs_to_use = state["good_docs"]

    elif state.get("verdict") == "INCORRECT":

        docs_to_use = state["web_docs"]

    else:

        docs_to_use = (
            state["good_docs"] + state["web_docs"]
        )

    # Combine documents
    context = "\n\n".join(
        d.page_content for d in docs_to_use
    ).strip()

    # Decompose into sentences
    strips = decompose_to_sentences(context)

    kept: List[str] = []

    # Filter individual sentences
    for s in strips:

        result = filter_chain.invoke(
            {
                "question": q,
                "sentence": s
            }
        )

        if result.keep:
            kept.append(s)

    # Build refined context
    refined_context = "\n".join(kept).strip()

    # Preserve source URLs separately
    source_urls = []

    for d in docs_to_use:

        url = d.metadata.get("url")

        if url and url not in source_urls:
            source_urls.append(url)

    if source_urls:

        refined_context += (
            "\n\nSources:\n"
            + "\n".join(source_urls)
        )

    return {
        "strips": strips,
        "kept_strips": kept,
        "refined_context": refined_context
    }


# ==========================================
# 9. QUERY REWRITING
# ==========================================

class WebQuery(BaseModel):

    query: str


rewrite_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the user question into a web search query composed of keywords.\n"
            "Rules:\n"
            "- Keep it short (6–14 words).\n"
            "- If the question implies recency (e.g., recent/latest/last week/last month), "
            "add a constraint like (last 30 days).\n"
            "- Do NOT answer the question.\n"
            "- Return structured output containing a single key: query."
        ),
        (
            "human",
            "Question: {question}"
        ),
    ]
)


rewrite_chain = (
    rewrite_prompt
    | llm.with_structured_output(WebQuery)
)


def rewrite_query_node(state: State) -> State:

    out = rewrite_chain.invoke(
        {
            "question": state["question"]
        }
    )

    return {
        "web_query": out.query
    }


# ==========================================
# 10. WEB SEARCH NODE
# ==========================================

def web_search_node(state: State) -> State:

    q = state.get("web_query") or state["question"]

    results = tavily.invoke(
        {
            "query": q
        }
    )

    web_docs: List[Document] = []

    for r in results.get("results", []):

        title = r.get("title", "")
        url = r.get("url", "")
        content = r.get("content", "")

        text = (
            f"TITLE: {title}\n"
            f"URL: {url}\n"
            f"CONTENT:\n{content}"
        )

        web_docs.append(
            Document(
                page_content=text,
                metadata={
                    "url": url,
                    "title": title
                }
            )
        )

    return {
        "web_docs": web_docs
    }


# ==========================================
# 11. GENERATION
# ==========================================

answer_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful ML tutor.\n"
            "Answer ONLY using the provided context.\n"
            "If the context is empty or insufficient, say: 'I don't know.'"
        ),
        (
            "human",
            "Question: {question}\n\nContext:\n{context}"
        ),
    ]
)


def generate(state: State) -> State:

    out = (
        answer_prompt | llm
    ).invoke(
        {
            "question": state["question"],
            "context": state["refined_context"]
        }
    )

    return {
        "answer": out.content
    }


# ==========================================
# 12. CONDITIONAL ROUTING
# ==========================================

def route_after_eval(state: State) -> str:

    if state["verdict"] == "CORRECT":

        return "refine"

    else:

        return "rewrite_query"


# ==========================================
# 13. BUILD LANGGRAPH
# ==========================================

g = StateGraph(State)

# Nodes
g.add_node("retrieve", retrieve_node)
g.add_node("eval_each_doc", eval_each_doc_node)

g.add_node("rewrite_query", rewrite_query_node)
g.add_node("web_search", web_search_node)

g.add_node("refine", refine)
g.add_node("generate", generate)


# Edges
g.add_edge(START, "retrieve")

g.add_edge("retrieve", "eval_each_doc")


# Conditional routing
g.add_conditional_edges(
    "eval_each_doc",
    route_after_eval,
    {
        "refine": "refine",
        "rewrite_query": "rewrite_query"
    }
)


# Web search path
g.add_edge("rewrite_query", "web_search")

g.add_edge("web_search", "refine")


# Final generation
g.add_edge("refine", "generate")

g.add_edge("generate", END)


# Compile graph
app = g.compile()


# ==========================================
# 14. RUN THE APPLICATION
# ==========================================

res = app.invoke(
    {
        "question": "Batch normalization vs layer normalization"
    }
)


print("\nVERDICT:")
print(res["verdict"])

print("\nREASON:")
print(res["reason"])

print("\nREWRITTEN WEB QUERY:")
print(res.get("web_query", "Not required"))

print("\nREFINED CONTEXT:")
print(res["refined_context"])

print("\nFINAL ANSWER:")
print(res["answer"])