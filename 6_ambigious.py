from typing import List, TypedDict
from pydantic import BaseModel, Field
import re

from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_tavily import TavilySearch

from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv

load_dotenv()


# --------------------------------------------------
# 1. INITIALIZATION
# --------------------------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = FAISS.load_local(
    "vector_store",
    embeddings,
    allow_dangerous_deserialization=True
)

retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

tavily = TavilySearch(
    max_results=5,
    topic="general",
    search_depth="basic"
)

UPPER_TH = 0.7
LOWER_TH = 0.3


# --------------------------------------------------
# 2. LANGGRAPH STATE
# --------------------------------------------------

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


# --------------------------------------------------
# 3. RETRIEVAL NODE
# --------------------------------------------------

def retrieve_node(state: State) -> State:

    docs = retriever.invoke(state["question"])

    return {
        "docs": docs
    }


# --------------------------------------------------
# 4. DOCUMENT EVALUATION
# --------------------------------------------------

class DocEvalScore(BaseModel):

    score: float = Field(ge=0.0, le=1.0)
    reason: str


doc_eval_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict retrieval evaluator for RAG.\n"
            "You will be given ONE retrieved chunk and a question.\n"
            "Return a relevance score between 0.0 and 1.0.\n"
            "- 1.0: chunk alone is sufficient to answer fully or mostly.\n"
            "- 0.0: chunk is irrelevant.\n"
            "Be conservative with high scores.\n"
            "Also return a short reason."
        ),
        (
            "human",
            "Question: {question}\n\nChunk:\n{chunk}"
        )
    ]
)

doc_eval_chain = (
    doc_eval_prompt
    | llm.with_structured_output(DocEvalScore)
)


def eval_each_doc_node(state: State) -> State:

    q = state["question"]

    scores = []
    good_docs = []

    for doc in state["docs"]:

        result = doc_eval_chain.invoke(
            {
                "question": q,
                "chunk": doc.page_content
            }
        )

        scores.append(result.score)

        if result.score > LOWER_TH:
            good_docs.append(doc)

    # CORRECT: At least one document has a high score
    if any(score > UPPER_TH for score in scores):

        return {
            "good_docs": good_docs,
            "verdict": "CORRECT",
            "reason": f"At least one retrieved chunk scored > {UPPER_TH}."
        }

    # INCORRECT: No relevant documents
    if not scores or all(score < LOWER_TH for score in scores):

        return {
            "good_docs": [],
            "verdict": "INCORRECT",
            "reason": f"All retrieved chunks scored < {LOWER_TH}."
        }

    # AMBIGUOUS: Mixed relevance signals
    return {
        "good_docs": good_docs,
        "verdict": "AMBIGUOUS",
        "reason": "No chunk scored above the upper threshold, but some chunks have partial relevance."
    }


# --------------------------------------------------
# 5. SENTENCE DECOMPOSITION
# --------------------------------------------------

def decompose_to_sentences(text: str) -> List[str]:

    text = re.sub(r"\s+", " ", text).strip()

    sentences = re.split(r"(?<=[.!?])\s+", text)

    return [
        sentence.strip()
        for sentence in sentences
        if len(sentence.strip()) > 20
    ]


# --------------------------------------------------
# 6. SENTENCE-LEVEL FILTERING
# --------------------------------------------------

class KeepOrDrop(BaseModel):

    keep: bool


filter_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict relevance filter.\n"
            "Return keep=true only if the sentence directly helps answer "
            "the question.\n"
            "Use ONLY the information present in the sentence."
        ),
        (
            "human",
            "Question: {question}\n\nSentence:\n{sentence}"
        )
    ]
)

filter_chain = (
    filter_prompt
    | llm.with_structured_output(KeepOrDrop)
)


# --------------------------------------------------
# 7. QUERY REWRITING
# --------------------------------------------------

class WebQuery(BaseModel):

    query: str


rewrite_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an expert web search query optimizer.\n"
            "Rewrite the user's question into an effective web search query.\n"
            "Rules:\n"
            "- Keep it short (6-14 words).\n"
            "- Preserve the original search intent.\n"
            "- If the question implies recency, include an appropriate "
            "time constraint such as last 7 days or last 30 days.\n"
            "- Do NOT answer the question.\n"
            "Return only the rewritten search query."
        ),
        (
            "human",
            "Question: {question}"
        )
    ]
)

rewrite_chain = (
    rewrite_prompt
    | llm.with_structured_output(WebQuery)
)


def rewrite_query_node(state: State) -> State:

    result = rewrite_chain.invoke(
        {
            "question": state["question"]
        }
    )

    return {
        "web_query": result.query
    }


# --------------------------------------------------
# 8. WEB SEARCH NODE
# --------------------------------------------------

def web_search_node(state: State) -> State:

    query = state.get("web_query") or state["question"]

    results = tavily.invoke(
        {
            "query": query
        }
    )

    web_docs = []

    for result in results.get("results", []):

        title = result.get("title", "")
        url = result.get("url", "")
        content = result.get("content", "")

        text = (
            f"TITLE: {title}\n"
            f"CONTENT:\n{content}"
        )

        web_docs.append(
            Document(
                page_content=text,
                metadata={
                    "title": title,
                    "url": url
                }
            )
        )

    return {
        "web_docs": web_docs
    }


# --------------------------------------------------
# 9. KNOWLEDGE REFINEMENT
#
# CORRECT    -> Internal knowledge
# INCORRECT  -> Web knowledge
# AMBIGUOUS  -> Internal + Web knowledge
# --------------------------------------------------

def refine(state: State) -> State:

    q = state["question"]

    verdict = state["verdict"]

    if verdict == "CORRECT":

        docs_to_use = state["good_docs"]

    elif verdict == "INCORRECT":

        docs_to_use = state["web_docs"]

    else:

        docs_to_use = state["good_docs"] + state["web_docs"]

    # Combine documents
    context = "\n\n".join(
        doc.page_content for doc in docs_to_use
    ).strip()

    # Decompose into sentences
    strips = decompose_to_sentences(context)

    # Filter relevant sentences
    kept = []

    for sentence in strips:

        result = filter_chain.invoke(
            {
                "question": q,
                "sentence": sentence
            }
        )

        if result.keep:
            kept.append(sentence)

    refined_context = "\n".join(kept).strip()

    # Preserve web source URLs
    web_sources = []

    for doc in docs_to_use:

        url = doc.metadata.get("url", "")
        title = doc.metadata.get("title", "")

        if url:
            web_sources.append(f"- {title}: {url}")

    if web_sources:

        refined_context += (
            "\n\nSOURCES:\n"
            + "\n".join(web_sources)
        )

    return {
        "strips": strips,
        "kept_strips": kept,
        "refined_context": refined_context
    }


# --------------------------------------------------
# 10. ANSWER GENERATION
# --------------------------------------------------

answer_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful ML and AI tutor.\n"
            "Answer using ONLY the provided context.\n"
            "Do not introduce unsupported information.\n"
            "If the context is empty or insufficient, say: 'I don't know.'\n"
            "Include relevant source URLs when available."
        ),
        (
            "human",
            "Question: {question}\n\n"
            "Context:\n{context}"
        )
    ]
)


def generate(state: State) -> State:

    response = (answer_prompt | llm).invoke(
        {
            "question": state["question"],
            "context": state["refined_context"]
        }
    )

    return {
        "answer": response.content
    }


# --------------------------------------------------
# 11. CONDITIONAL ROUTING
#
# CORRECT    -> Refine
# INCORRECT  -> Rewrite -> Web Search
# AMBIGUOUS  -> Rewrite -> Web Search
# --------------------------------------------------

def route_after_eval(state: State) -> str:

    if state["verdict"] == "CORRECT":

        return "refine"

    else:

        return "rewrite_query"


# --------------------------------------------------
# 12. BUILD LANGGRAPH
# --------------------------------------------------

g = StateGraph(State)

# Add nodes
g.add_node("retrieve", retrieve_node)
g.add_node("eval_each_doc", eval_each_doc_node)

g.add_node("rewrite_query", rewrite_query_node)
g.add_node("web_search", web_search_node)

g.add_node("refine", refine)
g.add_node("generate", generate)


# Initial flow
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


# Web search branch
g.add_edge("rewrite_query", "web_search")

g.add_edge("web_search", "refine")


# Refinement -> Generation
g.add_edge("refine", "generate")

g.add_edge("generate", END)


# Compile
app = g.compile()


# --------------------------------------------------
# 13. RUN WORKFLOW
# --------------------------------------------------

res = app.invoke(
    {
        "question": "Batch normalization vs layer normalization"
    }
)


print("VERDICT:", res["verdict"])

print("\nREASON:", res["reason"])

print("\nREWRITTEN WEB QUERY:")
print(res.get("web_query", "Not required"))

print("\nREFINED CONTEXT:")
print(res.get("refined_context", ""))

print("\nFINAL ANSWER:")
print(res["answer"])