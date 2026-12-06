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

class State(TypedDict):

    question: str
    docs: List[Document]

    good_docs: List[Document]
    verdict: str
    reason: str

    strips: List[str]
    kept_strips: List[str]
    refined_context: str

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
            "1.0 means the chunk is sufficient to answer the question.\n"
            "0.0 means the chunk is irrelevant.\n"
            "Be conservative with high scores.\n"
            "Also provide a short reason."
        ),
        ("human", "Question: {question}\n\nChunk:\n{chunk}")
    ]
)

doc_eval_chain = doc_eval_prompt | llm.with_structured_output(DocEvalScore)


def eval_each_doc_node(state: State) -> State:

    scores = []
    good_docs = []

    for doc in state["docs"]:

        result = doc_eval_chain.invoke(
            {
                "question": state["question"],
                "chunk": doc.page_content
            }
        )

        scores.append(result.score)

        if result.score > LOWER_TH:
            good_docs.append(doc)

    if any(score > UPPER_TH for score in scores):

        return {
            "good_docs": good_docs,
            "verdict": "CORRECT",
            "reason": "At least one retrieved chunk is highly relevant."
        }

    if not scores or all(score < LOWER_TH for score in scores):

        return {
            "good_docs": [],
            "verdict": "INCORRECT",
            "reason": "All retrieved chunks are irrelevant or insufficient."
        }

    return {
        "good_docs": good_docs,
        "verdict": "AMBIGUOUS",
        "reason": "Retrieved documents have mixed relevance."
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
            "Use only the information present in the sentence."
        ),
        ("human", "Question: {question}\n\nSentence:\n{sentence}")
    ]
)

filter_chain = filter_prompt | llm.with_structured_output(KeepOrDrop)


# --------------------------------------------------
# 7. WEB SEARCH NODE
# --------------------------------------------------

def web_search_node(state: State) -> State:

    query = state["question"]

    results = tavily.invoke({
        "query": query
    })

    web_docs = []

    for result in results.get("results", []):

        title = result.get("title", "")
        url = result.get("url", "")
        content = result.get("content", "")

        web_docs.append(
            Document(
                page_content=(
                    f"TITLE: {title}\n"
                    f"CONTENT:\n{content}"
                ),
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
# 8. REFINEMENT NODE
# --------------------------------------------------

def refine(state: State) -> State:

    question = state["question"]

    # Select context based on retrieval verdict
    if state["verdict"] == "CORRECT":

        source_docs = state["good_docs"]

    else:

        source_docs = state["web_docs"]

    context = "\n\n".join(
        doc.page_content for doc in source_docs
    )

    # Decompose context into sentences
    strips = decompose_to_sentences(context)

    # Filter relevant sentences
    kept_strips = []

    for sentence in strips:

        result = filter_chain.invoke(
            {
                "question": question,
                "sentence": sentence
            }
        )

        if result.keep:
            kept_strips.append(sentence)

    refined_context = "\n".join(kept_strips)

    # Preserve source URLs for web results
    if state["verdict"] == "INCORRECT":

        sources = []

        for doc in source_docs:

            title = doc.metadata.get("title", "")
            url = doc.metadata.get("url", "")

            if url:
                sources.append(f"- {title}: {url}")

        if sources:

            refined_context += (
                "\n\nSOURCES:\n" + "\n".join(sources)
            )

    return {
        "strips": strips,
        "kept_strips": kept_strips,
        "refined_context": refined_context
    }


# --------------------------------------------------
# 9. ANSWER GENERATION
# --------------------------------------------------

answer_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful AI and ML tutor.\n"
            "Answer using ONLY the provided context.\n"
            "Do not make up information.\n"
            "If the context is empty or insufficient, say "
            "'I don't know.'\n"
            "Include relevant source URLs when available."
        ),
        (
            "human",
            "Question: {question}\n\n"
            "Refined Context:\n{refined_context}"
        )
    ]
)


def generate(state: State) -> State:

    response = (answer_prompt | llm).invoke(
        {
            "question": state["question"],
            "refined_context": state["refined_context"]
        }
    )

    return {
        "answer": response.content
    }


# --------------------------------------------------
# 10. AMBIGUOUS NODE
# --------------------------------------------------

def ambiguous_node(state: State) -> State:

    return {
        "answer": f"Ambiguous: {state['reason']}"
    }


# --------------------------------------------------
# 11. CONDITIONAL ROUTING
# --------------------------------------------------

def route_after_eval(state: State) -> str:

    if state["verdict"] == "CORRECT":
        return "refine"

    elif state["verdict"] == "INCORRECT":
        return "web_search"

    else:
        return "ambiguous"


# --------------------------------------------------
# 12. BUILD LANGGRAPH
# --------------------------------------------------

g = StateGraph(State)

g.add_node("retrieve", retrieve_node)
g.add_node("eval_each_doc", eval_each_doc_node)
g.add_node("web_search", web_search_node)
g.add_node("refine", refine)
g.add_node("generate", generate)
g.add_node("ambiguous", ambiguous_node)


# Initial flow
g.add_edge(START, "retrieve")
g.add_edge("retrieve", "eval_each_doc")


# Conditional routing
g.add_conditional_edges(
    "eval_each_doc",
    route_after_eval,
    {
        "refine": "refine",
        "web_search": "web_search",
        "ambiguous": "ambiguous"
    }
)


# Web search -> Refinement
g.add_edge("web_search", "refine")

# Refinement -> Generation
g.add_edge("refine", "generate")

# End nodes
g.add_edge("generate", END)
g.add_edge("ambiguous", END)


app = g.compile()


# --------------------------------------------------
# 13. RUN WORKFLOW
# --------------------------------------------------

res = app.invoke(
    {
        "question": "AI news from last week"
    }
)


print("VERDICT:", res["verdict"])
print("REASON:", res["reason"])

print("\nREFINED CONTEXT:\n")
print(res.get("refined_context", ""))

print("\nFINAL ANSWER:\n")
print(res["answer"])