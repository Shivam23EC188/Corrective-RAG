from typing import List, TypedDict
from pydantic import BaseModel, Field
import re

from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv

load_dotenv()


# -----------------------------------------
# 1. EMBEDDINGS AND VECTOR STORE
# -----------------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = FAISS.load_local(
    "vector_store",
    embeddings,
    allow_dangerous_deserialization=True
)

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)


# -----------------------------------------
# 2. INITIALIZE LLM
# -----------------------------------------

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)


# -----------------------------------------
# 3. THRESHOLD CONFIGURATION
# -----------------------------------------

UPPER_TH = 0.7
LOWER_TH = 0.3


# -----------------------------------------
# 4. STATE DEFINITION
# -----------------------------------------

class State(TypedDict):
    question: str
    docs: List[Document]

    good_docs: List[Document]
    verdict: str
    reason: str

    strips: List[str]
    kept_strips: List[str]
    refined_context: str

    answer: str


# -----------------------------------------
# 5. RETRIEVAL NODE
# -----------------------------------------

def retrieve_node(state: State) -> State:

    q = state["question"]

    return {
        "docs": retriever.invoke(q)
    }


# -----------------------------------------
# 6. DOCUMENT RELEVANCE EVALUATION
# -----------------------------------------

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
            "Also return a short reason.\n"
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
    reasons: List[str] = []

    good: List[Document] = []

    for d in state["docs"]:

        out = doc_eval_chain.invoke({
            "question": q,
            "chunk": d.page_content
        })

        scores.append(out.score)
        reasons.append(out.reason)

        # Keep documents scoring above LOWER_TH
        if out.score > LOWER_TH:
            good.append(d)

    # CASE 1: CORRECT
    # At least one document has a score > UPPER_TH

    if any(s > UPPER_TH for s in scores):

        return {
            "good_docs": good,
            "verdict": "CORRECT",
            "reason": f"At least one retrieved chunk scored > {UPPER_TH}."
        }

    # CASE 2: INCORRECT
    # No retrieved documents or all documents score < LOWER_TH

    if not scores or all(s < LOWER_TH for s in scores):

        return {
            "good_docs": [],
            "verdict": "INCORRECT",
            "reason": f"All retrieved chunks scored < {LOWER_TH}, or no documents were retrieved."
        }

    # CASE 3: AMBIGUOUS
    # Mixed relevance signals

    return {
        "good_docs": good,
        "verdict": "AMBIGUOUS",
        "reason": "Mixed relevance signals."
    }


# -----------------------------------------
# 7. SENTENCE DECOMPOSITION
# -----------------------------------------

def decompose_to_sentences(text: str) -> List[str]:

    text = re.sub(r"\s+", " ", text).strip()

    sentences = re.split(r"(?<=[.!?])\s+", text)

    return [
        s.strip()
        for s in sentences
        if len(s.strip()) > 20
    ]


# -----------------------------------------
# 8. SENTENCE RELEVANCE FILTER
# -----------------------------------------

class KeepOrDrop(BaseModel):

    keep: bool


filter_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict relevance filter.\n"
            "Return keep=true only if the sentence directly "
            "helps answer the question.\n"
            "Use ONLY the sentence. Output JSON only."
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


# -----------------------------------------
# 9. REFINEMENT NODE
# Decompose -> Filter -> Recompose
# -----------------------------------------

def refine(state: State) -> State:

    q = state["question"]

    # Combine only relevant documents
    context = "\n\n".join(
        d.page_content for d in state["good_docs"]
    ).strip()

    # STEP 1: DECOMPOSITION

    strips = decompose_to_sentences(context)

    # STEP 2: FILTERING

    kept: List[str] = []

    for s in strips:

        result = filter_chain.invoke({
            "question": q,
            "sentence": s
        })

        if result.keep:
            kept.append(s)

    # STEP 3: RECOMPOSITION

    refined_context = "\n".join(kept).strip()

    return {
        "strips": strips,
        "kept_strips": kept,
        "refined_context": refined_context
    }


# -----------------------------------------
# 10. ANSWER GENERATION
# -----------------------------------------

answer_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful ML tutor. "
            "Answer ONLY using the provided context.\n"
            "If the context is empty or insufficient, "
            "say: 'I don't know.'"
        ),

        (
            "human",
            "Question: {question}\n\n"
            "Refined context:\n{refined_context}"
        ),
    ]
)


def generate(state: State) -> State:

    out = (answer_prompt | llm).invoke({

        "question": state["question"],

        "refined_context": state["refined_context"]

    })

    return {
        "answer": out.content
    }


# -----------------------------------------
# 11. FAILURE NODE
# -----------------------------------------

def fail_node(state: State) -> State:

    return {
        "answer": f"FAIL: {state['reason']}"
    }


# -----------------------------------------
# 12. AMBIGUOUS NODE
# -----------------------------------------

def ambiguous_node(state: State) -> State:

    return {
        "answer": f"Ambiguous: {state['reason']}"
    }


# -----------------------------------------
# 13. CONDITIONAL ROUTING
# -----------------------------------------

def route_after_eval(state: State) -> str:

    if state["verdict"] == "CORRECT":
        return "refine"

    elif state["verdict"] == "INCORRECT":
        return "fail"

    else:
        return "ambiguous"


# -----------------------------------------
# 14. LANGGRAPH WORKFLOW
# -----------------------------------------

g = StateGraph(State)

g.add_node("retrieve", retrieve_node)
g.add_node("eval_each_doc", eval_each_doc_node)
g.add_node("refine", refine)
g.add_node("generate", generate)
g.add_node("fail", fail_node)
g.add_node("ambiguous", ambiguous_node)


# Graph connections

g.add_edge(START, "retrieve")

g.add_edge("retrieve", "eval_each_doc")


# Conditional routing

g.add_conditional_edges(
    "eval_each_doc",
    route_after_eval,
    {
        "refine": "refine",
        "fail": "fail",
        "ambiguous": "ambiguous"
    }
)


g.add_edge("refine", "generate")

g.add_edge("generate", END)

g.add_edge("fail", END)

g.add_edge("ambiguous", END)


# Compile graph

app = g.compile()


# -----------------------------------------
# 15. RUN THE GRAPH
# -----------------------------------------

res = app.invoke({

    "question": "What are the different types of Machine Learning techniques?",

    "docs": [],

    "good_docs": [],

    "verdict": "",

    "reason": "",

    "strips": [],

    "kept_strips": [],

    "refined_context": "",

    "answer": ""

})


# -----------------------------------------
# 16. INSPECT RESULTS
# -----------------------------------------

print()

print("VERDICT:", res["verdict"])

print("\nREASON:", res["reason"])

print("\nFINAL ANSWER:\n", res["answer"])

print("\nREFINED CONTEXT:\n", res["refined_context"])