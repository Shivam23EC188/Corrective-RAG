from typing import List, TypedDict
import time

# download the required packages
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from langgraph.graph import StateGraph , START  , END
from dotenv import load_dotenv

load_dotenv()


#loading the doc uising the pyPDFLoader
docs =  (
    PyPDFLoader("ML book.pdf").load()
)

#performing the chunking
chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150).split_documents(docs)

#cleaning the text to avoid the UnicodeDecodeError (surrogates from pdf extraction)
for i  in  chunks:
    i.page_content = i.page_content.encode("utf-8", "ignore").decode("utf-8", "ignore")


# initializing the embeddings and the vectorstore
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.load_local("vector_store", embeddings, allow_dangerous_deserialization=True)

# why i am using this step below answered  by gpt
vectorstore.save_local("vector_store")


# this is the retirevial part of the RAG
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})


# llm + prompt template
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

#creating stateMemory
class StateMemory(TypedDict):
    question: str
    documents: List[Document]
    answer: str


def retrieve(state: StateMemory):
    return {"documents": retriever.invoke(state["question"])}

# this is the prompt template that will be used to generate the answer based on the retrieved documents and the user's question. It provides clear instructions to the AI assistant on how to formulate the response, emphasizing the importance of using only the provided context and avoiding any assumptions or fabricated information.
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "Answer only from the context. If not in context, say you don't know."),
        ("human", "Question: {question}\n\nContext:\n{context}"),
    ]
)
def generate(state: StateMemory):
    context = "\n\n".join(
        d.page_content for d in state["documents"]
    )

    out = (prompt | llm).invoke({
        "question": state["question"],
        "context": context
    })

    return {"answer": out.content}


#creating and connecting the graph
g = StateGraph(StateMemory)
g.add_node("retrieve", retrieve)
g.add_node("generate", generate)
g.add_edge(START, "retrieve")
g.add_edge("retrieve", "generate")
g.add_edge("generate", END)
app = g.compile()

app


# Run
res = app.invoke({
    "question": "Explain transformer in deep learning",
    "documents": [],
    "answer": ""
})

print(res["answer"])