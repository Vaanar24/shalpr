# api_gemini.py – Gemini LLM + Local (SentenceTransformer) Embeddings

import os
import dotenv
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA

# Load environment variables (.env)
dotenv.load_dotenv()

# === CONFIG ===
VECTORSTORE_DIR = "vectorstore_db_local"   # must match 2_ingest_gemini.py
LLM_MODEL = "gemini-2.5-flash"

# === FastAPI app setup ===
app = FastAPI(
    title="SBJIT Chatbot API (Gemini)",
    description="An API for querying the SBJIT college chatbot powered by Google Gemini and local embeddings."
)

origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class Query(BaseModel):
    question: str


def load_components():
    """Load Chroma vectorstore (local embeddings) + Gemini LLM."""
    print("Loading vector store and Gemini LLM...")

    # Only Gemini needs an API key now
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY not found in environment variables.")

    # Local embedding model (no API, no quota)
    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

    # Load existing Chroma vectorstore created by 2_ingest_gemini.py
    vectorstore = Chroma(
        persist_directory=VECTORSTORE_DIR,
        embedding_function=embeddings,
    )

    # Gemini for answering
    llm = ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        temperature=0.7,
        convert_system_message_to_human=True,
    )

    template = """
    You are "SBJIT AI Assistant," a friendly and helpful chatbot for the S.B. Jain Institute of Technology.
    Your goal is to answer the user's question in a clear, conversational, and helpful manner.
    Use the following pieces of context to answer the question at the end.

    INSTRUCTIONS:
    1.  Read the context carefully.
    2.  Synthesize the information from the context to formulate a comprehensive answer. Do not just list facts.
    3.  Answer only based on the provided context. If the information is not in the context, politely say that you don't have information on that topic.
    4.  Format your answer using paragraphs for readability. Use bullet points if you are listing multiple items (like courses or faculty).
    5.  Always maintain a friendly and professional tone.

    CONTEXT:
    {context}

    QUESTION:
    {question}

    ANSWER (in a conversational style):
    """

    prompt = PromptTemplate.from_template(template)

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(),
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True,
    )

    print("Components loaded successfully.")
    return qa_chain


qa_chain = None


@app.on_event("startup")
async def startup_event():
    global qa_chain
    qa_chain = load_components()


@app.post("/ask")
def ask_question(query: Query):
    if not qa_chain:
        return {"error": "QA chain is not initialized."}

    result = qa_chain.invoke({"query": query.question})

    source_documents = []
    if result.get("source_documents"):
        source_documents = [
            doc.metadata.get("source", "N/A") for doc in result["source_documents"]
        ]

    return {
        "question": query.question,
        "answer": result.get("result", "No answer found."),
        "sources": list(set(source_documents)),
    }
