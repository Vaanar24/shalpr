# 2_ingest_gemini.py (Local Embedding Version - No API needed)
import os
import dotenv
from langchain_community.document_loaders import JSONLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings

dotenv.load_dotenv()

DATA_DIR = "scraped_data"
VECTORSTORE_DIR = "vectorstore_db_local"

def ingest_data():
    print("Starting data ingestion with LOCAL SentenceTransformer embeddings...")

    if not os.path.exists(DATA_DIR):
        print(f"Error: '{DATA_DIR}' folder not found.")
        return

    documents = []
    for filename in os.listdir(DATA_DIR):
        if filename.endswith(".json"):
            loader = JSONLoader(
                file_path=os.path.join(DATA_DIR, filename),
                jq_schema=".",
                content_key="content",
                metadata_func=lambda record, metadata: {
                    "source": record.get("source_url"),
                    "title": record.get("title"),
                },
            )
            documents.extend(loader.load())

    print(f"Loaded {len(documents)} documents.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_documents(documents)
    print(f"Split documents into {len(chunks)} chunks.")

    print("Loading local embedding model: all-MiniLM-L6-v2...")
    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

    print("Generating embeddings & creating Chroma vectorstore...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=VECTORSTORE_DIR,
    )

    print(f"✅ Vectorstore created at: {VECTORSTORE_DIR}")

if __name__ == "__main__":
    ingest_data()
