# src/ingest.py
from pathlib import Path
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, PyMuPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

DB_DIR = "vectordb"
DATA_DIR = "data_raw"
COLL = "f1_knowledge"

def load_docs():
    loader = DirectoryLoader(DATA_DIR, glob="**/*.pdf", loader_cls=PyMuPDFLoader)
    docs = loader.load()
    print(f"Loaded {len(docs)} documents from {Path(DATA_DIR).resolve()}")
    return docs

def chunk_docs(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    chunks = splitter.split_documents(docs)
    print(f"Created {len(chunks)} chunks")
    return chunks

def build_index(chunks):
    if not chunks:
        print("No chunks to index.")
        return

    emb = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        encode_kwargs={"normalize_embeddings": True}
    )

    # Open (or create) a persistent collection
    db = Chroma(
        persist_directory=DB_DIR,
        embedding_function=emb,
        collection_name=COLL,
    )

    # Add docs (auto-persist to DB_DIR — no .persist() call needed)
    db.add_documents(chunks)

    # Sanity count
    try:
        print("count:", db._collection.count())
    except Exception as e:
        print("count failed:", e)

    print("Index stored at", Path(DB_DIR).resolve())

if __name__ == "__main__":
    docs = load_docs()
    chunks = chunk_docs(docs)
    build_index(chunks)
    print("✅ Done.")
