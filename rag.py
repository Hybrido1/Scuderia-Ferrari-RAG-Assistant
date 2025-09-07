# src/rag.py
from langchain_chroma import Chroma                    # ← use the same package as ingest.py
from langchain_huggingface import HuggingFaceEmbeddings
# from FlagEmbedding import FlagReranker             # keep off for now (can add back later)

DB_DIR = "vectordb"
COLL   = "f1_knowledge"                                # ← same collection name as ingest.py
EMB_MODEL = "BAAI/bge-small-en-v1.5"

# Build the SAME embedding function that was used for indexing
emb = HuggingFaceEmbeddings(
    model_name=EMB_MODEL,
    encode_kwargs={"normalize_embeddings": True}
)

# Open the exact same persistent collection
db = Chroma(
    persist_directory=DB_DIR,
    embedding_function=emb,
    collection_name=COLL,
)

# Reranker OFF first (to avoid crashes when zero docs return)
RERANK = False
reranker = None
# If you want to turn it back on later:
# from FlagEmbedding import FlagReranker
# RERANK = True
# reranker = FlagReranker("BAAI/bge-reranker-v2-m3")

SYSTEM = """You are a factual Ferrari assistant.
Answer ONLY with the provided context. If the context is insufficient, say you don't know.
Add bracket citations like [source: <filename>]."""

def retrieve(query: str, k: int = 8):
    # Get up to 20 candidates from vector search
    try:
        docs = db.similarity_search(query, k=20)
    except Exception:
        docs = []

    if not docs:
        return []

    if RERANK and reranker:
        pairs = [[query, d.page_content] for d in docs]
        try:
            scores = reranker.compute_score(pairs)
            docs = [d for _, d in sorted(zip(scores, docs), key=lambda x: -x[0])][:k]
        except Exception:
            docs = docs[:k]
    else:
        docs = docs[:k]

    return docs

def build_prompt(query: str, docs):
    if not docs:
        return f"{SYSTEM}\n\nContext:\n\nUser question: {query}\nAnswer:"
    context = ""
    for i, d in enumerate(docs):
        tag = d.metadata.get("source", f"doc_{i}")
        context += f"[{tag}] {d.page_content}\n\n"
    return f"{SYSTEM}\n\nContext:\n{context}\nUser question: {query}\nAnswer:"
