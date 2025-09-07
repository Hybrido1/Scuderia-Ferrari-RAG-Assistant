# 🏎️ Scuderia Ferrari RAG Assistant (Prototype)

![Ferrari RAG Banner](ferrari_rag_banner.png)

A **Retrieval-Augmented Generation (RAG)** based **AI Assistant** prototype, themed on *Scuderia Ferrari*.
This project demonstrates how Generative AI can be applied to query domain-specific PDFs (e.g., annual reports)
and provide **accurate, citation-backed answers** through an interactive Streamlit UI.

---

## 📌 Features
- 📂 **PDF Knowledge Base** → Upload domain PDFs (placed in `data_raw/`).
- ✂️ **Document Parsing & Chunking** → Text extraction with PyMuPDF + LangChain.
- 🔍 **Semantic Search** → Embeddings generated with HuggingFace BAAI/bge-small-en-v1.5.
- 🗂️ **Vector Database** → Stored and queried using ChromaDB.
- 🤖 **LLM Integration** → Powered by **Ollama** for local inference.
- 💬 **Streamlit Chat UI** → Interactive Q&A with retrieved context + citations.

---

## ⚙️ Tech Stack
**Concepts**
- Retrieval-Augmented Generation (RAG)
- Prompt Engineering
- Semantic Search & Vector Databases

**Libraries / Frameworks**
- Python
- LangChain
- HuggingFace Embeddings
- PyMuPDF
- Streamlit

**Tools**
- Ollama (Local LLM Inference)
- ChromaDB

---

## 🚀 How It Works
1. **Add PDFs** → Place documents inside `data_raw/`.
2. **Ingest Data** → Run `ingest.py` to parse, chunk, and embed PDFs into `vectordb/`.
   ```bash
   python src/ingest.py
   ```
3. **Launch App** → Start the Streamlit interface.
   ```bash
   streamlit run app.py
   ```
4. **Ask Questions** → Type queries in natural language; assistant retrieves context and answers with citations.

---

## 📂 Project Structure
```
📦 Ferrari-RAG-Assistant
 ┣ 📂 data_raw/         # PDF files (knowledge base)
 ┣ 📂 vectordb/         # Vector database (auto-created after ingest)
 ┣ 📂 src/
 ┃ ┣ ingest.py          # Load, chunk, embed, and store docs in DB
 ┃ ┣ rag.py             # Retrieval pipeline (similarity search, prompt builder)
 ┃ ┣ llm.py             # LLM integration (Ollama)
 ┃ ┣ tools.py           # Utility functions
 ┣ app.py               # Streamlit UI
 ┣ requirements.txt     # Dependencies
 ┣ README.md            # Project documentation
```

---

## 📊 Example Queries
- *“What were Ferrari’s net revenues in 2023?”*
- *“List the major risk factors mentioned in the annual report.”*
- *“Explain Ferrari’s decarbonization 2030 strategy.”*

---

## 📌 Limitations
- Prototype project — not an official Ferrari product.
- Works only with locally ingested PDFs.
- Ollama models must be installed separately (e.g., `llama3.2:1b`).

---

## 🔮 Future Enhancements
- Deploy cloud version (Hugging Face Inference API / Streamlit Cloud).
- Add OCR for scanned/image-based PDFs.
- Enable incremental PDF ingestion without full rebuild.
- Integrate evaluation metrics for retrieval quality.

---

## 🏁 Acknowledgements
- [LangChain](https://www.langchain.com/)
- [Chroma](https://www.trychroma.com/)
- [Ollama](https://ollama.com/)
- [HuggingFace Embeddings](https://huggingface.co/BAAI/bge-small-en-v1.5)
