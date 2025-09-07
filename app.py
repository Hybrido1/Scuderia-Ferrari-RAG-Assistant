import streamlit as st
from src.rag import retrieve, build_prompt
from src.llm import generate
from src.tools import pit_loss_seconds

st.set_page_config(page_title="Ferrari F1 Knowledge Assistant", layout="wide")
st.title("Ferrari F1 Knowledge Assistant")

query = st.text_input("Ask a question (e.g., Wet strategy at Silverstone?)")
use_tool = st.checkbox("Demo tool: estimate pit time loss (2 stops × 21.5s)")

if st.button("Ask") and query:
    with st.spinner("Retrieving…"):
        docs = retrieve(query)
    if not docs:
        st.warning("No matching context found. Try a simpler query or add more PDFs, then rebuild with: python src\\ingest.py")
        answer = "I don't know based on the available documents."
    else:
        prompt = build_prompt(query, docs)

        if use_tool:
            loss = pit_loss_seconds(2, 21.5)
            prompt += f"\n\nTool result: Estimated pit time loss = {loss:.1f}s. Include if relevant."

        answer = generate(prompt)

    st.markdown("### Answer")
    st.write(answer)

    st.markdown("### Sources")
    if docs:
        for d in docs:
            st.write("•", d.metadata.get("source", "unknown"))
    else:
        st.write("_No sources found for this query._")

