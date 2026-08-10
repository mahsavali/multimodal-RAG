import requests
import streamlit as st


API_URL = "http://127.0.0.1:8000"


st.set_page_config(
    page_title="Multimodal RAG Demo",
    page_icon="📄",
    layout="centered",
)

st.title("Multimodal RAG Demo")

st.write(
    "Ask questions about a document and get "
    "a grounded answer with page citations."
)

doc_id = st.text_input(
    "Document ID",
    value="fhvg0065",
)

question = st.text_input(
    "Question",
    value="What is the Actual Analysis for Description?",
)

if st.button("Ask"):
    if not doc_id.strip() or not question.strip():
        st.warning(
            "Please enter both a document ID and a question."
        )
    else:
        with st.spinner("Retrieving and generating answer..."):
            response = requests.post(
                f"{API_URL}/ask",
                json={
                    "question": question,
                    "doc_id": doc_id,
                },
                timeout=120,
            )

        if response.status_code == 200:
            result = response.json()

            st.subheader("Answer")
            st.markdown(result["answer"])

            st.subheader("Retrieved Sources")

            for source in result["sources"]:
                st.write(
                    f"Rank {source['rank']} — "
                    f"{source['page_id']}"
                )

        else:
            st.error(
                f"API error {response.status_code}: "
                f"{response.text}"
            )