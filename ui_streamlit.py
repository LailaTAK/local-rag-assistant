
import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Local RAG Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Local RAG Assistant")
st.caption("Document Question Answering — Ollama & LangChain")

# Session state

if "active_pdf" not in st.session_state:
    st.session_state.active_pdf = None

if "result" not in st.session_state:
    st.session_state.result = None


# 1. PDF selection and indexing

st.sidebar.header("Document configuration")

uploaded_file = st.sidebar.file_uploader(
    "Choose a local PDF",
    type=["pdf"]
)

if st.sidebar.button("Index PDF"):

    if uploaded_file is None:
        st.sidebar.warning("Please select a PDF.")

    else:
        with st.spinner("Extracting and indexing PDF..."):
            try:
                response = requests.post(
                    f"{API_URL}/index",
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            "application/pdf"
                        )
                    },
                    timeout=600
                )

                response.raise_for_status()
                data = response.json()

                st.session_state.active_pdf = data
                st.session_state.result = None

                st.sidebar.success("PDF indexed successfully!")

            except requests.RequestException as e:
                st.sidebar.error(f"Indexing failed: {e}")


if st.session_state.active_pdf:

    data = st.session_state.active_pdf

    st.sidebar.markdown("### Last indexed document")
    st.sidebar.write(data["filename"])

    st.sidebar.metric(
        "Passage count",
        data["passage_count"]
    )


# 2. Question configuration

st.header("Ask your document")

question = st.text_area(
    "Your question",
    placeholder="Why does the Transformer decoder mask future positions?"
)

col1, col2 = st.columns(2)

with col1:
    k = st.slider(
        "Number of passages",
        min_value=1,
        max_value=10,
        value=4
    )

with col2:
    mode = st.radio(
        "Response mode",
        ["Passages only", "Answer with sources"]
    )


# 3. Send request to FastAPI

if st.button("Run", type="primary"):

    if not question.strip():
        st.warning("Please enter a question.")

    else:
        endpoint = (
            "/retrieve"
            if mode == "Passages only"
            else "/ask"
        )

        payload = {
            "question": question,
            "mode": "dense",
            "k": k
        }

        st.session_state.result = None

        message = (
            "Searching relevant passages..."
            if endpoint == "/retrieve"
            else "Searching passages and generating answer..."
        )

        with st.spinner(message):

            try:
                response = requests.post(
                    f"{API_URL}{endpoint}",
                    json=payload,
                    timeout=600
                )

                response.raise_for_status()
                st.session_state.result = response.json()

            except requests.exceptions.Timeout:
                st.error(
                    "The request timed out. "
                    "Try fewer passages or check Ollama."
                )

            except requests.RequestException as e:
                st.error(f"Request failed: {e}")


# 4. Display results

if st.session_state.result:

    result = st.session_state.result

    st.divider()

    st.caption(
        f"Source document: {result['filename']}"
    )

    st.write("Question:", result["question"])

    if "answer" in result:
        st.subheader("Generated answer")
        st.markdown(result["answer"])

    passages = result.get("passages", [])

    st.subheader("Retrieved evidence")

    st.caption(f"{len(passages)} passages retrieved")

    for passage in passages:

        with st.expander(
            f"[{passage['source_id']}] "
            f"{passage['filename']} — "
            f"Page {passage['page']}"
        ):
            st.write(passage["excerpt"])
