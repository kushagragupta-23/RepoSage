import os

import streamlit as st

from rag_pipeline import (
    DEMO_REPO, METHODS, PROJECT_ROOT, IndexNotBuiltError, ask, build_github_index, build_index,
    chat_provider, evidence_only_answer, index_info, ingest, line_label, open_saved_index, retrieve_only,
)

# On a public website, visitors must not be able to read folders on the server.
# Streamlit Community Cloud runs apps from /mount/src.
PUBLIC_DEMO = os.getenv("PUBLIC_DEMO", "").lower() in {"1", "true"} or str(PROJECT_ROOT).startswith("/mount/src")
MAX_GITHUB_CHUNKS = 3000

EXAMPLES = [
    "Which function validates the Bearer header?",
    "How is token expiry configured?",
    "Why could the database connection be timing out?",
]
SOURCE_DEMO, SOURCE_GITHUB, SOURCE_FOLDER = "Example project", "GitHub repository", "Folder on this computer"


@st.cache_resource(show_spinner="Preparing the example project...")
def demo_index():
    return build_index(DEMO_REPO)


# Only public repositories can be indexed here, so visitors can safely share the result.
@st.cache_resource(show_spinner=False, max_entries=4, ttl=3600)
def github_index(url: str):
    bar = st.progress(0.0, "Downloading and indexing...")
    index = build_github_index(url, max_chunks=MAX_GITHUB_CHUNKS, on_progress=lambda done: bar.progress(done, "Indexing..."))
    bar.empty()
    return index


def choose_index():
    """Draw the sidebar and return the index to search, or None when there isn't one yet."""
    sources = [SOURCE_DEMO, SOURCE_GITHUB] + ([] if PUBLIC_DEMO else [SOURCE_FOLDER])
    source = st.radio("What should RepoSage read?", sources)

    if source == SOURCE_DEMO:
        st.caption("A small login service with code, docs, logs and an incident report.")
        return demo_index()

    if source == SOURCE_GITHUB:
        with st.form("github"):
            url = st.text_input("Public repository link", placeholder="https://github.com/owner/name")
            if st.form_submit_button("Index repository"):
                st.session_state["github_url"] = url.strip()
        url = st.session_state.get("github_url")
        if not url:
            return None
        try:
            return github_index(url)
        except Exception as exc:
            del st.session_state["github_url"]  # Don't download it again on the next click.
            st.error(str(exc))
            return None

    with st.form("folder"):
        path = st.text_input("Folder path", value=index_info().get("repo_path", str(DEMO_REPO)))
        if st.form_submit_button("Build / rebuild index"):
            try:
                with st.spinner("Indexing..."):
                    ingest(path)
            except Exception as exc:
                st.error(f"Indexing failed: {exc}")
    try:
        return open_saved_index()
    except IndexNotBuiltError:
        return None


def show_list(title: str, items: list[str]) -> None:
    if items:
        st.markdown(f"**{title}**")
        for item in items:
            st.markdown(f"- {item}")


def show_chunk(number: int, doc, repo_path: str) -> None:
    m = doc.metadata
    label = f"{number}. `{line_label(doc)}`"
    if repo_path.startswith("https://github.com/"):
        lines = "" if "cell" in m else f"#L{m['line_start']}-L{m['line_end']}"  # GitHub can't link to a notebook line.
        label += f" ([open on GitHub]({repo_path}/blob/HEAD/{m['relative_path']}{lines}))"
    st.markdown(label)
    language = {".py": "python", ".js": "javascript", ".ts": "typescript", ".md": "markdown", ".yaml": "yaml"}
    is_code_cell = m.get("symbol_type") == "code cell"
    st.code(doc.page_content, language="python" if is_code_cell else language.get(m["suffix"]))


st.set_page_config(page_title="RepoSage", page_icon="🧭", layout="wide")
st.title("RepoSage")
st.caption("Ask a question about a codebase and get an answer that points to the exact files and lines.")

with st.sidebar:
    index = choose_index()
    if index:
        st.caption(f"{index.info['document_count']} documents, {index.info['chunk_count']} chunks, "
                   f"embeddings by {index.info['embedding_model']}")
    method = st.selectbox("Search method", [m for m in METHODS if m != "multiquery" or chat_provider() != "none"])

if index is None:
    st.info("Choose a repository in the sidebar and index it first.")
    st.stop()

st.session_state.setdefault("question", EXAMPLES[0])
if index.info["repo_path"] == str(DEMO_REPO):
    for column, example in zip(st.columns(len(EXAMPLES)), EXAMPLES):
        column.button(example, use_container_width=True, on_click=st.session_state.update, kwargs={"question": example})
question = st.text_area("Your question", key="question", height=80, max_chars=2000)

if st.button("Ask RepoSage", type="primary") and question.strip():
    with st.spinner("Searching the repository and writing an answer..."):
        try:
            answer, docs = ask(question, method, index)
        except Exception as exc:
            # A free language model can hit its daily limit. The search results are still useful.
            print(f"Answer failed: {type(exc).__name__}: {exc}", flush=True)
            docs = retrieve_only(question, "hybrid", index)
            answer = evidence_only_answer(docs, "The language model did not respond.")

    st.subheader("Answer")
    st.write(answer.answer)
    left, right = st.columns(2)
    with left:
        show_list("Observed evidence", answer.observed_evidence)
        show_list("Likely causes", answer.likely_causes)
    with right:
        show_list("Recommended steps", answer.recommended_steps)
        show_list("Sources", answer.source_references)
    if getattr(answer, "unverified_references", None):
        st.warning("The model also named these sources, but they do not appear in the evidence it received: "
                   + ", ".join(answer.unverified_references))
    if answer.information_gap:
        st.info("The evidence found may not fully answer this question.")

    st.subheader("Evidence")
    for number, doc in enumerate(docs, 1):
        show_chunk(number, doc, index.info["repo_path"])
