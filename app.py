import base64
import html
import os

import streamlit as st

from agent import ask_agent
from rag_pipeline import (
    DEMO_REPO, METHODS, PROJECT_ROOT, IndexNotBuiltError, ask_with_steps, build_github_index, build_index,
    chat_provider, evidence_only_answer, index_info, ingest, line_label, open_saved_index, retrieve_only,
)
from steps import Step, summary

# On a public website, visitors must not be able to read folders on the server.
# Streamlit Community Cloud runs apps from /mount/src.
PUBLIC_DEMO = os.getenv("PUBLIC_DEMO", "").lower() in {"1", "true"} or str(PROJECT_ROOT).startswith("/mount/src")
MAX_GITHUB_CHUNKS = 4000
ASSETS = PROJECT_ROOT / "docs" / "assets"
PROJECT_URL = "https://github.com/kushagragupta-23/RepoSage"

EXAMPLES = {
    "Which function validates the Bearer header?": ":material/function:",
    "How is token expiry configured?": ":material/schedule:",
    "Why could the database connection be timing out?": ":material/troubleshoot:",
}
SOURCE_DEMO, SOURCE_GITHUB, SOURCE_FOLDER = "Example project", "GitHub repository", "Folder on this computer"
METHOD_LABELS = {
    "hybrid": "Hybrid (best)", "bm25": "Keywords only", "similarity": "Meaning only",
    "mmr": "Meaning, more variety", "multiquery": "Several phrasings (slower)",
}
LANGUAGES = {
    ".py": "python", ".js": "javascript", ".jsx": "jsx", ".ts": "typescript", ".tsx": "tsx", ".java": "java",
    ".go": "go", ".rs": "rust", ".md": "markdown", ".yaml": "yaml", ".yml": "yaml", ".json": "json",
    ".toml": "toml", ".sh": "bash", ".sql": "sql", ".html": "html", ".css": "css", ".log": "log",
}

STYLE = """
<style>
.block-container {padding-top: 2.6rem; max-width: 1120px;}
.hero {background: #12352B; border-radius: 20px; padding: 30px 34px; display: flex; gap: 22px; align-items: center; margin-bottom: 8px;}
.hero img {width: 68px; height: 68px; flex: none;}
.hero h1 {color: #fff; font-size: 2.3rem; line-height: 1.05; letter-spacing: -.03em; padding: 0; margin: 0;}
.hero p {color: #DDEBDD; font-size: 1.06rem; margin: 6px 0 0;}
.chips {display: flex; flex-wrap: wrap; gap: 8px; margin: 2px 0 6px;}
.chip {background: #DDEBDD; color: #12352B; border-radius: 99px; padding: 4px 13px; font-size: .86rem; font-weight: 600;}
.chip.alert {background: #FFE1D8; color: #7A2612;}
.where {font-family: ui-monospace, Consolas, monospace; font-size: .93rem; font-weight: 600; overflow-wrap: anywhere; color: #12352B;}
.rank {display: inline-block; min-width: 26px; text-align: center; background: #FF6B4A; color: #0F241D; border-radius: 8px; margin-right: 10px; font-weight: 700;}
.step {display: flex; flex-wrap: wrap; gap: 2px 14px; align-items: baseline; padding: 11px 4px; border-bottom: 1px solid #DDEBDD;}
.step b {flex: 0 0 210px;} .step .what {flex: 1 1 200px; overflow-wrap: anywhere;} .step .cost {font-variant-numeric: tabular-nums; opacity: .75;}
.stButton button, .stFormSubmitButton button, .stLinkButton a {border-radius: 12px; min-height: 44px;}
@media (max-width: 640px) {.hero {padding: 22px 18px;} .hero h1 {font-size: 1.8rem;} .hero img {width: 52px; height: 52px;}}
</style>
"""


@st.cache_resource(show_spinner="Preparing the example project...")
def demo_index():
    return build_index(DEMO_REPO)


# Only public repositories can be indexed here, so visitors can safely share the result.
@st.cache_resource(show_spinner=False, max_entries=4, ttl=3600)
def github_index(url: str):
    bar = st.progress(0.0, "Downloading and indexing...")
    index = build_github_index(url, max_chunks=MAX_GITHUB_CHUNKS, on_progress=lambda done: bar.progress(done, "Reading the code..."))
    bar.empty()
    return index


def chips(labels: list[str], alert: bool = False) -> None:
    """Small rounded labels. Text can come from any repository, so it is always escaped."""
    kind = "chip alert" if alert else "chip"
    st.markdown(f'<div class="chips">{"".join(f"<span class={kind!r}>{html.escape(x)}</span>" for x in labels)}</div>',
                unsafe_allow_html=True)


def show_header() -> None:
    icon = base64.b64encode((ASSETS / "icons" / "search.svg").read_bytes()).decode()
    st.markdown(
        f'{STYLE}<div class="hero"><img alt="" src="data:image/svg+xml;base64,{icon}"><div><h1>RepoSage</h1>'
        "<p>Ask a codebase a question. Get the exact files and lines.</p></div></div>",
        unsafe_allow_html=True,
    )


def choose_index():
    """Draw the source picker and return the index to search, or None when there isn't one yet."""
    sources = [SOURCE_DEMO, SOURCE_GITHUB] + ([] if PUBLIC_DEMO else [SOURCE_FOLDER])
    source = st.radio("What should RepoSage read?", sources)

    if source == SOURCE_DEMO:
        st.caption("A small login service with code, docs, logs and an incident report.")
        return demo_index()

    if source == SOURCE_GITHUB:
        with st.form("github"):
            url = st.text_input("Public repository link", placeholder="https://github.com/owner/name")
            if st.form_submit_button("Read this repository", icon=":material/download:", use_container_width=True):
                st.session_state["github_url"] = url.strip()
        url = st.session_state.get("github_url")
        if not url:
            return None
        try:
            return github_index(url)
        except Exception as exc:
            del st.session_state["github_url"]  # Don't download it again on the next click.
            st.error(str(exc), icon=":material/error:")
            return None

    with st.form("folder"):
        path = st.text_input("Folder path", value=index_info().get("repo_path", str(DEMO_REPO)))
        if st.form_submit_button("Build / rebuild index", icon=":material/refresh:", use_container_width=True):
            try:
                with st.spinner("Reading the code..."):
                    ingest(path)
            except Exception as exc:
                st.error(f"Indexing failed: {exc}", icon=":material/error:")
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
    with st.container(border=True):
        left, right = st.columns([4, 1], vertical_alignment="center")
        left.markdown(f'<span class="rank">{number}</span><span class="where">{html.escape(line_label(doc))}</span>',
                      unsafe_allow_html=True)
        if repo_path.startswith("https://github.com/"):
            lines = "" if "cell" in m else f"#L{m['line_start']}-L{m['line_end']}"  # GitHub can't link to a notebook line.
            right.link_button("GitHub", f"{repo_path}/blob/HEAD/{m['relative_path']}{lines}",
                              icon=":material/open_in_new:", use_container_width=True)
        is_code_cell = m.get("symbol_type") == "code cell"
        st.code(doc.page_content, language="python" if is_code_cell else LANGUAGES.get(m["suffix"]))


def show_steps(steps: list[Step]) -> None:
    rows = "".join(
        f'<div class="step"><b>{number}. {html.escape(step.name)}</b><span class="what">{html.escape(step.detail)}</span>'
        f'<span class="cost">{html.escape(summary([step]))}</span></div>'
        for number, step in enumerate(steps, 1)
    )
    st.markdown(rows, unsafe_allow_html=True)
    if any(step.tokens_read for step in steps):
        read, written = sum(s.tokens_read for s in steps), sum(s.tokens_written for s in steps)
        st.caption(f"The language model read {read:,} tokens and wrote {written:,}. A token is about three quarters of a word.")
    else:
        st.caption("No language model tokens were counted for this answer.")


def show_answer(answer, docs, steps: list[Step], repo_path: str) -> None:
    files = len({d.metadata["relative_path"] for d in docs})
    chips([f"{len(docs)} places found", f"{files} {'file' if files == 1 else 'files'}", *([summary(steps)] if steps else [])])
    if answer.information_gap:
        chips(["The evidence may not fully answer this"], alert=True)

    answer_tab, evidence_tab, steps_tab = st.tabs([":material/lightbulb: Answer", ":material/code: Evidence", ":material/timer: Steps"])
    with answer_tab:
        with st.container(border=True):
            st.markdown(answer.answer)
        left, right = st.columns(2)
        with left:
            show_list(":material/fact_check: Observed evidence", answer.observed_evidence)
            show_list(":material/help: Likely causes", answer.likely_causes)
        with right:
            show_list(":material/checklist: Next steps", answer.recommended_steps)
            show_list(":material/link: Sources", answer.source_references)
        if getattr(answer, "unverified_references", None):
            st.warning("The model also named these sources, but they do not appear in the evidence it received: "
                       + ", ".join(answer.unverified_references), icon=":material/gpp_maybe:")
    with evidence_tab:
        for number, doc in enumerate(docs, 1):
            show_chunk(number, doc, repo_path)
    with steps_tab:
        show_steps(steps)


st.set_page_config(page_title="RepoSage", page_icon=str(ASSETS / "icons" / "search.svg"), layout="wide")
show_header()

with st.sidebar:
    st.subheader(":material/folder_open: Repository")
    index = choose_index()
    st.subheader(":material/tune: Search")
    method = st.selectbox("Search method", [m for m in METHODS if m != "multiquery" or chat_provider() != "none"],
                          format_func=METHOD_LABELS.get)
    several_steps = chat_provider() != "none" and st.toggle(
        "Search in several steps", help="The model checks the results and can search once more. Slower, with 2 or 3 model calls.")
    if index:
        st.caption(f"{index.info['document_count']} documents, {index.info['chunk_count']} chunks, "
                   f"embeddings by {index.info['embedding_model']}")
    st.link_button("Source code", PROJECT_URL, icon=":material/code:", use_container_width=True)

if index is None:
    st.info("Pick what to read in the sidebar, then ask a question about it.", icon=":material/arrow_back:")
    st.stop()

st.session_state.setdefault("question", next(iter(EXAMPLES)))
if index.info["repo_path"] == str(DEMO_REPO):
    for column, (example, icon) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
        column.button(example, icon=icon, use_container_width=True, on_click=st.session_state.update, kwargs={"question": example})
question = st.text_area("Your question", key="question", height=80, max_chars=2000)

if st.button("Ask RepoSage", type="primary", icon=":material/search:") and question.strip():
    with st.spinner("Searching the code..."):
        try:
            answer, docs, steps = (ask_agent if several_steps else ask_with_steps)(question, method, index)
        except Exception as exc:
            # A free language model can hit its daily limit. The search results are still useful.
            print(f"Answer failed: {type(exc).__name__}: {exc}", flush=True)
            docs, steps = retrieve_only(question, "hybrid", index), []
            answer = evidence_only_answer(docs, "The language model did not respond.")
    show_answer(answer, docs, steps, index.info["repo_path"])
