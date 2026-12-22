<div align="center">

# RepoSage

**Ask a question about a codebase. Get an answer that points to the exact files and lines.**

[![tests](https://github.com/kushagragupta-23/RepoSage/actions/workflows/tests.yml/badge.svg)](https://github.com/kushagragupta-23/RepoSage/actions/workflows/tests.yml)
![Python 3.10 to 3.13](https://img.shields.io/badge/python-3.10%20to%203.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

[Try it](#try-it) · [Results](#how-well-does-it-work) · [How it works](#how-it-works) · [Host it for free](#put-it-online-for-free)

</div>

New to a codebase, you spend the first hours finding out where things are. RepoSage reads the code, docs, configuration, logs and notebooks for you. It finds the parts that matter for your question, has a language model answer from those parts only, and checks that the sources in the answer are real.

```text
$ python cli.py "How are passwords verified?"

OBSERVED EVIDENCE
- src/security.py:9-11 (verify_password)
- src/security.py:5-6 (hash_password)
- src/security.py:1-11 (security.py)
- tests/test_auth.py:8-14 (test_validate_bearer_header_rejects_missing_prefix)
```

<sup>Real output on the bundled example, shortened, with no language model connected. With one, you also get a written answer.</sup>

## Results in short

| On 50 questions about Flask's real code | Right file in the top 4 |
|---|---|
| Hybrid search with ordinary keyword splitting | 20 of 50 |
| **RepoSage hybrid search** | **40 of 50** |

[How this was measured, and where it still fails](#how-well-does-it-work)

## Features

- **Search built for code.** Keyword search (BM25) and meaning-based search (Chroma) work together. The keyword side understands names like `validate_bearer_header` and `getUserToken`.
- **Functions and classes as units.** Python files are parsed, so a question about a function finds that function with its line numbers.
- **Checked sources.** If the model names a file that isn't in the evidence, the answer says so.
- **Jupyter notebooks.** Each cell is searchable, and answers name the cell.
- **Any public GitHub repository.** Paste a link in the web app and ask about it.
- **Local or hosted.** With Ollama, everything stays on your computer. Without it, a small built-in model does the search and Groq can write the answers. With no language model at all, you still get the search results.

## How it works

```mermaid
flowchart LR
    Q([Question]) --> K["Keyword search<br/>BM25, code-aware"]
    Q --> V["Meaning search<br/>embeddings in Chroma"]
    R[("Repository<br/>code, docs, logs, notebooks")] --> S["Split into chunks<br/>functions, cells, text"]
    S --> K
    S --> V
    K --> E["Merge and keep the best 4"]
    V --> E
    E --> L["Language model answers<br/>from the evidence only"]
    L --> C{"Are the named<br/>sources real?"}
    C --> A([Answer with files and lines])
```

Built with LangChain, LangGraph, Chroma, FastAPI and Streamlit. The design choices are explained in [ARCHITECTURE.md](ARCHITECTURE.md).

| File | What it does |
|---|---|
| `repo_loader.py` | Reads files, functions, classes and notebook cells, and skips secrets |
| `rag_pipeline.py` | Splitting, indexing, search, answering and the source check |
| `github_source.py` | Downloads a public repository safely |
| `app.py`, `cli.py`, `api.py` | Web app, command line and HTTP API |
| `evaluate.py`, `evaluate_answers.py` | Score the search and the written answers |

## Try it

You need Python 3.10 to 3.13.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

The app opens with a small example project. The first start downloads the search model (about 80 MB).

For written answers, choose one:

- **Fully local:** install [Ollama](https://ollama.com), then run `ollama pull qwen3:8b` and `ollama pull nomic-embed-text`. A GPU helps. On Windows, `setup_windows.ps1` does the whole setup.
- **Hosted:** copy `.env.example` to `.env` and add a `GROQ_API_KEY`.

`python doctor.py` shows which models RepoSage will use.

### Command line and API

```bash
python ingest.py --repo path/to/your/project
python cli.py "Which files implement authentication?"
uvicorn api:app                  # docs at http://127.0.0.1:8000/docs
```

The API can index any folder it is given, so run it only on your own computer.

## How well does it work?

### Search

The harder test has 50 questions about [Flask](https://github.com/pallets/flask) 3.1.0, about 3,700 chunks of real code, docs and tests. It checks whether a right file is among the 4 chunks returned. The questions were written before the search was run on them, and the search was not adjusted afterwards.

| Method | Right file found | Right function found | Mean reciprocal rank |
|---|---|---|---|
| Similarity | 34 of 50 | 20 of 35 | 0.548 |
| MMR | 34 of 50 | 11 of 35 | 0.550 |
| BM25 | 37 of 50 | 19 of 35 | 0.612 |
| **Hybrid (default)** | **40 of 50** | **23 of 35** | **0.625** |

Hybrid search finds more right files than either half alone. Splitting names like `validate_bearer_header` into words matters most: with LangChain's default splitting at spaces, the same hybrid search finds only 20 of 50. By kind of question, it found:

- 17 of 17 when the question names a function or class
- 14 of 15 when the answer is in the docs
- 9 of 18 when the question describes code in other words, which is the weak spot

On the small bundled example, hybrid finds the right file for 18 of 20 questions. GitHub Actions uses that set to catch changes that make search worse.

Mean reciprocal rank is 1.0 when a right file always comes first. All numbers use the built-in all-MiniLM-L6-v2 embeddings. Results with `nomic-embed-text` will differ.

```bash
python evaluate.py                    # 20 questions, seconds
python evaluate.py --dataset flask    # 50 questions, a few minutes
```

### Written answers

`python evaluate_answers.py` asks 16 questions about the bundled example and scores what the language model writes:

- **Facts found:** does the answer contain the facts a right answer needs?
- **Admitted gaps:** 4 questions can't be answered from the repository. Does the model say so?
- **Sources in evidence:** did the model name only sources it was given?

It needs Ollama or a Groq key. No score is published here yet, because it depends on the model you use.

## Put it online for free

The app is ready for [Streamlit Community Cloud](https://streamlit.io/cloud):

1. Sign in there with GitHub and choose **Create app**.
2. Pick this repository, the `main` branch and `app.py`. Choose Python 3.12 under the advanced settings.
3. For written answers, add `GROQ_API_KEY = "your key"` under **Secrets**. Never commit the key.

A free app goes to sleep after 12 hours without visitors and wakes up when someone opens it. If Groq's free limit is reached, the app shows the search results without a written answer.

## Tests

```bash
pytest -q
```

The tests cover loading, splitting, rebuilding, every search method, the source check, the answer scoring, the API and the web app. They run offline against a stand-in for Ollama's API. GitHub Actions runs them on Python 3.10, 3.12 and 3.13, and fails if the search score drops below 16 of 20.

## Limits

- It reads code and logs. It can't see what a program does while running.
- Function-level search is for Python. Other languages are searched as text. Saved notebook outputs are not read.
- The hosted app accepts repositories up to 3,000 chunks.
- The source check catches invented files and names, not every wrong statement.

## Course background

RepoSage began as a course project, and the pipeline still follows the class labs step by step. [docs/SIR_CODE_MAPPING.md](docs/SIR_CODE_MAPPING.md) shows which lab each part comes from, and [the notebook](RepoSage_Sir_Style_RAG.ipynb) walks through it in the same order.

## License

[MIT](LICENSE)
