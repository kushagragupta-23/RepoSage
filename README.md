# RepoSage

[![tests](https://github.com/kushagragupta-23/RepoSage/actions/workflows/tests.yml/badge.svg)](https://github.com/kushagragupta-23/RepoSage/actions/workflows/tests.yml)

Ask a question about a codebase and get an answer that points to the exact files and lines.

RepoSage reads the code, docs, configuration and logs in a repository. It finds the most relevant parts, lets a language model answer from those parts only, and then checks that the sources in the answer were really in the evidence.

Example questions:

- "Which function validates the Bearer header?"
- "Why could the database connection be timing out?"
- "How is token expiry configured?"

## What makes it work

- **Search built for code.** Keyword search (BM25) and meaning-based search (Chroma) are combined. The keyword side understands names like `validate_bearer_header` and `getUserToken`.
- **Functions and classes as units.** Python files are parsed, so a question about a function finds that function with its line numbers.
- **Checked sources.** If the model names a file that isn't in the evidence, the answer says so.
- **Any public GitHub repository.** Paste a link in the web app and ask about it.
- **Runs locally or hosted.** It uses Ollama when that is running. Without it, search uses a small built-in model and answers can come from Groq. With no language model at all, you still get the search results.

How the parts fit together: [ARCHITECTURE.md](ARCHITECTURE.md)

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

## How well does the search work?

`python evaluate.py` asks 20 labelled questions about the example project and checks whether the right file is among the 4 chunks returned.

| Method | Right file found | Right function found | Mean reciprocal rank |
|---|---|---|---|
| Similarity | 14 of 20 | 6 of 6 | 0.529 |
| MMR | 12 of 20 | 6 of 6 | 0.517 |
| BM25 | 18 of 20 | 6 of 6 | 0.758 |
| **Hybrid (default)** | **18 of 20** | **6 of 6** | **0.688** |

Mean reciprocal rank is 1.0 when the right file always comes first. Measured with the built-in all-MiniLM-L6-v2 embeddings. Results with `nomic-embed-text` will differ.

This is a small set about one small project, so treat it as a check against regressions and not as a benchmark. BM25 ranks slightly better than hybrid here because many of the questions share words with the code. The evaluation covers search only. It does not score the written answers.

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

The tests cover loading, splitting, rebuilding, every search method, the source check, the API and the web app. They run offline against a stand-in for Ollama's API. GitHub Actions runs them on Python 3.10, 3.12 and 3.13, and fails if the search score drops below 16 of 20.

## Limits

- It reads code and logs. It can't see what a program does while running.
- Function-level search is for Python. Other languages are searched as text, and Jupyter notebooks are skipped.
- The hosted app accepts repositories up to 3,000 chunks.
- The source check catches invented files and names, not every wrong statement.

## Course background

RepoSage began as a course project, and the pipeline still follows the class labs step by step. [docs/SIR_CODE_MAPPING.md](docs/SIR_CODE_MAPPING.md) shows which lab each part comes from, and [the notebook](RepoSage_Sir_Style_RAG.ipynb) walks through it in the same order.

MIT licensed.
